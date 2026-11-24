import numpy as np
import pytest

from fcn3_interp.sun import (
    TRUE_SUN,
    FrozenSun,
    NightlessSun,
    ShiftedSun,
    clock_label,
    cos_zenith,
    hours_moved,
    parse_clock,
    sun_as_seen,
    sun_time,
    sunlight_over_step,
)

LAT = np.linspace(90.0, -90.0, 721)
GREENWICH = np.array([0.0])


def _overhead_latitude(time) -> float:
    noon_longitude = np.arange(0.0, 360.0, 0.25)
    return float(LAT[cos_zenith(np.datetime64(time), LAT, noon_longitude).max(axis=1).argmax()])


def _minutes_past_midnight_of_solar_noon(date: str) -> float:
    minutes = np.arange(0, 24 * 60)
    times = np.datetime64(f"{date}T00:00") + minutes.astype("timedelta64[m]")
    return float(minutes[cos_zenith(times, np.array([0.0]), GREENWICH)[:, 0, 0].argmax()])


def test_sun_is_overhead_at_the_tropic_of_cancer_on_the_june_solstice():
    assert _overhead_latitude("2020-06-20T21:44") == pytest.approx(23.44, abs=0.25)


def test_sun_is_overhead_at_the_equator_on_the_march_equinox():
    assert _overhead_latitude("2020-03-20T03:50") == pytest.approx(0.0, abs=0.25)


def test_solar_noon_at_greenwich_follows_the_equation_of_time():
    assert _minutes_past_midnight_of_solar_noon("2020-02-11") == pytest.approx(12 * 60 + 14, abs=1.5)
    assert _minutes_past_midnight_of_solar_noon("2020-11-03") == pytest.approx(11 * 60 + 44, abs=1.5)


def test_night_contributes_no_sunlight():
    midnight_at_greenwich = np.datetime64("2020-03-20T21:00")
    assert sunlight_over_step(midnight_at_greenwich, np.array([0.0]), GREENWICH)[0, 0] == 0.0


def test_shifted_sun_runs_ahead_of_the_true_time():
    start = np.datetime64("2020-07-15T00")
    valid = np.datetime64("2020-07-16T06")
    assert sun_time(ShiftedSun(hours=6), start, valid) == np.datetime64("2020-07-16T12")
    assert sun_time(TRUE_SUN, start, valid) == valid


def test_frozen_sun_stays_at_the_start():
    start = np.datetime64("2020-07-15T00")
    assert sun_time(FrozenSun(), start, np.datetime64("2020-07-18T18")) == start


@pytest.mark.parametrize(
    "clock",
    [
        TRUE_SUN,
        ShiftedSun(hours=6),
        ShiftedSun(hours=-3),
        ShiftedSun(hours=4368),
        FrozenSun(),
        NightlessSun(TRUE_SUN),
        NightlessSun(ShiftedSun(hours=-3)),
    ],
)
def test_clock_labels_round_trip(clock):
    assert parse_clock(clock_label(clock)) == clock


def test_unknown_clock_label_is_rejected():
    with pytest.raises(ValueError, match="Unknown Sun clock"):
        parse_clock("noon-forever")


def test_nightless_sun_shows_the_same_value_everywhere_below_twilight():
    field = np.array([0.9, 0.2, -0.05, -0.3, -0.95])
    seen = sun_as_seen(NightlessSun(TRUE_SUN), field)
    np.testing.assert_array_equal(seen[:3], field[:3])
    assert seen[3] == seen[4]


def test_other_clocks_show_the_sun_as_it_is():
    field = np.array([0.9, -0.95])
    np.testing.assert_array_equal(sun_as_seen(ShiftedSun(hours=3), field), field)


def test_nightless_sun_keeps_the_time_of_the_clock_it_wraps():
    start, valid = np.datetime64("2020-07-15T00"), np.datetime64("2020-07-15T06")
    clock = NightlessSun(ShiftedSun(hours=3))
    assert sun_time(clock, start, valid) == np.datetime64("2020-07-15T09")
    assert hours_moved(clock) == 3
