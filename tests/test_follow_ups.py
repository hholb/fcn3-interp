"""Where the response in the dark comes from, and where the daily cycle stays put."""

import numpy as np
import pytest
import xarray as xr
from test_pipeline import SINGLE_STEPS, _run_and_load
from toy_forecaster import LAND, heated_by_the_sun, relabelled_by_the_sun

from fcn3_interp.daily_cycle import NO_SPIN_UP, regional_cycle_split, state_carried_by_place
from fcn3_interp.night import deep_night_match, night_response

_HOUR_ANGLE = 2 * np.pi / 24


def _toy_night(physics, tmp_path):
    t2m = _run_and_load(physics, SINGLE_STEPS, tmp_path).sel(variable="t2m")
    began_at = xr.full_like(t2m.sel(clock="true", member=0).isel(lead_time=0, drop=True), 280.0)
    return t2m, began_at


def _bands(physics, tmp_path):
    t2m, began_at = _toy_night(physics, tmp_path)
    return [b for b in night_response(t2m, LAND, began_at, "shift+3h") if np.isfinite(b.rms_change)]


def test_a_heat_source_does_nothing_anywhere_in_the_night(tmp_path):
    bands = _bands(heated_by_the_sun, tmp_path)
    assert bands
    assert all(band.rms_change == pytest.approx(0.0, abs=1e-4) for band in bands)


def test_a_clock_responds_deep_in_the_night_as_the_fake_time_would(tmp_path):
    deep = [band for band in _bands(relabelled_by_the_sun, tmp_path) if band.nearest_degrees >= 20]
    assert deep
    assert all(band.rms_change > 0.5 for band in deep)
    compared = [band for band in deep if np.isfinite(band.state_clock["evening"])]
    assert compared
    assert all(
        band.change["evening"] == pytest.approx(band.state_clock["evening"], abs=1e-3)
        for band in compared
    )


def test_deep_night_change_of_a_clock_matches_the_clock_prediction(tmp_path):
    t2m, began_at = _toy_night(relabelled_by_the_sun, tmp_path)
    match = deep_night_match(t2m, LAND, began_at, "shift+3h")["state_clock"]
    assert match.slope == pytest.approx(1.0, abs=0.01)
    assert match.correlation == pytest.approx(1.0, abs=0.01)


def test_a_forecast_compared_with_itself_shows_no_change(tmp_path):
    t2m, began_at = _toy_night(relabelled_by_the_sun, tmp_path)
    bands = night_response(t2m, LAND, began_at, "shift+3h", baseline="shift+3h")
    assert all(band.rms_change == 0.0 for band in bands if np.isfinite(band.rms_change))


def _two_part_cycle(stays_size, stays_peak, moves_size, moves_peak) -> xr.DataArray:
    """A cycle with one part fixed in time and one part that moves with the Sun."""
    starts = np.datetime64("2020-07-15T00") + np.arange(24).astype("timedelta64[h]")
    shifts = {"true": 0, "shift-3h": -3, "shift+3h": 3, "shift+6h": 6}
    valid_hour = np.arange(24) + 6.0
    values = np.stack(
        [
            280.0
            + stays_size * np.cos(_HOUR_ANGLE * (valid_hour - stays_peak))
            + moves_size * np.cos(_HOUR_ANGLE * (valid_hour + shift - moves_peak))
            for shift in shifts.values()
        ],
        axis=1,
    )
    everywhere = np.broadcast_to(values[:, :, None, None, None, None], (24, len(shifts), 1, 1, 2, 2))
    return xr.DataArray(
        everywhere.copy(),
        dims=("start", "clock", "member", "lead_time", "lat", "lon"),
        coords={
            "start": starts,
            "clock": list(shifts),
            "member": [0],
            "lead_time": [np.timedelta64(6, "h")],
            "lat": [10.0, -10.0],
            "lon": [0.0, 90.0],
        },
    )


def test_the_part_of_a_cycle_that_stays_put_is_recovered_at_every_place():
    stays = 2.0 * np.exp(-1j * _HOUR_ANGLE * 20)
    moves = 3.0 * np.exp(-1j * _HOUR_ANGLE * 14)
    expected = stays / (stays + moves)

    split = state_carried_by_place(_two_part_cycle(2.0, 20, 3.0, 14), NO_SPIN_UP)

    np.testing.assert_allclose(split.stays, expected, atol=1e-6)
    region = regional_cycle_split(split, np.ones((2, 2)), np.ones((2, 2)))
    assert region.share == pytest.approx(abs(expected))
    assert region.lag_hours == pytest.approx(-np.angle(expected) / _HOUR_ANGLE)


def test_a_cycle_that_moves_entirely_with_the_sun_leaves_nothing_behind_anywhere():
    split = state_carried_by_place(_two_part_cycle(0.0, 20, 3.0, 14), NO_SPIN_UP)
    np.testing.assert_allclose(np.abs(split.stays), 0.0, atol=1e-6)
