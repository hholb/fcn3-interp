"""Swapping the weather round paired storms before the model sees it: what is swapped, where, and how it is scored."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fcn3_interp.rollout import STATE_DIMS
from fcn3_interp.signal_report import MODELS_OWN
from fcn3_interp.storms import km_between
from fcn3_interp.swap_report import OWN_LOST, beyond_controls, followed, report_lines, shares, without_controls
from fcn3_interp.swapping import as_the_model_takes_it, on_host
from fcn3_interp.swaps import (
    AWAY,
    EDGE_KM,
    ELSEWHERE_KM,
    FULL_KM,
    NEAR_EDGE_KM,
    NOTHING_SWAPPED,
    SWAP_SETS,
    east_of,
    windows_for,
)
from fcn3_interp.weather_swaps import (
    ALL_WITHIN_REACH,
    AT_THE_STORM,
    KINDS,
    MOISTURE,
    PRESSURE_AND_HEIGHTS,
    TEMPERATURE,
    WEATHER_CONTROLS,
    WEATHER_ROUND_THE_STORM,
    WEATHER_SWAP_SETS,
    WINDS_HIGH,
    WINDS_LOW,
    WINDS_MIDDLE,
    WITH_NO_CONTROL,
    WeatherRound,
    WeatherSwap,
    kind_of,
    weather_given,
)

LAT = np.arange(90.0, -90.5, -0.5)
LON = np.arange(0.0, 360.0, 0.5)
NAMES = ("msl", "u500", "q850")
_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
MODELS_FIELDS = (
    "u10m", "v10m", "u100m", "v100m", "t2m", "msl", "tcwv",
    *(f"{quantity}{level}" for quantity in "uvztq" for level in _LEVELS),
)  # fmt: skip
ROUND_THE_STORM = WeatherSwap("round the storm", where=AWAY)


def _weather_round(centre: tuple[float, float], level: float, most_poleward: float = 25.0) -> WeatherRound:
    """Weather that is the same everywhere but for a mark at the storm's centre and another well east of it."""
    fields = np.full((len(NAMES), len(LAT), len(LON)), level, dtype=np.float32)
    for mark, km_east in ((100.0, 0.0), (-100.0, ELSEWHERE_KM)):
        lat, lon = east_of(*centre, km_east)
        fields[:, np.abs(LAT - lat).argmin(), np.abs(LON - lon).argmin()] += mark
    return WeatherRound(fields, NAMES, windows_for(centre, most_poleward, LAT, LON))


RECIPIENT_AT, DONOR_AT = (15.0, 140.0), (18.0, 300.0)
RECIPIENT, DONOR = _weather_round(RECIPIENT_AT, level=1.0), _weather_round(DONOR_AT, level=5.0)


def _km_from(centre: tuple[float, float]) -> np.ndarray:
    return km_between(*centre, LAT[:, None], LON[None, :])


def _at(fields: np.ndarray, centre: tuple[float, float]) -> np.ndarray:
    return fields[:, np.abs(LAT - centre[0]).argmin(), np.abs(LON - centre[1]).argmin()]


def test_every_field_the_model_takes_is_of_one_kind_of_weather():
    kinds = [kind_of(field) for field in MODELS_FIELDS]

    assert set(kinds) == set(KINDS)
    assert len(MODELS_FIELDS) == 72


@pytest.mark.parametrize(
    "field, kind",
    [
        ("u10m", WINDS_LOW),
        ("v850", WINDS_LOW),
        ("u700", WINDS_MIDDLE),
        ("v400", WINDS_MIDDLE),
        ("u300", WINDS_HIGH),
        ("v50", WINDS_HIGH),
        ("z500", PRESSURE_AND_HEIGHTS),
        ("msl", PRESSURE_AND_HEIGHTS),
        ("t2m", TEMPERATURE),
        ("q700", MOISTURE),
    ],
)
def test_winds_are_told_apart_by_height_and_the_rest_by_what_they_measure(field, kind):
    assert kind_of(field) == kind


def test_a_field_of_no_known_kind_is_refused():
    with pytest.raises(ValueError, match="w500"):
        kind_of("w500")


def test_the_donors_weather_is_laid_centre_on_centre_over_the_recipients():
    given = weather_given(RECIPIENT, DONOR, ALL_WITHIN_REACH)

    np.testing.assert_allclose(_at(given, RECIPIENT_AT), _at(DONOR.fields, DONOR_AT))
    km = _km_from(RECIPIENT_AT)
    np.testing.assert_allclose(given[:, (km > 150.0) & (km < FULL_KM - 50.0)], 5.0)
    np.testing.assert_array_equal(given[:, km > EDGE_KM + 50.0], RECIPIENT.fields[:, km > EDGE_KM + 50.0])
    assert given.dtype == RECIPIENT.fields.dtype


def test_a_storm_given_its_own_weather_is_left_as_it_was():
    for swap in WEATHER_SWAP_SETS[WEATHER_ROUND_THE_STORM]:
        if swap.taken_km_east == 0.0:
            np.testing.assert_array_equal(weather_given(RECIPIENT, RECIPIENT, swap), RECIPIENT.fields)


def test_only_the_kinds_of_weather_chosen_are_swapped():
    middle_winds = WeatherSwap("winds", kinds=frozenset({WINDS_MIDDLE}))

    given = weather_given(RECIPIENT, DONOR, middle_winds)

    msl, u500, q850 = (NAMES.index(name) for name in NAMES)
    np.testing.assert_array_equal(given[[msl, q850]], RECIPIENT.fields[[msl, q850]])
    assert _at(given, RECIPIENT_AT)[u500] == pytest.approx(105.0)


def test_weather_swapped_at_the_storm_leaves_what_is_round_it_and_the_other_way_about():
    at_the_storm = weather_given(RECIPIENT, DONOR, AT_THE_STORM)
    round_the_storm = weather_given(RECIPIENT, DONOR, ROUND_THE_STORM)
    km = _km_from(RECIPIENT_AT)

    np.testing.assert_array_equal(at_the_storm[:, km > NEAR_EDGE_KM + 50.0], RECIPIENT.fields[:, km > NEAR_EDGE_KM + 50.0])
    np.testing.assert_allclose(_at(at_the_storm, RECIPIENT_AT), _at(DONOR.fields, DONOR_AT))
    np.testing.assert_array_equal(_at(round_the_storm, RECIPIENT_AT), _at(RECIPIENT.fields, RECIPIENT_AT))
    np.testing.assert_allclose(round_the_storm[:, (km > NEAR_EDGE_KM + 50.0) & (km < FULL_KM - 50.0)], 5.0)


def test_at_the_storm_and_round_it_make_up_all_the_weather_within_reach():
    changes = {
        swap.label: weather_given(RECIPIENT, DONOR, swap) - RECIPIENT.fields
        for swap in (ALL_WITHIN_REACH, AT_THE_STORM, ROUND_THE_STORM)
    }

    np.testing.assert_allclose(
        changes[AT_THE_STORM.label] + changes[ROUND_THE_STORM.label], changes[ALL_WITHIN_REACH.label], atol=1e-4
    )


def test_a_control_takes_the_weather_from_well_east_of_the_donors_storm():
    from_elsewhere = WeatherSwap("from elsewhere", taken_km_east=ELSEWHERE_KM)

    given = weather_given(RECIPIENT, DONOR, from_elsewhere)

    np.testing.assert_allclose(_at(given, RECIPIENT_AT), 5.0 - 100.0)


def test_weather_is_swapped_across_the_grids_seam():
    centre = (15.0, 359.5)
    recipient = _weather_round(centre, level=1.0)

    given = weather_given(recipient, DONOR, ALL_WITHIN_REACH)

    np.testing.assert_allclose(_at(given, (15.0, 3.0)), 5.0)
    np.testing.assert_allclose(_at(given, (15.0, 356.0)), 5.0)


def test_weather_goes_to_the_model_laid_out_as_it_came():
    came = xr.DataArray(
        np.random.default_rng(0).normal(size=(1, 1, 3, 4, 5)).astype(np.float32),
        dims=STATE_DIMS,
        coords={"variable": list(NAMES), "lat": np.arange(4.0), "lon": np.arange(5.0)},
    )

    back = as_the_model_takes_it(on_host(came) + 1.0, came)

    assert back.dims == came.dims
    assert back.dtype == came.dtype
    np.testing.assert_allclose(back.values, came.values + 1.0)
    assert list(back["variable"].values) == list(NAMES)


def test_weather_round_the_storm_is_swapped_again_from_away_from_the_donors_storm():
    made = {swap.label: swap for swap in WEATHER_SWAP_SETS[WEATHER_ROUND_THE_STORM]}

    assert len(WEATHER_CONTROLS) == 1 + len(KINDS)
    for label, control in WEATHER_CONTROLS.items():
        assert made[label].where == made[control].where == AWAY
        assert made[label].kinds == made[control].kinds
        assert (made[label].taken_km_east, made[control].taken_km_east) == (0.0, ELSEWHERE_KM)
    assert {swap.kinds for swap in made.values() if len(swap.kinds) == 1} == {frozenset({kind}) for kind in KINDS}


def test_only_swaps_that_reach_the_storms_centre_go_without_a_control():
    made = {swap.label: swap for swap in WEATHER_SWAP_SETS[WEATHER_ROUND_THE_STORM]}
    controls = set(WEATHER_CONTROLS.values())

    uncontrolled = {label for label in made if label not in WEATHER_CONTROLS and label not in controls}

    assert uncontrolled == set(WITH_NO_CONTROL)
    assert all(made[label].where != AWAY for label in uncontrolled)


def test_swaps_of_weather_are_not_mistaken_for_swaps_of_what_blocks_add():
    of_additions = {swap.label for swaps in SWAP_SETS.values() for swap in swaps}
    of_weather = [swap.label for swap in WEATHER_SWAP_SETS[WEATHER_ROUND_THE_STORM]]

    assert len(set(of_weather)) == len(of_weather)
    assert not of_additions & set(of_weather)
    assert not set(SWAP_SETS) & set(WEATHER_SWAP_SETS)
    assert NOTHING_SWAPPED not in of_weather


def _steps(follows: float, loses: float, pairs: int = 300, seed: int = 0) -> pd.DataFrame:
    """Steps where a recipient keeps some of what set it apart and takes on some of what set its donor apart.

    Weather from away from the donor's storm costs it as much of its own and brings nothing of the donor's.
    """
    rng = np.random.default_rng(seed)
    outcome = "model_east_finer_km"
    swaps = WEATHER_SWAP_SETS[WEATHER_ROUND_THE_STORM]
    rows = []
    for number in range(pairs):
        names = (f"s{number}a", f"s{number}b")
        did = dict(zip(names, 30.0 + 50.0 * rng.normal(size=2)))
        depth = dict(zip(names, rng.uniform(5.0, 40.0, size=2)))
        pair = "--".join(names)
        rows += [
            {"pair": pair, "recipient": name, "donor": None, "swap": NOTHING_SWAPPED, "depth_hpa": depth[name], outcome: did[name]}
            for name in names
        ]
        for recipient, donor in (names, names[::-1]):
            for swap in swaps:
                taken_on = follows if swap.taken_km_east == 0.0 else 0.0
                after = 30.0 + (1.0 - loses) * (did[recipient] - 30.0) + taken_on * (did[donor] - 30.0) + rng.normal()
                rows.append(
                    {"pair": pair, "recipient": recipient, "donor": donor, "swap": swap.label, "depth_hpa": depth[recipient], outcome: after}
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("follows, loses", [(0.0, 1.0), (0.6, 1.0), (0.3, 0.2)])
def test_a_storm_that_only_loses_its_own_is_told_from_one_that_follows_its_donor(follows, loses):
    table = followed(_steps(follows, loses), "model_east_finer_km")

    apart = without_controls(table)
    at_the_storm = apart[apart.swap == AT_THE_STORM.label]
    of_the_donors, of_its_own_lost = shares(at_the_storm.change.to_numpy(), at_the_storm[["gap", OWN_LOST]].to_numpy())

    assert of_the_donors == pytest.approx(follows, abs=0.05)
    assert of_its_own_lost == pytest.approx(loses, abs=0.05)
    assert set(apart.swap) == set(WITH_NO_CONTROL)


def test_weather_round_the_storm_is_scored_against_its_control():
    table = followed(_steps(follows=0.4, loses=0.7), "model_east_finer_km")

    beyond = beyond_controls(table)
    winds = beyond[beyond.swap == f"{WINDS_MIDDLE} round the storm"]

    assert set(beyond.swap) == set(WEATHER_CONTROLS)
    assert shares(winds.change.to_numpy(), winds[["gap"]].to_numpy())[0] == pytest.approx(0.4, abs=0.05)


def test_the_report_says_which_weather_swaps_have_no_control():
    steps = _steps(follows=0.4, loses=0.7, pairs=30)
    by_every_measure = steps.assign(**{outcome: steps.model_east_finer_km for outcome in MODELS_OWN})

    lines = report_lines(by_every_measure)

    scored = len(MODELS_OWN) + 1
    assert sum("for swaps that have no control" in line for line in lines) == scored
    assert sum("taken on only with the weather from the donor's storm" in line for line in lines) == scored
    assert sum("of its own, lost" in line for line in lines) == scored
