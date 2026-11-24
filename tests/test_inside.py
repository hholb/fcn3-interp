"""What a block computes with the Sun: the arithmetic behind the measurement."""

import numpy as np
import pytest
from toy_forecaster import LAND, LAT, LON

from fcn3_interp.inside import (
    FAMILIES,
    SUN_HEIGHT_EDGES,
    ResponseCurve,
    SunReading,
    Tally,
    WriteRanking,
    gaussian_grid,
    ladder,
    leading_units,
    predictors,
    sufficient_statistics,
    summary,
    sun_reading,
    unit_choices,
    unit_kind,
    write_destinations,
    write_pieces,
)
from fcn3_interp.sun import ShiftedSun, dark_throughout_step

MOVED = ShiftedSun(hours=3)
STARTS = [np.datetime64("2020-07-15T00") + np.timedelta64(hours, "h") for hours in (0, 6, 12, 18)]
AREA = np.repeat(np.cos(np.deg2rad(LAT)).clip(0), LON.size)
AREA = AREA / AREA.sum()


def _tally(make_change) -> Tally:
    """Sums over a few forecasts whose layer change is built from known patterns."""
    tally = Tally()
    for start in STARTS:
        patterns = predictors(MOVED, start, LAT, LON, LAND.values)
        night = (
            dark_throughout_step(start, LAT, LON)
            & dark_throughout_step(start + np.timedelta64(3, "h"), LAT, LON)
        ).reshape(-1)
        tally.add(*sufficient_statistics(make_change(patterns), patterns, AREA, night))
    return tally


def _one_channel_each(patterns: np.ndarray) -> np.ndarray:
    dipole, daylight, daylight_on_land = patterns[0], patterns[7], patterns[11]
    return np.stack([2.0 * dipole - patterns[1], 3.0 * daylight, 1.5 * daylight_on_land])


def test_each_channel_is_fully_explained_by_the_kind_of_pattern_it_was_built_from():
    tally = _tally(_one_channel_each)
    explained = {name: tally.explained_by_channel(patterns) / tally.total for name, patterns in FAMILIES.items()}
    assert explained["dipole"][0] == pytest.approx(1.0)
    assert explained["daylight"][1] == pytest.approx(1.0)
    assert explained["daylight_on_land"][2] == pytest.approx(1.0)
    assert explained["dipole"][1] < 0.9
    assert explained["daylight"][2] < 0.9


def test_channels_are_credited_to_the_kind_of_pattern_that_explains_them_best():
    tally = _tally(_one_channel_each)
    shares = tally.best_family_shares()
    assert sum(shares.values()) == pytest.approx(1.0)
    assert all(share > 0 for share in shares.values())


def test_a_change_made_of_daylight_alone_puts_nothing_in_the_night():
    tally = _tally(lambda patterns: patterns[7][None])
    assert tally.night_share == pytest.approx(0.0, abs=1e-9)


def test_a_change_made_of_the_raw_sun_pattern_reaches_into_the_night():
    tally = _tally(lambda patterns: patterns[0][None])
    assert tally.night_share > 0.05


def test_summary_reports_every_block_and_layer_in_plain_numbers():
    tally = _tally(_one_channel_each)
    numbers = summary({4: {"written": tally}})["4"]["written"]
    assert numbers["channels"] == 3
    assert numbers["explained"]["all"] == pytest.approx(1.0)
    assert 1.0 <= numbers["channels_involved"] <= 3.0


def test_internal_grid_runs_north_to_south_and_its_areas_sum_to_one():
    lat, lon, area = gaussian_grid(360, 720)
    assert lat[0] > 89 and lat[-1] < -89 and np.all(np.diff(lat) < 0)
    assert lon[0] == 0.0 and lon[-1] == pytest.approx(359.5)
    assert area.shape == (360 * 720,)
    assert area.sum() == pytest.approx(1.0)


def test_a_unit_weighted_on_the_start_of_the_step_follows_the_sun_at_the_start():
    assert sun_reading(1.0, 0.0) == SunReading(hours_into_step=0.0, rises_with_sun=True)


def test_a_unit_weighted_equally_on_both_ends_follows_the_sun_at_mid_step():
    reading = sun_reading(1.0, 1.0)
    assert reading.hours_into_step == pytest.approx(3.0)
    assert reading.rises_with_sun


def test_a_unit_with_negative_weights_falls_as_the_sun_rises():
    reading = sun_reading(-1.0, -1.0)
    assert reading.hours_into_step == pytest.approx(3.0)
    assert not reading.rises_with_sun


def test_response_curve_recovers_a_unit_that_switches_on_at_the_horizon():
    rng = np.random.default_rng(0)
    sun_height = rng.uniform(-1, 1, 20_000)
    land = rng.random(20_000) < 0.5
    activity = np.where(land, np.clip(sun_height, 0, None), 0.0)
    curve = ResponseCurve()
    curve.add(sun_height, activity, np.ones(20_000), land)
    means = curve.means()
    centres = (SUN_HEIGHT_EDGES[:-1] + SUN_HEIGHT_EDGES[1:]) / 2
    np.testing.assert_allclose(means["land"], np.clip(centres, 0, None), atol=0.03)
    np.testing.assert_allclose(means["ocean"], 0.0, atol=1e-12)


def test_units_are_ranked_by_how_much_of_the_change_they_carry():
    tally = _tally(_one_channel_each)
    ranked = leading_units(tally, 2)
    assert len(ranked) == 2
    assert ranked[0][1] >= ranked[1][1]
    assert sum(share for _, share in leading_units(tally, 3)) == pytest.approx(1.0)


def test_a_write_is_split_by_pressure_level_and_surface():
    write = np.concatenate([np.full(4, 1.0), np.full(4, 0.0), np.full(2, 2.0)])
    shares = write_destinations(write, ["50", "1000"], channels_per_level=4)
    assert shares == pytest.approx({"50": 4 / 12, "1000": 0.0, "surface": 8 / 12})


def _followed(unit: int, rises: bool, land_when_up: float, ocean_when_up: float) -> dict:
    centres = (SUN_HEIGHT_EDGES[:-1] + SUN_HEIGHT_EDGES[1:]) / 2
    def curve(when_up: float) -> list[float]:
        return [when_up if centre >= 0.5 else 0.0 for centre in centres]
    return {
        "unit": unit,
        "rises_with_sun": rises,
        "activity": {"land": curve(land_when_up), "ocean": curve(ocean_when_up)},
    }


def test_units_are_sorted_into_night_land_daylight_and_daylight():
    assert unit_kind(_followed(1, rises=False, land_when_up=0.0, ocean_when_up=0.0)) == "night"
    assert unit_kind(_followed(2, rises=True, land_when_up=1.0, ocean_when_up=0.0)) == "daylight on land"
    assert unit_kind(_followed(3, rises=True, land_when_up=1.0, ocean_when_up=0.9)) == "daylight"


def test_units_are_switched_singly_then_by_kind_then_all_together():
    blocks = {
        "0": [_followed(10, True, 1.0, 1.0), _followed(11, False, 0.0, 0.0)],
        "5": [_followed(20, True, 1.0, 0.0)],
    }
    choices = {choice["name"]: choice["units"] for choice in unit_choices(blocks, singles_per_block=1)}
    assert choices["block 0 unit 10"] == [[0, 10]]
    assert "block 0 unit 11" not in choices
    assert choices["all night units"] == [[0, 11]]
    assert choices["all daylight on land units"] == [[5, 20]]
    assert choices["all followed units"] == [[0, 10], [0, 11], [5, 20]]


def _write_ranking(change_in_activity: np.ndarray, write_weights: np.ndarray) -> WriteRanking:
    ranking = WriteRanking()
    ranking.add(*write_pieces(change_in_activity, write_weights, np.full(change_in_activity.shape[1], 0.25)))
    return ranking


def test_units_shares_of_a_blocks_write_sum_to_one():
    rng = np.random.default_rng(1)
    ranking = _write_ranking(rng.standard_normal((6, 4)), rng.standard_normal((5, 6)))
    assert ranking.shares.sum() == pytest.approx(1.0)


def test_a_unit_that_writes_nothing_has_no_share_however_much_it_changes():
    rng = np.random.default_rng(2)
    change = rng.standard_normal((3, 4))
    change[2] *= 100.0
    weights = rng.standard_normal((5, 3))
    weights[:, 2] = 0.0
    ranking = _write_ranking(change, weights)
    assert ranking.shares[2] == pytest.approx(0.0)
    assert 2 not in ranking.leading(2)


def test_two_units_that_cancel_show_large_opposite_shares():
    same_change = np.tile(np.array([1.0, -2.0, 0.5, 3.0]), (3, 1))
    direction = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    weights = np.stack([10.0 * direction, -9.0 * direction, np.array([0.0, 1.0, 0.0, 0.0, 0.0])], axis=1)
    ranking = _write_ranking(same_change, weights)
    assert ranking.shares[0] > 1.0 and ranking.shares[1] < -1.0
    assert set(ranking.leading(2)) == {0, 1}


def test_ladder_doubles_then_ends_with_every_unit():
    assert ladder(1354) == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1354]
    assert ladder(8) == [1, 2, 4, 8]
