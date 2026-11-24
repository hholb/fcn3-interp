"""Which blocks carry the Sun's effect."""

import numpy as np
import pytest
import xarray as xr
from toy_forecaster import LAND, LAT, LON

from fcn3_interp.blocks import (
    ShareSums,
    block_effects,
    largest_difference,
    region_weights,
    switch_summary,
)
from fcn3_interp.report import blocks_name
from fcn3_interp.sun import BlockwiseSun, ShiftedSun, clock_label, parse_clock, sun_time

MOVED = ShiftedSun(hours=3)


def _forecasts(shares: dict[frozenset[int], float]) -> xr.DataArray:
    """Forecasts where each choice of blocks reproduces a set share of the whole-model change."""
    starts = np.datetime64("2020-07-15T00") + (6 * np.arange(4)).astype("timedelta64[h]")
    rng = np.random.default_rng(0)
    whole = rng.standard_normal((len(starts), LAT.size, LON.size))
    fields = {"true": np.zeros_like(whole), clock_label(MOVED): whole}
    fields |= {clock_label(BlockwiseSun(MOVED, blocks)): share * whole for blocks, share in shares.items()}
    return xr.DataArray(
        np.stack(list(fields.values()), axis=1)[:, :, None, None],
        dims=("start", "clock", "member", "lead_time", "lat", "lon"),
        coords={
            "start": starts,
            "clock": list(fields),
            "member": [0],
            "lead_time": [np.timedelta64(6, "h")],
            "lat": LAT,
            "lon": LON,
        },
    )


def test_share_of_the_whole_model_change_is_recovered_for_each_choice_of_blocks():
    shares = {frozenset({0, 5}): 0.3, frozenset({1}): 0.05}
    effects = {e.blocks: e for e in block_effects(_forecasts(shares), LAND, clock_label(MOVED))}
    for blocks, share in shares.items():
        assert effects[blocks].sunlit.share == pytest.approx(share)
        assert effects[blocks].dark.share == pytest.approx(share)


def test_identical_forecasts_have_no_difference():
    forecasts = _forecasts({frozenset(range(10)): 1.0})
    in_every_block = clock_label(BlockwiseSun(MOVED, frozenset(range(10))))
    assert largest_difference(forecasts, in_every_block, clock_label(MOVED)) == 0.0


def test_blockwise_sun_keeps_the_true_time_for_the_model_as_a_whole():
    start, valid = np.datetime64("2020-07-15T00"), np.datetime64("2020-07-15T06")
    assert sun_time(BlockwiseSun(MOVED, frozenset({0})), start, valid) == valid


@pytest.mark.parametrize("blocks", [frozenset({0, 5}), frozenset({7}), frozenset(range(10)) - {3}])
def test_blockwise_labels_round_trip(blocks):
    clock = BlockwiseSun(MOVED, blocks)
    assert parse_clock(clock_label(clock)) == clock


def test_choices_of_blocks_are_named_by_what_they_are():
    assert blocks_name(frozenset({0, 5})) == "the two whole-globe blocks"
    assert blocks_name(frozenset({5})) == "only block 5 (whole-globe)"
    assert blocks_name(frozenset(range(10)) - {3}) == "all but block 3 (local)"


def test_share_and_mean_of_a_partial_change_are_recovered():
    whole = np.array([[1.0, -2.0], [3.0, 0.5]])
    sums = ShareSums()
    sums.add(0.25 * whole, whole, np.ones_like(whole))
    assert sums.reproduced.share == pytest.approx(0.25)
    assert sums.mean == pytest.approx(0.25 * whole.mean())


def test_sunlit_and_dark_land_never_overlap_and_exclude_ocean():
    start = np.datetime64("2020-07-15T00")
    weights = region_weights(start, start + np.timedelta64(3, "h"), LAT, LON, LAND.values)
    assert not np.any((weights["sunlit"] > 0) & (weights["dark"] > 0))
    assert weights["sunlit"].sum() > 0 and weights["dark"].sum() > 0
    assert not np.any(weights["sunlit"][~LAND.values] > 0)


def test_switch_summary_reports_both_ways_of_swapping():
    whole = np.array([[1.0, -2.0], [3.0, 0.5]])
    everywhere = np.ones_like(whole)

    def sums_for(share: float) -> dict:
        by_region = {region: ShareSums() for region in ("sunlit", "dark")}
        for region_sums in by_region.values():
            region_sums.add(share * whole, whole, everywhere)
        return by_region

    found = switch_summary({"unit": {"alone": sums_for(0.3), "frozen": sums_for(0.6)}}, sums_for(1.0))
    assert found["choices"]["unit"]["alone"]["sunlit"]["share"] == pytest.approx(0.3)
    assert found["choices"]["unit"]["frozen"]["dark"]["share"] == pytest.approx(0.6)
    assert found["whole"]["sunlit"]["share"] == pytest.approx(1.0)
