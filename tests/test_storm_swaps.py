"""Swapping what the model's blocks add between paired storms: who is paired, where the swap lands, how it is scored."""

import numpy as np
import pandas as pd
import pytest

from fcn3_interp.inside import gaussian_grid
from fcn3_interp.signal_jobs import swap_path
from fcn3_interp.storm_states import StormState
from fcn3_interp.storms import km_between
from fcn3_interp.swap_report import (
    beyond_controls,
    followed,
    report_lines,
    share,
    share_range,
    share_ranges,
    shares,
    steps_in,
)
from fcn3_interp.swaps import (
    AWAY,
    BLOCK_5_FINE,
    BROAD,
    BROAD_KM,
    CONTROLS,
    EACH_GROUP,
    EDGE_KM,
    ELSEWHERE_KM,
    EVERYWHERE,
    FINE,
    FULL_KM,
    GLOBE_BLOCKS_APART,
    MOTION_NARROWED,
    NEAR,
    NEAR_EDGE_KM,
    NEAR_KM,
    WHOLE,
    NOTHING_SWAPPED,
    SWAP_SETS,
    Swap,
    broad_part,
    paired_again,
    pairs_to_swap,
    part_taken,
    reach,
    what_is_added,
    window_round,
    window_size,
    windows_for,
    with_the_models_deepening,
)

GRID_LAT, GRID_LON, _ = gaussian_grid(360, 720)
SWAPS = SWAP_SETS[EACH_GROUP]
_KM_A_DEGREE = 111.195


def _states(*rows) -> pd.DataFrame:
    columns = ("name", "storm", "time", "lat", "lon", "model_deepening_hpa")
    return pd.DataFrame([dict(zip(columns, row)) for row in rows])


def test_storms_the_model_deepens_most_differently_are_paired_first():
    states = _states(
        ("a", "A", "2010-08-01T00", 15.0, 140.0, +4.0),
        ("b", "B", "2010-08-02T00", 16.0, 141.0, -4.0),
        ("c", "C", "2010-08-03T00", 15.5, 139.0, +2.0),
        ("d", "D", "2010-08-04T00", 14.0, 142.0, -1.0),
    )

    assert pairs_to_swap(states, 2) == [("a", "b"), ("c", "d")]


def test_a_state_is_in_one_pair_at_most_and_never_paired_with_its_own_storm():
    states = _states(
        ("a1", "A", "2010-08-01T00", 15.0, 140.0, +4.0),
        ("a2", "A", "2010-08-02T00", 15.0, 140.0, -4.0),
        ("b", "B", "2010-08-03T00", 15.0, 140.0, 0.0),
    )

    assert pairs_to_swap(states, 5) == [("a1", "b")]


@pytest.mark.parametrize(
    "unlike",
    [
        ("b", "B", "2010-08-01T00", -15.0, 140.0, -4.0),
        ("b", "B", "2010-08-01T00", 28.0, 140.0, -4.0),
        ("b", "B", "2010-08-01T12", 15.0, 140.0, -4.0),
        ("b", "B", "2010-08-01T00", 15.0, 20.0, -4.0),
        ("b", "B", "2010-08-01T00", 15.0, 140.0, +3.5),
        ("b", "B", "2010-08-01T00", 15.0, 140.0, np.nan),
    ],
    ids=[
        "across the equator",
        "far apart in latitude",
        "at another time of day",
        "where the Sun stands elsewhere",
        "deepening alike",
        "lost by the model",
    ],
)
def test_storms_a_swap_would_not_put_like_with_like_are_not_paired(unlike):
    states = _states(("a", "A", "2010-08-01T00", 15.0, 140.0, +4.0), unlike)

    assert pairs_to_swap(states, 1) == []


def test_storms_at_the_same_hour_by_the_sun_are_paired_across_the_date_line():
    states = _states(
        ("a", "A", "2010-08-01T00", 15.0, 179.0, +4.0),
        ("b", "B", "2010-08-01T00", 15.0, 181.0, -4.0),
    )

    assert pairs_to_swap(states, 1) == [("a", "b")]


def test_states_take_the_models_deepening_from_their_recordings_by_name():
    records = [{"name": "a", "storm": "A"}, {"name": "b", "storm": "B"}, {"name": "never recorded", "storm": "C"}]
    gathered = {"name": np.array(["b", "a"]), "model_deepening_hpa": np.array([-1.0, 2.0])}

    joined = with_the_models_deepening(records, gathered).set_index("name").model_deepening_hpa

    assert joined.to_dict() == {"a": 2.0, "b": -1.0}


def _bump(lat: float, lon: float) -> np.ndarray:
    km = km_between(lat, lon, GRID_LAT[:, None], GRID_LON[None, :])
    return np.exp(-((km / 150.0) ** 2))


@pytest.mark.parametrize("recipient", [(18.3, 131.7), (14.9, 359.8), (-22.0, 0.1)])
def test_what_is_cut_round_one_storm_lies_centre_on_centre_round_another(recipient):
    donor = (abs(recipient[0]) / recipient[0] * 16.1, 205.2)
    size = window_size(max(abs(donor[0]), abs(recipient[0])), GRID_LAT, GRID_LON)
    cut_from = window_round(*donor, GRID_LAT, GRID_LON, size)
    laid_in = window_round(*recipient, GRID_LAT, GRID_LON, size)

    field = np.zeros((len(GRID_LAT), len(GRID_LON)))
    field[laid_in.rows, laid_in.columns] = _bump(*donor)[cut_from.rows, cut_from.columns]

    row, column = np.unravel_index(field.argmax(), field.shape)
    assert float(km_between(*recipient, GRID_LAT[row], GRID_LON[column])) < 45.0


@pytest.mark.parametrize("lat", [8.0, 21.5, 34.0])
def test_a_swap_is_made_in_full_near_the_storm_and_not_at_all_past_its_edge(lat):
    window = window_round(lat, 140.0, GRID_LAT, GRID_LON, window_size(lat, GRID_LAT, GRID_LON))
    km = km_between(lat, 140.0, GRID_LAT[window.rows][:, None], GRID_LON[window.columns][None, :])

    assert np.all(window.weight[km <= FULL_KM] == 1.0)
    assert np.all(window.weight[km >= EDGE_KM] == 0.0)
    between = (km > FULL_KM) & (km < EDGE_KM)
    assert np.all((window.weight[between] > 0.0) & (window.weight[between] < 1.0))


def test_a_window_holds_the_whole_swap_for_the_storm_nearer_the_pole():
    window = window_round(34.0, 140.0, GRID_LAT, GRID_LON, window_size(34.0, GRID_LAT, GRID_LON))

    rim = np.concatenate([window.weight[0], window.weight[-1], window.weight[:, 0], window.weight[:, -1]])
    assert np.all(rim == 0.0)


def test_the_swap_made_elsewhere_reaches_nothing_the_storms_depth_is_measured_from():
    storm = (20.0, 140.0)
    elsewhere = windows_for(storm, 20.0, GRID_LAT, GRID_LON)[ELSEWHERE_KM]

    km_from_storm = km_between(*storm, GRID_LAT[elsewhere.rows][:, None], GRID_LON[elsewhere.columns][None, :])
    assert km_from_storm[elsewhere.weight > 0.0].min() > FULL_KM


def test_a_swap_too_near_the_pole_is_refused():
    with pytest.raises(ValueError, match="pole"):
        window_size(75.0, GRID_LAT, GRID_LON)


def test_a_block_that_takes_adds_the_donors_where_the_swap_is_full_and_its_own_where_it_is_not():
    live, own, donor = np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0]), np.array([10.0, 10.0, 10.0])
    weight = np.array([1.0, 0.5, 0.0])

    np.testing.assert_allclose(what_is_added(live, own, donor, weight, takes=True, rest_held=False), [10.0, 5.5, 1.0])
    np.testing.assert_allclose(what_is_added(live, own, donor, weight, takes=True, rest_held=True), [10.0, 6.0, 2.0])
    np.testing.assert_allclose(what_is_added(live, own, donor, weight, takes=False, rest_held=True), own)


def _window_round_a_storm(lat: float = 18.0):
    return window_round(lat, 140.0, GRID_LAT, GRID_LON, window_size(lat, GRID_LAT, GRID_LON))


def _km_from_the_middle(window) -> tuple[np.ndarray, np.ndarray]:
    """(row, column) each: how far north and how far east of the window's middle each point lies."""
    lats = GRID_LAT[window.rows]
    north = _KM_A_DEGREE * (lats - lats[len(lats) // 2])
    columns = np.arange(len(window.columns)) - len(window.columns) // 2
    east = _KM_A_DEGREE * 360.0 / len(GRID_LON) * np.cos(np.radians(lats))[:, None] * columns[None, :]
    return np.broadcast_to(north[:, None], east.shape), east


def test_weather_that_slopes_evenly_across_a_storm_is_all_in_the_broad_part():
    window = _window_round_a_storm()
    north, east = _km_from_the_middle(window)
    slope = 0.01 * north + 0.02 * east

    near_the_storm = np.hypot(north, east) <= FULL_KM / 2
    np.testing.assert_allclose(broad_part(slope, window.smoothing)[near_the_storm], slope[near_the_storm], atol=0.3)


def test_an_even_level_is_all_in_the_broad_part_right_to_the_windows_rim():
    window = _window_round_a_storm()

    np.testing.assert_allclose(broad_part(np.full(window.weight.shape, 7.0), window.smoothing), 7.0, rtol=1e-5)


def test_a_storms_core_is_nearly_all_in_the_fine_part():
    window = _window_round_a_storm()
    north, east = _km_from_the_middle(window)
    core = np.exp(-(np.hypot(north, east) / 150.0) ** 2)

    assert broad_part(core, window.smoothing).max() < 0.1
    assert part_taken(FINE, window.smoothing)(core).max() > 0.9


@pytest.mark.parametrize("lat", [8.0, 34.0])
def test_a_point_is_spread_as_far_east_and_west_as_north_and_south_whatever_its_latitude(lat):
    window = _window_round_a_storm(lat)
    north, east = _km_from_the_middle(window)
    point = np.zeros(window.weight.shape)
    point[point.shape[0] // 2, point.shape[1] // 2] = 1.0

    spread = broad_part(point, window.smoothing)

    def typical(km: np.ndarray) -> float:
        return float(np.sqrt((spread * km**2).sum() / spread.sum()))

    assert typical(north) == pytest.approx(BROAD_KM, rel=0.1)
    assert typical(east) == pytest.approx(BROAD_KM, rel=0.1)


def test_swapping_the_broad_part_and_the_fine_part_changes_between_them_what_swapping_all_of_it_does():
    window = _window_round_a_storm()
    rng = np.random.default_rng(0)
    live, own, donor = rng.normal(size=(3, 4, *window.weight.shape))

    def change(part) -> np.ndarray:
        return what_is_added(live, own, donor, window.weight, takes=True, rest_held=False, part=part) - live

    whole = what_is_added(live, own, donor, window.weight, takes=True, rest_held=False) - live
    parts = change(part_taken(BROAD, window.smoothing)) + change(part_taken(FINE, window.smoothing))
    np.testing.assert_allclose(parts, whole, atol=1e-5)


def test_a_swap_takes_from_round_the_donor_where_it_lands_round_the_recipient_unless_told_otherwise():
    assert Swap("made elsewhere", frozenset({0}), rest_held=True, km_east=ELSEWHERE_KM).taken_from == ELSEWHERE_KM
    assert Swap("from elsewhere", frozenset({0}), rest_held=False, taken_km_east=ELSEWHERE_KM).km_east == 0.0


@pytest.mark.parametrize("name", SWAP_SETS)
def test_every_place_a_swap_takes_from_or_lands_on_has_a_window(name):
    windows = windows_for((20.0, 140.0), 20.0, GRID_LAT, GRID_LON)

    assert {place for swap in SWAP_SETS[name] for place in (swap.km_east, swap.taken_from)} <= set(windows)


@pytest.mark.parametrize("name", SWAP_SETS)
def test_no_two_swaps_of_a_set_go_by_the_same_label(name):
    labels = [swap.label for swap in SWAP_SETS[name]]

    assert len(set(labels)) == len(labels)


def test_one_set_of_swaps_does_not_pass_for_anothers_stored_results(tmp_path):
    pair = [
        StormState(name, "tropical", np.datetime64("2010-08-01T12"), 20.0, 140.0) for name in ("one-2010", "other-2010")
    ]

    assert swap_path(tmp_path, pair, EACH_GROUP) != swap_path(tmp_path, pair, GLOBE_BLOCKS_APART)


def _stepped(blocks, start: np.ndarray, swap: Swap | None = None, own=None, donor=None):
    """A stream handed from block to block, each adding to it: the stream at the end, and what each block added."""
    stream, added = start, {}
    for index, block in enumerate(blocks):
        live = block(stream)
        if swap and (index in swap.blocks or swap.rest_held):
            live = what_is_added(live, own[index], donor[index], 1.0, index in swap.blocks, swap.rest_held)
        added[index] = live
        stream = stream + live
    return stream, added


# A stream of three numbers: what the storm starts with, what is made ready from it, and its deepening.
def _makes_ready(stream):
    return np.array([0.0, 3.0 * stream[0], 0.0])


def _deepens(stream):
    return np.array([0.0, 0.0, 2.0 * stream[1]])


_NETWORK = (_makes_ready, _deepens)
_RECIPIENT, _DONOR = np.array([1.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0])


def _share_followed(swap: Swap) -> float:
    (_, _, own_deepening), own = _stepped(_NETWORK, _RECIPIENT)
    (_, _, donors_deepening), donor = _stepped(_NETWORK, _DONOR)
    (_, _, deepening), _ = _stepped(_NETWORK, _RECIPIENT, swap, own, donor)
    return share(np.array([deepening - own_deepening]), np.array([donors_deepening - own_deepening]))


@pytest.mark.parametrize("rest_held", [True, False])
def test_the_block_that_deepens_the_storm_carries_the_deepening_across(rest_held):
    assert _share_followed(Swap("the block that deepens", frozenset({1}), rest_held)) == pytest.approx(1.0)


def test_a_block_that_only_makes_ready_carries_the_deepening_across_when_later_blocks_are_free():
    assert _share_followed(Swap("makes ready, rest free", frozenset({0}), rest_held=False)) == pytest.approx(1.0)


def test_a_block_that_only_makes_ready_carries_nothing_across_when_later_blocks_are_held():
    assert _share_followed(Swap("makes ready, rest held", frozenset({0}), rest_held=True)) == pytest.approx(0.0)


_OUTCOMES = ("model_deepening_hpa", "model_surroundings_change_hpa", "model_east_km", "model_north_km")


def _rows(
    pairs: int = 30,
    carried: float = 0.6,
    depth_carried: float = 0.0,
    seed: int = 0,
    swaps: tuple[Swap, ...] = SWAPS,
    moved_anyway: float = 0.0,
    outcomes: tuple[str, ...] = _OUTCOMES,
) -> pd.DataFrame:
    """Steps from pairs swapped both ways, where every swap carries the same share of each outcome across.

    ``depth_carried`` is the share of the donor's extra depth at the start that shows up as deepening.
    ``moved_anyway`` is how far a recipient goes toward its donor whatever it is given; additions
    taken from away from the donor's storm do that and carry nothing more.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(pairs):
        names = (f"s{number}a", f"s{number}b")
        did = {name: dict(zip(outcomes, rng.normal(size=len(outcomes)))) for name in names}
        depth = {name: float(rng.uniform(5.0, 40.0)) for name in names}
        pair = "--".join(names)
        rows += [
            {"pair": pair, "recipient": name, "donor": None, "swap": NOTHING_SWAPPED, "depth_hpa": depth[name], **did[name]}
            for name in names
        ]
        for recipient, donor in (names, names[::-1]):
            for swap in swaps:
                toward_donor = moved_anyway + (0.0 if swap.taken_from != swap.km_east else carried)
                after = {
                    outcome: did[recipient][outcome]
                    + toward_donor * (did[donor][outcome] - did[recipient][outcome])
                    + 0.05 * rng.normal()
                    for outcome in outcomes
                }
                after["model_deepening_hpa"] += depth_carried * (depth[donor] - depth[recipient])
                rows.append(
                    {"pair": pair, "recipient": recipient, "donor": donor, "swap": swap.label, "depth_hpa": depth[recipient]}
                    | after
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("depth_carried", [0.0, 1.0])
def test_carrying_the_donors_deepening_is_told_from_carrying_its_storm_whole(depth_carried):
    table = followed(_rows(carried=1.0, depth_carried=depth_carried), "model_deepening_hpa")
    swapped = table[table.swap == SWAPS[0].label]

    of_deepening, of_depth = shares(swapped.change.to_numpy(), swapped[["gap", "deeper"]].to_numpy())

    assert of_deepening == pytest.approx(1.0, abs=0.05)
    assert of_depth == pytest.approx(depth_carried, abs=0.01)
    (_, _), (low, high) = share_ranges(swapped, ("gap", "deeper"))
    assert low < depth_carried < high


def test_the_share_says_how_far_recipients_went_toward_their_donors():
    table = followed(_rows(carried=0.6), "model_deepening_hpa")
    swapped = table[table.swap == SWAPS[0].label]

    assert share(swapped.change.to_numpy(), swapped.gap.to_numpy()) == pytest.approx(0.6, abs=0.03)
    low, high = share_range(swapped)
    assert low < 0.6 < high
    assert high - low < 0.1


def test_a_swap_is_left_out_where_the_storm_was_lost():
    rows = _rows()
    lost = (rows.recipient == "s0a") & (rows.swap == SWAPS[0].label)
    rows.loc[lost, "model_deepening_hpa"] = np.nan
    rows.loc[(rows.recipient == "s1b") & (rows.swap == NOTHING_SWAPPED), "model_deepening_hpa"] = np.nan

    table = followed(rows, "model_deepening_hpa")

    counted = table[table.swap == SWAPS[0].label]
    assert len(counted) == 2 * 30 - 3
    assert "s1a--s1b" not in set(counted.pair)


def test_the_report_gives_every_swap_a_line_for_every_outcome():
    lines = report_lines(_rows())

    for swap in SWAPS:
        assert sum(line.strip().startswith(swap.label + " ") for line in lines) == len(_OUTCOMES)
    assert lines[0].startswith("30 pairs of storms")


def test_the_report_says_when_there_are_too_few_swaps_to_score():
    lines = report_lines(_rows(pairs=3))

    assert any("too few swaps to say (6)" in line for line in lines)


def test_every_group_before_the_last_has_a_swap_from_away_from_the_donors_storm():
    made = {swap.label: swap for swaps in SWAP_SETS.values() for swap in swaps}

    for label in ("blocks 0 and 5", "blocks 0 and 5, which see the globe, rest free", "blocks 1 to 4, rest free", "blocks 6 to 8, rest free"):
        control = made[CONTROLS[label]]
        assert control.blocks == made[label].blocks
        assert control.taken_from != control.km_east
    held = {label for label, swap in made.items() if swap.rest_held}
    broad_parts = {swap.label for swap in SWAP_SETS[GLOBE_BLOCKS_APART] if swap.part == BROAD}
    assert not (held | broad_parts) & set(CONTROLS)


def test_what_a_storm_does_on_losing_its_own_is_not_counted_as_following_its_donor():
    rows = _rows(pairs=200, carried=0.3, moved_anyway=0.4, swaps=SWAP_SETS[GLOBE_BLOCKS_APART])
    table = followed(rows, "model_deepening_hpa")

    swapped = table[table.swap == "blocks 0 and 5"]
    beyond = beyond_controls(table)
    beyond = beyond[beyond.swap == "blocks 0 and 5"]

    assert share(swapped.change.to_numpy(), swapped.gap.to_numpy()) == pytest.approx(0.7, abs=0.03)
    assert share(beyond.change.to_numpy(), beyond.gap.to_numpy()) == pytest.approx(0.3, abs=0.05)
    assert len(beyond) == len(swapped)


def test_a_swap_is_not_set_against_its_control_where_either_lost_the_storm():
    rows = _rows(swaps=SWAPS + SWAP_SETS[GLOBE_BLOCKS_APART])
    control = CONTROLS["blocks 1 to 4, rest free"]
    rows.loc[(rows.recipient == "s0a") & (rows.swap == control), "model_deepening_hpa"] = np.nan

    beyond = beyond_controls(followed(rows, "model_deepening_hpa"))

    assert len(beyond[beyond.swap == "blocks 1 to 4, rest free"]) == 2 * 30 - 1
    assert len(beyond[beyond.swap == "blocks 6 to 8, rest free"]) == 2 * 30


def test_steps_from_two_sets_of_swaps_are_each_counted_once(tmp_path):
    files = {"first": SWAPS, "second": SWAP_SETS[GLOBE_BLOCKS_APART]}
    for name, swaps in files.items():
        (tmp_path / name).write_text(_rows(pairs=2, swaps=swaps).to_json(orient="records"))

    steps = steps_in([tmp_path / name for name in files])

    assert len(steps) == 2 * 2 * (1 + len(SWAPS) + len(SWAP_SETS[GLOBE_BLOCKS_APART]))


def test_the_report_lists_shares_beyond_the_controls_only_where_there_are_controls():
    heading = "taken on only with the additions from the donor's storm"

    assert not any(heading in line for line in report_lines(_rows()))
    assert sum(heading in line for line in report_lines(_rows(swaps=SWAP_SETS[GLOBE_BLOCKS_APART]))) == len(_OUTCOMES)


def test_near_the_centre_and_away_from_it_make_up_everywhere_a_swap_reaches():
    window = _window_round_a_storm()
    north, east = _km_from_the_middle(window)
    km = np.hypot(north, east)

    near, away = reach(window, NEAR), reach(window, AWAY)

    np.testing.assert_allclose(near + away, reach(window, EVERYWHERE), atol=1e-6)
    assert np.all(away[km <= NEAR_KM - 30.0] == 0.0)
    assert np.all(near[km >= NEAR_EDGE_KM + 30.0] == 0.0)
    assert near.max() == 1.0


def test_a_swap_made_near_the_centre_leaves_what_a_block_adds_further_out_as_it_was():
    window = _window_round_a_storm()
    north, east = _km_from_the_middle(window)
    rng = np.random.default_rng(0)
    live, own, donor = rng.normal(size=(3, 4, *window.weight.shape))

    added = what_is_added(live, own, donor, reach(window, NEAR), takes=True, rest_held=False)

    further_out = np.hypot(north, east) >= NEAR_EDGE_KM + 30.0
    np.testing.assert_array_equal(added[..., further_out], live[..., further_out])
    assert np.abs(added - live)[..., ~further_out].max() > 0.1


def test_every_swap_of_the_fine_part_of_block_5_is_made_again_from_away_from_the_donors_storm():
    made = {swap.label: swap for swap in SWAP_SETS[BLOCK_5_FINE]}
    true_swaps = [swap for swap in made.values() if swap.taken_from == swap.km_east]

    assert {swap.where for swap in true_swaps} == {EVERYWHERE, NEAR, AWAY}
    assert len(made) == 2 * len(true_swaps)
    for swap in true_swaps:
        control = made[CONTROLS[swap.label]]
        assert (control.blocks, control.part, control.where) == (frozenset({5}), FINE, swap.where)
        assert control.taken_from == ELSEWHERE_KM


def _paired_most_unlike(count: int = 12) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    rng = np.random.default_rng(1)
    states = _states(
        *(
            (f"s{number}", f"S{number}", "2010-08-01T00", 15.0 + rng.uniform(-2, 2), 140.0 + rng.uniform(-5, 5), rng.normal())
            for number in range(2 * count)
        )
    )
    return states, pairs_to_swap(states[states.model_deepening_hpa.abs() > 0.0], count)


def test_states_paired_again_keep_no_partner_they_had_and_are_each_in_one_pair():
    states, pairs = _paired_most_unlike()

    again = paired_again(states, pairs)

    names = [name for pair in again for name in pair]
    assert len(names) == len(set(names))
    assert set(names) <= {name for pair in pairs for name in pair}
    assert not {frozenset(pair) for pair in again} & {frozenset(pair) for pair in pairs}
    assert len(again) >= len(pairs) - 2


def test_states_paired_again_are_still_paired_like_with_like():
    states = _states(
        ("a", "A", "2010-08-01T00", 15.0, 140.0, +4.0),
        ("b", "B", "2010-08-01T00", 15.0, 140.0, -4.0),
        ("c", "C", "2010-08-01T00", 45.0, 140.0, +3.0),
        ("d", "D", "2010-08-01T00", 45.0, 140.0, -3.0),
    )

    assert paired_again(states, [("a", "b"), ("c", "d")]) == []


def test_a_state_in_two_pairs_is_scored_in_each():
    first = _rows(pairs=20)
    names = sorted(set(first.recipient))
    again = first.assign(
        pair=first.recipient.map(lambda name: f"again-{names.index(name) // 2 % 10}"),
    )

    table = followed(pd.concat([first, again], ignore_index=True), "model_deepening_hpa")

    assert len(table[table.swap == SWAPS[0].label]) == 2 * 2 * 20


def test_every_swap_that_narrows_motion_down_is_made_again_from_away_from_the_donors_storm():
    made = {swap.label: swap for swap in SWAP_SETS[MOTION_NARROWED]}
    true_swaps = [swap for swap in made.values() if swap.taken_from == swap.km_east]

    assert len(made) == 2 * len(true_swaps)
    for swap in true_swaps:
        control = made[CONTROLS[swap.label]]
        assert (control.blocks, control.part, control.where) == (swap.blocks, swap.part, swap.where)
        assert control.taken_from == ELSEWHERE_KM
        assert not swap.rest_held and not control.rest_held


def test_motion_is_narrowed_a_block_at_a_time_up_to_the_group_already_swapped():
    whole = [swap.blocks for swap in SWAP_SETS[MOTION_NARROWED] if swap.part == WHOLE and 9 not in swap.blocks]

    assert sorted(set(whole), key=len) == [frozenset(range(1, last + 1)) for last in (1, 2, 3, 4)]
    assert {swap.label for swap in SWAPS} >= {"blocks 1 to 4, rest free", "block 9, rest free"} & {
        swap.label for swap in SWAP_SETS[MOTION_NARROWED]
    } != set()


_FINER_MOTION = ("model_east_finer_km", "model_north_finer_km")


def test_the_report_scores_motion_placed_between_grid_points_only_where_it_was_measured():
    heading = "with the centre placed between grid points"

    assert not any(heading in line for line in report_lines(_rows()))
    assert sum(heading in line for line in report_lines(_rows(outcomes=_OUTCOMES + _FINER_MOTION))) == len(_FINER_MOTION)


def test_a_step_in_two_sets_keeps_what_only_the_later_set_measured(tmp_path):
    earlier, later = _rows(pairs=2), _rows(pairs=2, outcomes=_OUTCOMES + _FINER_MOTION)
    for name, rows in (("earlier", earlier), ("later", later)):
        (tmp_path / name).write_text(rows.to_json(orient="records"))

    steps = steps_in([tmp_path / "earlier", tmp_path / "later"])

    assert len(steps) == len(earlier)
    assert steps[list(_FINER_MOTION)].notna().all().all()
    assert steps[list(_OUTCOMES)].to_numpy() == pytest.approx(earlier[list(_OUTCOMES)].to_numpy())
