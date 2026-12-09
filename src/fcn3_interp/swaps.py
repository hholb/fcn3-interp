"""Which storms swap what their blocks add, which blocks, and where on the model's grid.

    uv run python -m fcn3_interp.swaps results/storm_signals/tropical.npz cases/tropical-states.json
    uv run python -m fcn3_interp.swaps --again cases/tropical-swaps.json

A block hands on what it received plus something it adds. A swap gives one
storm (the recipient), round its centre, what chosen blocks added round
another storm (the donor) in the donor's own step. If those blocks do the
work of deepening a storm, the recipient's deepening follows the donor's.

Swapping everything a block hands on would move the whole storm across, and
the forecast would follow at any block. Swapping only what blocks add leaves
the recipient its own storm and asks which blocks change it.

Each choice of blocks is swapped twice. With the rest free, later blocks
answer to what the chosen ones now add, so the result counts everything the
chosen blocks set in motion. With the rest held to what they added in the
recipient's own step, it counts only what the chosen blocks add themselves.

A second set of swaps takes apart the two blocks that see the whole globe.
It swaps each alone, swaps only the broad part or only the fine part of what
blocks add, and gives the recipient what the donor's blocks added well away
from the donor's storm.

A third set narrows to the fine part of what block 5 adds, swapped everywhere
the swap reaches, only near the storm's centre, and only away from it.

Pairs chosen for deepening most unlike each other leave a recipient's own
deepening the opposite of its donor's, so losing its own passes for following
the donor. The second command pairs the same states again at random, which
leaves the two unrelated.
"""

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.storms import km_between

BLOCKS = 10
EVERY_BLOCK = frozenset(range(BLOCKS))
CHOICES = {
    "blocks 0 and 5, which see the globe": frozenset({0, 5}),
    "blocks 1 to 4": frozenset({1, 2, 3, 4}),
    "blocks 6 to 8": frozenset({6, 7, 8}),
    "block 9": frozenset({9}),
}
# A swap is made in full this near the storm's centre, which takes in the ring its depth is
# measured against, and falls away to nothing at the edge.
FULL_KM = 1000.0
EDGE_KM = 1500.0
# The same swap made this far to the east touches nothing within reach of the storm.
ELSEWHERE_KM = 3000.0
NOTHING_SWAPPED = "nothing swapped"
WHOLE, BROAD, FINE = "all of it", "the broad part", "the fine part"
# The broad part of what a block adds is what is left once each point is spread over its
# neighbours this far, as a Gaussian's width. Features about 1,000 km across are halved, so
# a storm's own core falls in the fine part and the weather it sits in falls in the broad.
BROAD_KM = 400.0
EVERYWHERE, NEAR, AWAY = "everywhere it reaches", "near the centre", "away from the centre"
# Near the centre takes in a storm's core and the winds round it. A point counts wholly as
# near within the first distance and not at all past the second, so half at 300 km.
NEAR_KM = 200.0
NEAR_EDGE_KM = 400.0

# Storms are paired only where the swap puts like with like: the same side of the equator,
# about the same latitude (the grid's columns narrow toward the poles) and time of day
# (the blocks carry the Sun).
LATITUDES_APART = 5.0
HOURS_APART = 3.0
# A pair whose storms deepen alike has nothing for the recipient to follow.
SMALLEST_GAP_HPA = 2.0
_KM_PER_DEGREE = 111.195


@dataclass(frozen=True)
class Swap:
    label: str
    blocks: frozenset[int]
    """The blocks that add what they added for the donor."""
    rest_held: bool
    """Whether the other blocks add what they added in the recipient's own step, or answer freely."""
    km_east: float = 0.0
    """How far east of the recipient's storm the swap is made."""
    part: str = WHOLE
    """Whether all of what the blocks add is swapped, or only its broad or its fine part."""
    taken_km_east: float | None = None
    """How far east of the donor's storm its additions are taken from, where that is not ``km_east``."""
    where: str = EVERYWHERE
    """Whether the swap is made everywhere it reaches, or only near the centre or away from it."""

    @property
    def taken_from(self) -> float:
        return self.km_east if self.taken_km_east is None else self.taken_km_east


OWN = Swap("its own additions", EVERY_BLOCK, rest_held=True)
GLOBE_BLOCKS = frozenset({0, 5})
_GROUPS_BEFORE_THE_LAST = (
    ("blocks 0 and 5", GLOBE_BLOCKS),
    ("blocks 1 to 4", CHOICES["blocks 1 to 4"]),
    ("blocks 6 to 8", CHOICES["blocks 6 to 8"]),
)
EACH_GROUP = "each-group"
GLOBE_BLOCKS_APART = "blocks-0-and-5-apart"
BLOCK_5_FINE = "block-5-fine-part"
MOTION_NARROWED = "motion-narrowed"
FROM_ELSEWHERE = f", from {ELSEWHERE_KM:,.0f} km east of the donor"
_BLOCKS_FROM_THE_FIRST_LOCAL_ONE = (
    ("block 1", frozenset({1})),
    ("blocks 1 and 2", frozenset({1, 2})),
    ("blocks 1 to 3", frozenset({1, 2, 3})),
    ("blocks 1 to 4", CHOICES["blocks 1 to 4"]),
)


def _beside_its_control(label: str, blocks: frozenset[int]) -> tuple[Swap, Swap]:
    """A swap with the rest free, and the same taking the donor's additions from where its storm is not."""
    return (
        Swap(f"{label}, rest free", blocks, rest_held=False),
        Swap(f"{label}{FROM_ELSEWHERE}", blocks, rest_held=False, taken_km_east=ELSEWHERE_KM),
    )


def _fine_part_by_place(label: str, blocks: frozenset[int]) -> tuple[Swap, ...]:
    """The fine part swapped everywhere, near the centre and away from it, each beside its control."""
    return tuple(
        Swap(
            f"{label}, {FINE}{place}{source}",
            blocks,
            rest_held=False,
            part=FINE,
            where=where,
            taken_km_east=taken,
        )
        for where, place in ((EVERYWHERE, ""), (NEAR, f", {NEAR}"), (AWAY, f", {AWAY}"))
        for taken, source in ((None, ""), (ELSEWHERE_KM, FROM_ELSEWHERE))
    )


SWAP_SETS: dict[str, tuple[Swap, ...]] = {
    EACH_GROUP: (
        *(
            Swap(f"{label}, rest {'held' if held else 'free'}", blocks, held)
            for label, blocks in CHOICES.items()
            for held in (True, False)
        ),
        Swap("all ten blocks", EVERY_BLOCK, rest_held=True),
        Swap(f"all ten blocks, {ELSEWHERE_KM:,.0f} km to the east", EVERY_BLOCK, rest_held=True, km_east=ELSEWHERE_KM),
    ),
    # Every swap here leaves the rest free: held, no group before block 9 moved the storm.
    GLOBE_BLOCKS_APART: (
        Swap("block 0", frozenset({0}), rest_held=False),
        Swap("block 5", frozenset({5}), rest_held=False),
        Swap("blocks 0 and 5", GLOBE_BLOCKS, rest_held=False),
        # Additions from where the donor's storm is not show what a storm does on losing its
        # own, whatever it is given: that alone moves it toward a donor chosen for being unlike it.
        *(
            Swap(
                f"{label}{FROM_ELSEWHERE}",
                blocks,
                rest_held=False,
                taken_km_east=ELSEWHERE_KM,
            )
            for label, blocks in _GROUPS_BEFORE_THE_LAST
        ),
        *(
            Swap(f"{label}, {part}", blocks, rest_held=False, part=part)
            for label, blocks in _GROUPS_BEFORE_THE_LAST
            for part in (BROAD, FINE)
        ),
    ),
    # Each swap is made twice, the second time with additions from where the donor's storm is not.
    BLOCK_5_FINE: _fine_part_by_place("block 5", frozenset({5})),
    # Motion is written by block 9 and set before it: by which block, and at the storm or round it.
    MOTION_NARROWED: (
        *(swap for label, blocks in _BLOCKS_FROM_THE_FIRST_LOCAL_ONE for swap in _beside_its_control(label, blocks)),
        *_fine_part_by_place("blocks 1 to 4", CHOICES["blocks 1 to 4"]),
        *_beside_its_control("block 9", CHOICES["block 9"]),
    ),
}
_PLACES_KM_EAST = sorted(
    {place for swaps in SWAP_SETS.values() for swap in swaps for place in (swap.km_east, swap.taken_from)}
)


def _taken_from_elsewhere(swap: Swap) -> bool:
    return swap.taken_from != swap.km_east


def control_for(swap: Swap, swaps: tuple[Swap, ...]) -> Swap | None:
    """The swap that differs only in taking the donor's additions from where its storm is not."""
    if _taken_from_elsewhere(swap):
        return None
    alike_but_for_the_place = (
        other
        for other in swaps
        if _taken_from_elsewhere(other) and replace(other, label=swap.label, taken_km_east=None) == swap
    )
    return next(alike_but_for_the_place, None)


_EVERY_SWAP = tuple(swap for swaps in SWAP_SETS.values() for swap in swaps)
CONTROLS: dict[str, str] = {
    swap.label: control.label for swap in _EVERY_SWAP if (control := control_for(swap, _EVERY_SWAP)) is not None
}


def _all_of_it(difference):
    return difference


def what_is_added(live, own, donor, weight, takes: bool, rest_held: bool, part: Callable = _all_of_it):
    """What a block adds once the swap is made, wherever the swap reaches.

    ``live`` is what it would add now, ``own`` what it added in the
    recipient's own step and ``donor`` what it added for the donor. ``weight``
    says how fully the swap is made at each point, and ``part`` takes from
    the difference between the donor's additions and the recipient's the
    part that is swapped.
    """
    kept = own if rest_held else live
    return kept + weight * part(donor - kept) if takes else kept


def how_fully(km: np.ndarray, full_km: float = FULL_KM, edge_km: float = EDGE_KM) -> np.ndarray:
    """How fully a swap is made at a distance from its centre: 1 near it, easing to 0 at the edge."""
    across = np.clip((km - full_km) / (edge_km - full_km), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * across))


@dataclass(frozen=True)
class Smoothing:
    """How each point of a window is spread over its neighbours, to leave what is broad."""

    along_rows: object
    """(row, column, column): for each row, the share of each column that goes to each column."""
    down_columns: object
    """(row, row): the share of each row, second, that goes to each row, first."""


def _spread_over(km: np.ndarray, receiving: int) -> np.ndarray:
    """Gaussian shares between points this far apart, adding to 1 over what each receiving point takes in."""
    shares = np.exp(-0.5 * (km / BROAD_KM) ** 2)
    return (shares / shares.sum(axis=receiving, keepdims=True)).astype(np.float32)


def smoothing_over(lats: np.ndarray, columns: int, degrees_a_column: float) -> Smoothing:
    """The smoothing for a window on these rows, whose columns lie closer together toward the poles."""
    steps = np.abs(np.arange(columns)[:, None] - np.arange(columns)[None, :])
    km_a_column = _KM_PER_DEGREE * degrees_a_column * np.cos(np.radians(lats))
    return Smoothing(
        along_rows=_spread_over(km_a_column[:, None, None] * steps, receiving=-2),
        down_columns=_spread_over(_KM_PER_DEGREE * np.abs(lats[:, None] - lats[None, :]), receiving=-1),
    )


def broad_part(field, smoothing: Smoothing):
    """What is broad in a (..., row, column) field. Works alike on arrays and on the model's tensors."""
    along_rows = (field[..., None, :] @ smoothing.along_rows)[..., 0, :]
    return smoothing.down_columns @ along_rows


def part_taken(part: str, smoothing: Smoothing) -> Callable:
    """The part of a difference in additions that a swap carries across."""
    if part == WHOLE:
        return _all_of_it
    if part == BROAD:
        return lambda difference: broad_part(difference, smoothing)
    if part == FINE:
        return lambda difference: difference - broad_part(difference, smoothing)
    raise ValueError(f"No part of what a block adds is called {part!r}")


@dataclass(frozen=True)
class Window:
    """The part of a grid a swap reaches."""

    rows: slice
    columns: np.ndarray
    """Column numbers, which run on round the globe past the grid's last column."""
    weight: np.ndarray
    """(row, column): how fully the swap is made at each point."""
    smoothing: Smoothing
    near: np.ndarray
    """(row, column): how far each point counts as near the centre, 1 at it and 0 well away."""


def reach(window: Window, where: str) -> np.ndarray:
    """How fully a swap is made at each point of its window, for a swap made only there."""
    if where == EVERYWHERE:
        return window.weight
    if where == NEAR:
        return window.weight * window.near
    if where == AWAY:
        return window.weight * (1.0 - window.near)
    raise ValueError(f"No part of a swap's reach is called {where!r}")


def window_size(most_poleward: float, grid_lat: np.ndarray, grid_lon: np.ndarray) -> tuple[int, int]:
    """Rows and columns either side of a centre that hold a whole swap, for centres no nearer the pole than this."""
    degrees_a_row = float(np.median(np.abs(np.diff(grid_lat))))
    rows = int(np.ceil(EDGE_KM / (_KM_PER_DEGREE * degrees_a_row))) + 1
    poleward_edge = abs(most_poleward) + rows * degrees_a_row
    if poleward_edge >= 80.0:
        raise ValueError(f"A swap round latitude {most_poleward:.1f} would reach the pole")
    km_a_column = _KM_PER_DEGREE * np.cos(np.radians(poleward_edge)) * 360.0 / len(grid_lon)
    return rows, int(np.ceil(EDGE_KM / km_a_column)) + 1


def east_of(lat: float, lon: float, km: float) -> tuple[float, float]:
    return lat, (lon + km / (_KM_PER_DEGREE * np.cos(np.radians(lat)))) % 360.0


def window_round(lat: float, lon: float, grid_lat: np.ndarray, grid_lon: np.ndarray, size: tuple[int, int]) -> Window:
    """The window of a given size centred on the grid point nearest a place.

    Windows of one size line up point for point, so what is cut from one
    storm's window lies centre on centre in another's.
    """
    rows, columns = size
    row = int(np.abs(grid_lat - lat).argmin())
    column = int(np.abs((grid_lon - lon + 180.0) % 360.0 - 180.0).argmin())
    if row - rows < 0 or row + rows >= len(grid_lat):
        raise ValueError(f"A swap round latitude {lat:.1f} runs off the grid")
    inside = slice(row - rows, row + rows + 1)
    across = (column + np.arange(-columns, columns + 1)) % len(grid_lon)
    km = km_between(lat, lon, grid_lat[inside][:, None], grid_lon[across][None, :])
    smoothing = smoothing_over(grid_lat[inside], len(across), 360.0 / len(grid_lon))
    near = how_fully(km, NEAR_KM, NEAR_EDGE_KM).astype(np.float32)
    return Window(inside, across, how_fully(km).astype(np.float32), smoothing, near)


def windows_for(
    centre: tuple[float, float], most_poleward: float, grid_lat: np.ndarray, grid_lon: np.ndarray
) -> dict[float, Window]:
    """A storm's windows, by how far east of it each lies: round the storm itself, and elsewhere."""
    size = window_size(most_poleward, grid_lat, grid_lon)
    return {
        km_east: window_round(*east_of(*centre, km_east), grid_lat, grid_lon, size) for km_east in _PLACES_KM_EAST
    }


def local_hours(times, lons) -> np.ndarray:
    """The hour of the day by the Sun at each place and time."""
    utc = pd.to_datetime(pd.Series(list(times))).dt.hour.to_numpy(dtype=float)
    return (utc + np.asarray(lons, dtype=float) % 360.0 / 15.0) % 24.0


def _hours_between(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    return np.abs((one - other + 12.0) % 24.0 - 12.0)


def alike(states: pd.DataFrame) -> np.ndarray:
    """(state, state): whether two states are of different storms that a swap puts like with like."""
    lat = states.lat.to_numpy(dtype=float)
    hour = local_hours(states.time, states.lon)
    storm = states.storm.to_numpy()
    return (
        (storm[:, None] != storm[None, :])
        & (np.sign(lat)[:, None] == np.sign(lat)[None, :])
        & (np.abs(np.abs(lat)[:, None] - np.abs(lat)[None, :]) <= LATITUDES_APART)
        & (_hours_between(hour[:, None], hour[None, :]) <= HOURS_APART)
    )


def pairs_to_swap(states: pd.DataFrame, count: int) -> list[tuple[str, str]]:
    """Up to ``count`` pairs of storm-states to swap between, by name; each state is in one pair at most.

    ``states`` has each state's name, storm, time, lat, lon and
    ``model_deepening_hpa``. The pairs whose storms the model deepens most
    differently come first, since they say most about whether one follows
    the other.
    """
    known = states.dropna(subset=["model_deepening_hpa"]).reset_index(drop=True)
    deepening = known.model_deepening_hpa.to_numpy(dtype=float)
    gap = np.abs(deepening[:, None] - deepening[None, :])
    candidates = np.argwhere(np.triu(alike(known) & (gap >= SMALLEST_GAP_HPA), 1))
    widest_first = candidates[np.argsort(-gap[candidates[:, 0], candidates[:, 1]], kind="stable")]
    return _by_name(known, _each_state_once(widest_first.tolist(), count))


def _each_state_once(candidates: Iterable[Sequence[int]], count: int) -> list[tuple[int, int]]:
    """The first ``count`` candidate pairs, in order, that use no state twice."""
    paired: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for one, other in candidates:
        if len(pairs) == count:
            break
        if one in paired or other in paired:
            continue
        paired |= {one, other}
        pairs.append((one, other))
    return pairs


def _by_name(states: pd.DataFrame, pairs: list[tuple[int, int]]) -> list[tuple[str, str]]:
    return [(str(states.name[one]), str(states.name[other])) for one, other in pairs]


def paired_again(states: pd.DataFrame, pairs: Sequence[Sequence[str]], seed: int = 0) -> list[tuple[str, str]]:
    """The states of these pairs paired afresh at random, like with like, none with the partner it had.

    What one of a pair does then says nothing of what the other does. A few
    states may be left without a partner.
    """
    had = {frozenset(pair) for pair in pairs}
    again = states[states.name.isin({name for pair in pairs for name in pair})].reset_index(drop=True)
    candidates = [
        (one, other)
        for one, other in np.argwhere(np.triu(alike(again), 1)).tolist()
        if frozenset((again.name[one], again.name[other])) not in had
    ]
    in_any_order = np.random.default_rng(seed).permutation(len(candidates))
    return _by_name(again, _each_state_once((candidates[at] for at in in_any_order), len(pairs)))


def with_the_models_deepening(records: list[dict], gathered: dict) -> pd.DataFrame:
    """Storm-states joined by name to how much the model deepened each in its recorded step."""
    deepening = pd.DataFrame(
        {"name": np.asarray(gathered["name"]).astype(str), "model_deepening_hpa": gathered["model_deepening_hpa"]}
    )
    return pd.DataFrame(records).merge(deepening, on="name", how="inner")


def _most_unlike(gathered: Path, states: Path, count: int) -> tuple[list[dict], list[tuple[str, str]]]:
    records = json.loads(states.read_text())
    with np.load(gathered) as stored:
        known = with_the_models_deepening(records, {key: stored[key] for key in ("name", "model_deepening_hpa")})
    return records, pairs_to_swap(known, count)


def _again(pairs: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    had = json.loads(pairs.read_text())
    records = [record for pair in had for record in pair]
    return records, paired_again(pd.DataFrame(records), [[record["name"] for record in pair] for pair in had])


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose pairs of storm-states to swap between")
    parser.add_argument("gathered", type=Path, nargs="?", help="a population's gathered recordings")
    parser.add_argument("states", type=Path, nargs="?")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--again", type=Path, help="pairs already chosen, whose states are paired afresh at random")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.again:
        (records, pairs), out = _again(args.again), args.again.with_name(f"{args.again.stem}-paired-again.json")
    elif args.gathered and args.states:
        records, pairs = _most_unlike(args.gathered, args.states, args.count)
        out = args.states.with_name(args.states.name.replace("-states", "-swaps"))
    else:
        parser.error("give a population's gathered recordings and its states, or --again with pairs already chosen")
    by_name = {record["name"]: record for record in records}
    out = args.out or out
    out.write_text(json.dumps([[by_name[one], by_name[other]] for one, other in pairs], indent=1) + "\n")
    print(f"{len(pairs)} pairs written to {out}")


if __name__ == "__main__":
    main()
