"""Does a storm follow the storm that some of its blocks' additions came from?

    uv run python -m fcn3_interp.swap_report results/storm_signals/tropical-swaps-each-group.json

Results of more than one set of swaps can be given together, so that a swap
made in one set is scored against its control made in another.

For each choice of blocks, the share says how far the recipient's storm went
from what it did in its own step toward what the donor's storm did: 1 is all
the way, 0 is not at all. It is fitted over every swap at once, so pairs
whose storms differ most count most. The range is from drawing the pairs
again with replacement.

With the rest free the share counts everything the chosen blocks set in
motion in later blocks; with the rest held, only what they add themselves.
The swap made far to the east should leave the storm as it was. Additions
taken from far to the east of the donor know nothing of the donor's storm. A
recipient given them still moves toward its donor, because it loses what it
would have done itself: a storm that falls back to what storms do on average
scores a half. So only what a swap does beyond that one counts as the donor's
storm carried across. Those shares are listed apart and are of something
else: of what set the donor's storm apart from the other storms, how much the
recipient took on with the additions from the donor's storm and not with the
ones from away from it. 1 is all of it, 0 is none.

Deepening gets two shares. Blocks may carry across what the donor's storm
did, or the donor's storm itself, and a recipient that takes on a deeper
storm whole looks as if it deepened. So its change is set against both how
much more the donor deepened and how much deeper the donor was to begin
with. Additions that carry only the deepening score 1 and 0; additions that
carry the storm whole score 1 and 1.
"""

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.signal_report import MODELS_OWN
from fcn3_interp.swaps import CONTROLS, NOTHING_SWAPPED

DRAWS = 2000
FEWEST_SWAPS = 10
LABEL_ROOM = 52
DEEPENING = "model_deepening_hpa"
STARTING_DEPTH = "depth_hpa"


def followed(rows: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """For each swap made: how the recipient's outcome changed, and how far the donor's was from it.

    Swaps are left out where the storm was lost in any of the three steps.
    """
    own = rows[rows.swap == NOTHING_SWAPPED].drop_duplicates("recipient").set_index("recipient")
    made = rows[rows.swap != NOTHING_SWAPPED]

    def donors_less_own(column: str) -> np.ndarray:
        return (made.donor.map(own[column]) - made.recipient.map(own[column])).to_numpy(dtype=float)

    table = pd.DataFrame(
        {
            "pair": made.pair.to_numpy(),
            "recipient": made.recipient.to_numpy(),
            "swap": made.swap.to_numpy(),
            "change": made[outcome].to_numpy(dtype=float) - made.recipient.map(own[outcome]).to_numpy(dtype=float),
            "gap": donors_less_own(outcome),
            "deeper": donors_less_own(STARTING_DEPTH),
            "donors": made.donor.map(own[outcome]).to_numpy(dtype=float),
            "donors_depth": made.donor.map(own[STARTING_DEPTH]).to_numpy(dtype=float),
        }
    )
    return table.dropna().reset_index(drop=True)


def shares(change: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """The share of each gap (swap, gap) that the recipients' changes account for, fitted together."""
    return np.linalg.lstsq(gaps, change, rcond=None)[0]


def share(change: np.ndarray, gap: np.ndarray) -> float:
    """How far the recipients went toward their donors: 1 all the way, 0 not at all."""
    return float(shares(change, gap[:, None])[0])


def share_ranges(swapped: pd.DataFrame, gaps: tuple[str, ...], draws: int = DRAWS, seed: int = 0) -> np.ndarray:
    """The middle 95% of each gap's share when the pairs are drawn again with replacement: (gap, 2)."""
    pairs = [each for _, each in swapped.groupby("pair")]
    squared = np.stack([each[list(gaps)].to_numpy().T @ each[list(gaps)].to_numpy() for each in pairs])
    across = np.stack([each[list(gaps)].to_numpy().T @ each.change.to_numpy() for each in pairs])
    drawn = np.random.default_rng(seed).integers(0, len(pairs), size=(draws, len(pairs)))
    fitted = np.linalg.solve(squared[drawn].sum(axis=1), across[drawn].sum(axis=1)[..., None])[..., 0]
    return np.percentile(fitted, [2.5, 97.5], axis=0).T


def share_range(swapped: pd.DataFrame, draws: int = DRAWS, seed: int = 0) -> tuple[float, float]:
    low, high = share_ranges(swapped, ("gap",), draws, seed)[0]
    return float(low), float(high)


def _from_the_others(values: pd.Series) -> pd.Series:
    return values - values.mean()


def _beyond(swapped: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    same_recipients = swapped.merge(control[["pair", "recipient", "change"]], on=["pair", "recipient"], suffixes=("", "_anyway"))
    return same_recipients.assign(
        change=same_recipients.change - same_recipients.change_anyway,
        gap=_from_the_others(same_recipients.donors),
        deeper=_from_the_others(same_recipients.donors_depth),
    ).drop(columns="change_anyway")


def beyond_controls(table: pd.DataFrame, controls: Mapping[str, str] = CONTROLS) -> pd.DataFrame:
    """What each swap did that additions from away from the donor's storm did not, set against what set the donor apart.

    The recipient's own storm drops out: it lost the same additions of its own in both swaps.
    """
    made = set(table.swap)
    beyond = [
        _beyond(table[table.swap == label], table[table.swap == control])
        for label, control in controls.items()
        if {label, control} <= made
    ]
    return pd.concat(beyond, ignore_index=True) if beyond else table.iloc[:0]


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt((values**2).mean()))


def gaps_for(outcome: str) -> dict[str, str]:
    """What a recipient's change is set against, with a heading for each."""
    if outcome == DEEPENING:
        return {"gap": "of the donor's deepening", "deeper": "of the donor's extra depth"}
    return {"gap": "share"}


def _room_for_labels(table: pd.DataFrame) -> int:
    return max([LABEL_ROOM, *map(len, pd.unique(table.swap))])


def share_lines(table: pd.DataFrame, gaps: dict[str, str], room: int) -> list[str]:
    lines = []
    for label in pd.unique(table.swap):
        swapped = table[table.swap == label]
        if len(swapped) < FEWEST_SWAPS:
            lines.append(f"  {label:{room}s} too few swaps to say ({len(swapped)})")
            continue
        found = shares(swapped.change.to_numpy(), swapped[list(gaps)].to_numpy())
        ranges = share_ranges(swapped, tuple(gaps))
        shown = "".join(f"{one:>+26.2f}  {low:+.2f} to {high:+.2f}" for one, (low, high) in zip(found, ranges))
        lines.append(f"  {label:{room}s}{shown} {_rms(swapped.change.to_numpy()):14.2f}   {len(swapped):5d}")
    return lines


def _lines_beyond_controls(table: pd.DataFrame, gaps: dict[str, str], room: int) -> list[str]:
    beyond = beyond_controls(table)
    if beyond.empty:
        return []
    return [
        "  of what set the donor's storm apart from the others, taken on only with the additions from the donor's storm:",
        *share_lines(beyond, gaps, room),
    ]


def lines_for(rows: pd.DataFrame, outcome: str) -> list[str]:
    table, gaps = followed(rows, outcome), gaps_for(outcome)
    heads = "".join(f"{head:>26s}  95% range     " for head in gaps.values())
    typical = ", ".join(f"{_rms(table[gap].to_numpy()):.2f} ({head})" for gap, head in gaps.items())
    room = _room_for_labels(table)
    return [
        MODELS_OWN[outcome],
        f"  {'':{room}s}{heads} typical change   swaps",
        *share_lines(table, gaps, room),
        *_lines_beyond_controls(table, gaps, room),
        f"  typical distance between recipient and donor: {typical}",
        "",
    ]


def report_lines(rows: pd.DataFrame) -> list[str]:
    pairs, lost = rows.pair.nunique(), int(rows[list(MODELS_OWN)].isna().any(axis=1).sum())
    head = [f"{pairs} pairs of storms, each swapped both ways; the storm was lost in {lost} of {len(rows)} steps.", ""]
    return head + [line for outcome in MODELS_OWN for line in lines_for(rows, outcome)]


def steps_in(results: Sequence[Path]) -> pd.DataFrame:
    """Every step in the results, once: a storm's own step is in each set of swaps made between its pair."""
    steps = pd.concat([pd.DataFrame(json.loads(each.read_text())) for each in results], ignore_index=True)
    return steps.drop_duplicates(["pair", "recipient", "swap"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score how far storms follow the storms their blocks' additions came from")
    parser.add_argument("swaps", type=Path, nargs="+")
    args = parser.parse_args()
    print("\n".join(report_lines(steps_in(args.swaps))))


if __name__ == "__main__":
    main()
