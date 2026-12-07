"""Storm-states: a storm at one time, with what it went on to do.

A study of what the model carries inside it needs many storms at many times,
each with the outcome a signal would have to foretell. They are drawn from a
track: best-track fixes for tropical storms, followed lows for winter ones.

    uv run python -m fcn3_interp.storm_states ibtracs.since1980.list.v04r01.csv --count 500
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.storms import km_between

POPULATIONS = ("tropical", "winter")

# What a signal is asked to foretell, each over the next 6 and the next 24 hours.
OUTCOME_HOURS = (6, 24)
# How far back a storm's own recent behaviour is taken from, as a predictor to beat.
PAST_HOURS = 12

# The model's paper says it trained on 1980 to 2016, tested on 2017 and was checked on 2018
# to 2021; its model card says 1980 to 2015, 2016 to 2017 and 2018 to 2019. So fitting uses
# years both call training, 2016 is left out, the first test uses years the model was not
# trained on but its makers looked at, and the final test uses years neither account mentions.
FIT_YEARS = (2005, 2015)
TEST_YEARS = (2017, 2021)
FINAL_YEARS = (2022, 2024)

_KM_PER_DEGREE = 111.195
_KEPT = ["storm", "population", "time", "lat", "lon", "strength"]


@dataclass(frozen=True)
class StormState:
    """Where a storm is at one time: what a job needs to record the model there."""

    name: str
    population: str
    time: np.datetime64
    lat: float
    lon: float


def state_from(record: dict) -> StormState:
    """Parse a stored storm-state, refusing anything incomplete."""
    try:
        population = record["population"]
        if population not in POPULATIONS:
            raise ValueError(f"Unknown population {population!r}; choose from {POPULATIONS}")
        return StormState(
            name=str(record["name"]),
            population=population,
            time=np.datetime64(record["time"], "h"),
            lat=float(record["lat"]),
            lon=float(record["lon"]) % 360.0,
        )
    except KeyError as missing:
        raise ValueError(f"A storm-state needs {missing}; got {sorted(record)}") from None


def moved_km(lat, lon, later_lat, later_lon) -> tuple[np.ndarray, np.ndarray]:
    """How far a storm moved east and north between two positions."""
    east = km_between(lat, lon, lat, later_lon) * np.sign((np.asarray(later_lon) - lon + 180.0) % 360.0 - 180.0)
    north = (np.asarray(later_lat, dtype=float) - lat) * _KM_PER_DEGREE
    return east, north


def _at(fixes: pd.DataFrame, hours: int) -> pd.DataFrame:
    """The storm's fixes this many hours on from each of its times; missing where it has none."""
    return fixes.reindex(fixes.index + pd.Timedelta(hours=hours)).set_axis(fixes.index)


def _with_change(states: pd.DataFrame, fixes: pd.DataFrame, hours: int, label: str) -> pd.DataFrame:
    other = _at(fixes, hours)
    sign = 1.0 if hours > 0 else -1.0
    east, north = moved_km(fixes.lat, fixes.lon, other.lat, other.lon)
    return states.assign(
        **{
            f"east_km_{label}": sign * east,
            f"north_km_{label}": sign * north,
            f"strength_change_{label}": sign * (other.strength - fixes.strength),
        }
    )


def _states_of(storm: str, fixes: pd.DataFrame) -> pd.DataFrame:
    fixes = fixes.drop_duplicates("time").set_index("time").sort_index()
    states = fixes.assign(storm=storm)
    for hours in OUTCOME_HOURS:
        states = _with_change(states, fixes, hours, f"next_{hours}h")
    return _with_change(states, fixes, -PAST_HOURS, f"past_{PAST_HOURS}h").reset_index()


def storm_states(track: pd.DataFrame, population: str) -> pd.DataFrame:
    """Every state of every storm that has a past and a future to compare it with.

    ``track`` has one row per storm per 6-hourly time: ``storm``, ``time``,
    ``lat``, ``lon``, ``strength`` and optionally ``usable``. Strength is wind
    in kt for tropical storms and central pressure in hPa for winter ones.
    Each state gains how far the storm moves and how its strength changes over
    the next 6 and 24 hours, and over the 12 hours before.
    """
    states = pd.concat(
        [_states_of(storm, fixes) for storm, fixes in track.groupby("storm")], ignore_index=True
    ).assign(population=population)
    if "usable" in states:
        states = states[states.usable]
    changes = [column for column in states if "_next_" in column or "_past_" in column]
    states = states.dropna(subset=changes)[[*_KEPT, *changes]]
    return states.assign(name=states.storm + "-" + states.time.dt.strftime("%Y%m%d%H")).reset_index(drop=True)


def part_of(time) -> str | None:
    """Which part of the study a storm-state belongs to, by the year its season began in."""
    time = pd.Timestamp(time)
    season = time.year - 1 if time.month <= 3 else time.year
    for part, (first, last) in (("fit", FIT_YEARS), ("test", TEST_YEARS), ("final", FINAL_YEARS)):
        if first <= season <= last:
            return part
    return None


def in_the_study(states: pd.DataFrame) -> pd.DataFrame:
    """The storm-states from years the study uses, leaving out those it has set aside."""
    return states[[part_of(time) is not None for time in states.time]].reset_index(drop=True)


def where_later(record: dict, hours: int) -> tuple[float, float]:
    """The latitude and longitude the reference track puts a storm at, some hours after a storm-state."""
    lat = float(record["lat"]) + float(record[f"north_km_next_{hours}h"]) / _KM_PER_DEGREE
    east = float(record[f"east_km_next_{hours}h"]) / (_KM_PER_DEGREE * np.cos(np.radians(float(record["lat"]))))
    return lat, (float(record["lon"]) + east) % 360.0


def chosen(states: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """A random draw of storm-states, the same for the same seed."""
    if count >= len(states):
        return states
    return states.sample(n=count, random_state=seed).sort_values(["storm", "time"]).reset_index(drop=True)


def records_of(states: pd.DataFrame) -> list[dict]:
    """Storm-states as plain records, with every outcome, for storing or sending to a job."""
    return [
        {**row, "time": pd.Timestamp(row["time"]).strftime("%Y-%m-%dT%H")}
        for row in states.to_dict(orient="records")
    ]


def main() -> None:
    from fcn3_interp.best_track import read_best_track, tropical_track

    parser = argparse.ArgumentParser(description="Draw tropical storm-states from an IBTrACS list CSV")
    parser.add_argument("best_track", type=Path)
    parser.add_argument("--years", nargs=2, type=int, default=[FIT_YEARS[0], TEST_YEARS[1] + 1])
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("cases/tropical-states.json"))
    args = parser.parse_args()
    seasons = range(args.years[0], args.years[1] + 1)
    states = in_the_study(storm_states(tropical_track(read_best_track(args.best_track, seasons)), "tropical"))
    drawn = chosen(states, args.count, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records_of(drawn), indent=1) + "\n")
    parts = pd.Series([part_of(time) for time in drawn.time]).value_counts().to_dict()
    print(f"{len(drawn)} of {len(states)} storm-states from {drawn.storm.nunique()} storms written to {args.out}: {parts}")


if __name__ == "__main__":
    main()
