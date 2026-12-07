"""The storms a check is run on: 24-hour windows of deepening, each with a steady storm like it."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from fcn3_interp.storms import DAY, Box, box_around

POPULATIONS = ("tropical", "winter")

_DAY = pd.Timedelta(hours=24)
_WINDOW_COLUMNS = ("opens", "strength", "change", "lat", "lon", "start_lat", "start_lon")
# Large enough that a steady storm from the same region is always preferred.
_OTHER_REGION = 1000.0


@dataclass(frozen=True)
class Case:
    """One storm and the 24 hours we ask about; the forecast starts 24 hours before."""

    name: str
    population: str
    deepens: bool
    window_opens: np.datetime64
    lat: float
    lon: float
    """Where the storm is when the forecast starts."""
    box: Box
    """The region to keep fields for, holding the storm's path over the forecast."""
    strength: float
    change: float
    """The reference record's strength when the window opens and its change over the window:
    wind in kt for tropical storms; pressure in hPa and deepening rate for winter storms."""

    @property
    def start(self) -> np.datetime64:
        return self.window_opens - DAY

    @property
    def window_closes(self) -> np.datetime64:
        return self.window_opens + DAY


def record_of(case: Case) -> dict:
    return {**asdict(case), "window_opens": str(case.window_opens)}


def case_from(record: dict) -> Case:
    """Parse a stored case, refusing anything incomplete."""
    try:
        population = record["population"]
        if population not in POPULATIONS:
            raise ValueError(f"Unknown population {population!r}; choose from {POPULATIONS}")
        return Case(
            name=str(record["name"]),
            population=population,
            deepens=bool(record["deepens"]),
            window_opens=np.datetime64(record["window_opens"], "h"),
            lat=float(record["lat"]),
            lon=float(record["lon"]),
            box=Box(**{key: float(value) for key, value in record["box"].items()}),
            strength=float(record["strength"]),
            change=float(record["change"]),
        )
    except KeyError as missing:
        raise ValueError(f"Case record lacks {missing}: {record}") from None


def save_cases(cases: list[Case], path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([record_of(case) for case in cases], indent=2) + "\n")


def load_cases(path: Path | str) -> list[Case]:
    if not Path(path).exists():
        raise FileNotFoundError(f"No cases at {path}; draw them first")
    return [case_from(record) for record in json.loads(Path(path).read_text())]


def first_of_each_kind(cases: list[Case], count: int) -> list[Case]:
    """The first deepening and the first steady cases, for runs on part of the set."""
    return [case for deepens in (True, False) for case in [c for c in cases if c.deepens == deepens][:count]]


def day_windows(fixes: pd.DataFrame, value: str) -> pd.DataFrame:
    """Every 24-hour window of one storm that it already exists 24 hours before.

    ``fixes`` is indexed by time and has ``lat``, ``lon`` and the ``value``
    column. ``change`` is the value when the window closes minus when it opens.
    """
    opens = [time for time in fixes.index if time - _DAY in fixes.index and time + _DAY in fixes.index]
    if not opens:
        return pd.DataFrame(columns=list(_WINDOW_COLUMNS))
    at_open = fixes.loc[opens]
    at_close = fixes.loc[[time + _DAY for time in opens]]
    at_start = fixes.loc[[time - _DAY for time in opens]]
    return pd.DataFrame(
        {
            "opens": opens,
            "strength": at_open[value].to_numpy(),
            "change": at_close[value].to_numpy() - at_open[value].to_numpy(),
            "lat": at_open.lat.to_numpy(),
            "lon": at_open.lon.to_numpy(),
            "start_lat": at_start.lat.to_numpy(),
            "start_lon": at_start.lon.to_numpy(),
        }
    )


def gathered(windows_by_storm: list[pd.DataFrame]) -> pd.DataFrame:
    """Every storm's windows in one table."""
    with_windows = [windows for windows in windows_by_storm if not windows.empty]
    if not with_windows:
        raise ValueError("No storm lasts long enough for a 24-hour window with a forecast started 24 hours before")
    return pd.concat(with_windows, ignore_index=True)


def strongest_per_storm(windows: pd.DataFrame) -> pd.DataFrame:
    """Each storm's window with the largest change, largest first."""
    return windows.sort_values("change", ascending=False).drop_duplicates("storm")


def matched(deepening: pd.DataFrame, steady: pd.DataFrame, strength_scale: float, latitude_scale: float = 5.0) -> pd.DataFrame:
    """For each deepening window, the steady window most like it, from a storm not yet used.

    Likeness is the same region first, then latitude and starting strength,
    each measured in units of its scale.
    """
    chosen, used = [], set()
    for window in deepening.itertuples():
        pool = steady[~steady.storm.isin(used)]
        if pool.empty:
            break
        mismatch = (
            (pool.region != window.region) * _OTHER_REGION
            + (pool.lat - window.lat).abs() / latitude_scale
            + (pool.strength - window.strength).abs() / strength_scale
        )
        pick = pool.loc[mismatch.idxmin()]
        used.add(pick.storm)
        chosen.append(pick)
    return pd.DataFrame(chosen, columns=steady.columns)


def _file_safe(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def cases_from(
    windows: pd.DataFrame,
    tracks: pd.DataFrame,
    population: str,
    deepens: bool,
    forecast_hours: int = 72,
    margin: float = 10.0,
) -> list[Case]:
    """Turn chosen windows into cases, each with a box around the storm's path over the forecast.

    ``tracks`` holds every storm's positions: ``storm``, ``time``, ``lat``, ``lon``.
    """

    def one(window) -> Case:
        start = window.opens - _DAY
        on_path = (tracks.storm == window.storm) & tracks.time.between(
            start, start + pd.Timedelta(hours=forecast_hours)
        )
        path = tracks[on_path]
        return Case(
            name=_file_safe(f"{window.storm}-{window.opens:%Y%m%d%H}"),
            population=population,
            deepens=deepens,
            window_opens=window.opens.to_datetime64().astype("datetime64[h]"),
            lat=float(window.start_lat),
            lon=float(window.start_lon % 360.0),
            box=box_around(path.lat, path.lon, margin),
            strength=float(window.strength),
            change=float(window.change),
        )

    return [one(window) for window in windows.itertuples()]
