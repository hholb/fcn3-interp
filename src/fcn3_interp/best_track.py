"""Draw tropical cases from IBTrACS best track.

    uv run python -m fcn3_interp.best_track ibtracs.since1980.list.v04r01.csv --seasons 2023 2024
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fcn3_interp.cases import Case, cases_from, day_windows, gathered, matched, save_cases, strongest_per_storm

BASINS = ("NA", "EP", "WP")

RAPID_GAIN_KT = 30.0
STEADY_WITHIN_KT = 10.0
STEADY_START_KT = (35.0, 100.0)
OVER_WATER_KM = 100.0
TROPICS_DEGREES = 30.0
NAMED_STORM_KT = 34.0

_COLUMNS = {
    "SID": "sid",
    "SEASON": "season",
    "BASIN": "region",
    "NAME": "name",
    "ISO_TIME": "time",
    "NATURE": "nature",
    "LAT": "lat",
    "LON": "lon",
    "USA_WIND": "wind",
    "USA_PRES": "pressure",
    "DIST2LAND": "km_to_land",
}
_NUMBERS = ("lat", "lon", "wind", "pressure", "km_to_land")
_UNNAMED = ("UNNAMED", "NOT_NAMED", "")
_DAY = pd.Timedelta(hours=24)


def read_best_track(path: Path | str, seasons, basins=BASINS) -> pd.DataFrame:
    """The 6-hourly US-agency fixes of every storm in the chosen seasons and basins.

    Reads an IBTrACS v04r01 "list" CSV, whose second row holds units.
    """
    missing = set(_COLUMNS) - set(pd.read_csv(path, nrows=0).columns)
    if missing:
        raise ValueError(f"{path} is not an IBTrACS list file: it lacks {sorted(missing)}")
    # "NA" is the North Atlantic here, not a missing value.
    table = pd.read_csv(
        path, skiprows=[1], usecols=list(_COLUMNS), low_memory=False, keep_default_na=False
    ).rename(columns=_COLUMNS)
    wanted = table.season.astype(str).isin({str(season) for season in seasons}) & table.region.isin(basins)
    table = table[wanted].copy()
    table["time"] = pd.to_datetime(table.time)
    for column in _NUMBERS:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    six_hourly = (table.time.dt.hour % 6 == 0) & (table.time.dt.minute == 0)
    table = table[six_hourly].dropna(subset=["wind"])
    named = ~table.name.isin(_UNNAMED)
    table["storm"] = (table.name + "-" + table.season.astype(str)).where(named, table.sid)
    table["tropical"] = table.nature == "TS"
    return table[["storm", "region", "time", "lat", "lon", "wind", "pressure", "km_to_land", "tropical"]]


def tropical_track(best_track: pd.DataFrame) -> pd.DataFrame:
    """Best-track fixes as a track of wind strengths, marking the states of a named tropical storm over water."""
    usable = best_track.tropical & (best_track.km_to_land >= OVER_WATER_KM) & (best_track.wind >= NAMED_STORM_KT)
    return best_track.assign(strength=best_track.wind, usable=usable)


def _windows_of(storm: str, fixes: pd.DataFrame) -> pd.DataFrame:
    fixes = fixes.drop_duplicates("time").set_index("time").sort_index()
    windows = day_windows(fixes, "wind")
    during = [fixes.loc[opens : opens + _DAY] for opens in windows.opens]
    over_water = np.array([len(span) == 5 and span.km_to_land.min() >= OVER_WATER_KM for span in during], dtype=bool)
    tropical = np.array([span.tropical.all() for span in during], dtype=bool)
    in_tropics = windows.lat.abs().to_numpy(dtype=float) <= TROPICS_DEGREES
    return windows.assign(storm=storm, region=fixes.region.iloc[0], usable=over_water & tropical & in_tropics)


def tropical_windows(best_track: pd.DataFrame) -> pd.DataFrame:
    """Every 24-hour window of every storm, with its wind gain and whether it can be used.

    A usable window stays tropical, over water and within the tropics.
    """
    return gathered([_windows_of(storm, fixes) for storm, fixes in best_track.groupby("storm")])


def rapid_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Each storm's usable window of largest wind gain, where that gain is rapid intensification."""
    usable = windows[windows.usable]
    return strongest_per_storm(usable[usable.change >= RAPID_GAIN_KT])


def steady_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Usable windows of little change, from storms that never intensified rapidly."""
    intensified = set(windows[windows.change >= RAPID_GAIN_KT].storm)
    usable = windows[windows.usable]
    return usable[
        (usable.change.abs() <= STEADY_WITHIN_KT)
        & usable.strength.between(*STEADY_START_KT)
        & ~usable.storm.isin(intensified)
    ]


def tropical_cases(best_track: pd.DataFrame, count: int) -> list[Case]:
    """The ``count`` largest rapid intensifications and a steady storm matched to each."""
    windows = tropical_windows(best_track)
    rapid = rapid_windows(windows).head(count)
    steady = matched(rapid, steady_windows(windows), strength_scale=10.0)
    return [
        *cases_from(rapid, best_track, "tropical", deepens=True),
        *cases_from(steady, best_track, "tropical", deepens=False),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw tropical cases from an IBTrACS list CSV")
    parser.add_argument("best_track", type=Path)
    parser.add_argument("--seasons", nargs="+", default=["2023", "2024"])
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--out", type=Path, default=Path("cases/tropical.json"))
    args = parser.parse_args()
    cases = tropical_cases(read_best_track(args.best_track, args.seasons), args.count)
    save_cases(cases, args.out)
    for case in cases:
        kind = "deepening" if case.deepens else "steady"
        print(f"{kind:9s} {case.name:28s} {case.strength:5.0f} kt {case.change:+5.0f} kt in 24 h")


if __name__ == "__main__":
    main()
