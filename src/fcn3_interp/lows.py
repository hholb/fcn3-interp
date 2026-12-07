"""Find winter storms in sea level pressure and draw the ones that deepen explosively."""

import numpy as np
import pandas as pd

from fcn3_interp.cases import Case, cases_from, day_windows, gathered, matched, strongest_per_storm
from fcn3_interp.storms import km_between, lowest_nearby

# A low must be the lowest point within this many grid points each way.
REACH = 3
CEILING_HPA = 1010.0
# The farthest a low is taken to travel between 6-hourly fields.
FARTHEST_KM = 700.0

# Sanders and Gyakum (1980): 24 hPa in 24 hours at 60 degrees, scaled by latitude.
EXPLOSIVE_RATE = 1.0
STEADY_RATE = 0.4
LATITUDES = (30.0, 65.0)

_SIN_60 = np.sin(np.radians(60.0))


def pressure_minima(pressure: np.ndarray, sea: np.ndarray) -> np.ndarray:
    """Where a field over all longitudes has a low over sea: a boolean (lat, lon) array."""
    return lowest_nearby(pressure, REACH, wraps_east_west=True) & (pressure < CEILING_HPA) & sea


def _continued(ends: dict, lats: np.ndarray, lons: np.ndarray) -> dict:
    """Which of this time's lows continue which open tracks: nearest pairs first."""
    if not ends or lats.size == 0:
        return {}
    names = list(ends)
    km = km_between(
        np.array([ends[name][0] for name in names])[:, None],
        np.array([ends[name][1] for name in names])[:, None],
        lats[None, :],
        lons[None, :],
    )
    taken, continued = set(), {}
    for flat in np.argsort(km, axis=None):
        track, low = np.unravel_index(flat, km.shape)
        if km[track, low] > FARTHEST_KM:
            break
        if names[track] in continued.values() or low in taken:
            continue
        taken.add(low)
        continued[int(low)] = names[track]
    return continued


def lows_followed(pressure: np.ndarray, times: np.ndarray, lat: np.ndarray, lon: np.ndarray, sea: np.ndarray) -> pd.DataFrame:
    """Every low in a run of 6-hourly fields, followed from field to field.

    ``pressure`` is (time, lat, lon) in hPa over all longitudes. Returns one
    row per low per time: ``storm``, ``time``, ``lat``, ``lon``, ``pressure``.
    """
    rows, ends, born = [], {}, 0
    for time, field in zip(pd.to_datetime(times), pressure):
        found = np.argwhere(pressure_minima(field, sea))
        lats, lons = lat[found[:, 0]], lon[found[:, 1]]
        continued = _continued(ends, lats, lons)
        ends = {}
        for low, (row, column) in enumerate(found):
            if low not in continued:
                born += 1
                continued[low] = f"low-{born:04d}"
            ends[continued[low]] = (lats[low], lons[low])
            rows.append((continued[low], time, lats[low], lons[low], field[row, column]))
    return pd.DataFrame(rows, columns=["storm", "time", "lat", "lon", "pressure"])


def ocean(lon: float) -> str | None:
    lon = lon % 360.0
    if lon >= 280.0 or lon < 10.0:
        return "atlantic"
    if 120.0 <= lon <= 240.0:
        return "pacific"
    return None


def _windows_of(storm: str, fixes: pd.DataFrame) -> pd.DataFrame:
    windows = day_windows(fixes.set_index("time").sort_index(), "pressure")
    hpa_per_hour = -windows.change.astype(float) / 24.0
    rate = hpa_per_hour * _SIN_60 / np.sin(np.radians(windows.lat.astype(float)))
    return windows.assign(storm=storm, change=rate, region=[ocean(lon) for lon in windows.lon])


def winter_windows(tracks: pd.DataFrame) -> pd.DataFrame:
    """Every 24-hour window of every low over the northern oceans, with its deepening rate.

    The rate is in units of the explosive threshold, so 1 or more is explosive.
    """
    windows = gathered([_windows_of(storm, fixes) for storm, fixes in tracks.groupby("storm")])
    return windows[windows.region.notna() & windows.lat.between(*LATITUDES)]


def winter_track(tracks: pd.DataFrame) -> pd.DataFrame:
    """Followed lows as a track of central pressures, marking the states over the northern oceans."""
    over_ocean = np.array([ocean(lon) is not None for lon in tracks.lon], dtype=bool)
    return tracks.assign(strength=tracks.pressure, usable=over_ocean & tracks.lat.between(*LATITUDES).to_numpy())


def explosive_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Each low's fastest-deepening window, where that is explosive."""
    return strongest_per_storm(windows[windows.change >= EXPLOSIVE_RATE])


def steady_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """The fastest-deepening window of each low that never came near explosive."""
    fastest = strongest_per_storm(windows)
    return fastest[fastest.change < STEADY_RATE]


def winter_cases(tracks: pd.DataFrame, count: int) -> list[Case]:
    """The ``count`` most explosive lows and a steady low matched to each."""
    windows = winter_windows(tracks)
    explosive = explosive_windows(windows).head(count)
    steady = matched(explosive, steady_windows(windows), strength_scale=10.0)
    return [
        *cases_from(explosive, tracks, "winter", deepens=True),
        *cases_from(steady, tracks, "winter", deepens=False),
    ]
