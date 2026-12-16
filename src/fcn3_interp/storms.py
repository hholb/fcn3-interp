"""Follow a storm through sea level pressure and measure how much it deepens."""

from dataclasses import dataclass

import numpy as np
import xarray as xr

EARTH_RADIUS_KM = 6371.0
PA_PER_HPA = 100.0
DAY = np.timedelta64(24, "h")
# A storm's centre is the lowest pressure within this many degrees each way.
CORE_DEGREES = 1.0
# A storm's surroundings are the ring this far from its centre.
SURROUNDINGS_KM = (500.0, 1000.0)


def km_between(lat, lon, other_lat, other_lon) -> np.ndarray:
    """Great-circle distance between points given in degrees; the arguments broadcast."""
    lat, lon, other_lat, other_lon = (
        np.radians(np.asarray(value, dtype=float)) for value in (lat, lon, other_lat, other_lon)
    )
    chord = (
        np.sin((other_lat - lat) / 2) ** 2
        + np.cos(lat) * np.cos(other_lat) * np.sin((other_lon - lon) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(chord, 0.0, 1.0)))


def degrees_east_of(lon, reference: float) -> np.ndarray:
    """Longitude relative to a reference, from -180 to 180, so a region may span 0 degrees."""
    return (np.asarray(lon, dtype=float) - reference + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Box:
    """A latitude and longitude region, given by its centre longitude so it may span 0 degrees."""

    south: float
    north: float
    lon_centre: float
    lon_half_width: float


def box_around(lats, lons, margin: float) -> Box:
    """The smallest box holding a storm's path, widened by a margin in degrees."""
    lats, lons = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
    if lats.size == 0:
        raise ValueError("A box needs at least one position")
    east = degrees_east_of(lons, lons[0])
    return Box(
        south=max(float(lats.min()) - margin, -90.0),
        north=min(float(lats.max()) + margin, 90.0),
        lon_centre=float((lons[0] + (east.min() + east.max()) / 2) % 360.0),
        lon_half_width=float((east.max() - east.min()) / 2 + margin),
    )


def grid_inside(box: Box, lat: np.ndarray, lon: np.ndarray) -> tuple[slice, np.ndarray]:
    """The rows and the columns of a grid that fall in a box, columns ordered west to east."""
    rows = np.flatnonzero((lat >= box.south) & (lat <= box.north))
    east = degrees_east_of(lon, box.lon_centre)
    columns = np.flatnonzero(np.abs(east) <= box.lon_half_width)
    if rows.size == 0 or columns.size == 0:
        raise ValueError(f"No grid points fall inside {box}")
    return slice(int(rows[0]), int(rows[-1]) + 1), columns[np.argsort(east[columns])]


@dataclass(frozen=True)
class Fix:
    lat: float
    lon: float
    pressure: float
    """Central pressure in hPa."""
    centred: bool = True
    """Whether this is a storm's centre: a low in the pressure field. False when the storm
    has slipped out of reach, or is not there, and only a slope was found."""


@dataclass(frozen=True)
class Track:
    """Where a storm's centre is and how deep it is, at successive times."""

    times: np.ndarray
    fixes: tuple[Fix, ...]


def lowest_nearby(pressure: np.ndarray, reach: int, wraps_east_west: bool = False) -> np.ndarray:
    """Where a field has a low: its lowest value within ``reach`` grid points each way.

    A flat patch has no low. Beyond the edges there is nothing to compare
    with, unless the field goes all the way round the globe.
    """
    sides = (0, 0) if wraps_east_west else (reach, reach)
    lowest = np.full(pressure.shape, np.inf)
    highest = np.full(pressure.shape, -np.inf)
    rows, columns = pressure.shape
    for edge, into, pick in ((np.inf, lowest, np.minimum), (-np.inf, highest, np.maximum)):
        edged = np.pad(pressure, ((reach, reach), sides), constant_values=edge)
        for north in range(2 * reach + 1):
            band = edged[north : north + rows]
            for east in range(-reach, reach + 1):
                beside = np.roll(band, east, axis=1) if wraps_east_west else band[:, reach + east : reach + east + columns]
                pick(into, beside, out=into)
    return (pressure <= lowest) & (pressure < highest)


def _away_from_edges(shape: tuple[int, int], reach: int) -> np.ndarray:
    """Grid points with a full neighbourhood: a slope cut off by the edge of a box is not a low."""
    inside = np.zeros(shape, dtype=bool)
    inside[reach:-reach, reach:-reach] = True
    return inside


def deepest_near(pressure: np.ndarray, lats: np.ndarray, lons: np.ndarray, near: Fix, within_km: float) -> Fix:
    """The lowest pressure within reach of where the storm was last seen: a place to look from, not a centre."""
    km = km_between(near.lat, near.lon, lats[:, None], lons[None, :])
    reachable = np.where(km <= within_km, pressure, np.inf)
    row, column = np.unravel_index(np.argmin(reachable), reachable.shape)
    if not np.isfinite(reachable[row, column]):
        raise ValueError(f"No grid point lies within {within_km} km of {near.lat}, {near.lon}")
    return Fix(float(lats[row]), float(lons[column]), float(reachable[row, column]), centred=False)


def nearest_low(pressure: np.ndarray, lats: np.ndarray, lons: np.ndarray, near: Fix, within_km: float) -> Fix:
    """The low nearest to where the storm was last seen.

    Nearest, not deepest: a young storm often sits on the flank of a deeper
    one, and the deepest pressure in reach is then on the slope toward its
    neighbour. With no low in reach the storm is lost, and the deepest point is
    returned marked as no centre.
    """
    reach = max(1, round(CORE_DEGREES / abs(float(lats[1] - lats[0]))))
    km = km_between(near.lat, near.lon, lats[:, None], lons[None, :])
    lows = lowest_nearby(pressure, reach) & _away_from_edges(pressure.shape, reach) & (km <= within_km)
    if not lows.any():
        return deepest_near(pressure, lats, lons, near, within_km)
    row, column = np.unravel_index(np.argmin(np.where(lows, km, np.inf)), km.shape)
    return Fix(float(lats[row]), float(lons[column]), float(pressure[row, column]))


def _past_the_lowest_point(before: float, lowest: float, after: float) -> float:
    """How far past its lowest grid point, in grid steps, a curve through it and the points either side bottoms out."""
    bend = before - 2.0 * lowest + after
    return float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5)) if bend > 0 else 0.0


def between_grid_points(pressure: np.ndarray, lats: np.ndarray, lons: np.ndarray, centre: Fix) -> tuple[float, float]:
    """A low's centre (lat, lon) placed finer than the grid it was found on.

    The grid point of lowest pressure moves a whole grid step at a time. A
    curve through it and its neighbours bottoms out between them, and follows
    a storm that moves less than that.
    """
    row = int(np.abs(lats - centre.lat).argmin())
    column = int(np.abs(degrees_east_of(lons, centre.lon)).argmin())
    south = _past_the_lowest_point(pressure[row - 1, column], pressure[row, column], pressure[row + 1, column])
    east = _past_the_lowest_point(pressure[row, column - 1], pressure[row, column], pressure[row, column + 1])
    return (
        centre.lat + south * float(lats[row + 1] - lats[row]),
        centre.lon + east * float(degrees_east_of(lons[column + 1], lons[column])),
    )


def follow(sea_level_pressure: xr.DataArray, start: np.datetime64, lat: float, lon: float, within_km: float) -> Track:
    """Follow a storm from where it is at the start.

    ``sea_level_pressure`` is (lead_time, lat, lon) in Pa, with leads counted
    from ``start``. At each lead the centre is the low nearest to the centre
    before it, within ``within_km``, so a deeper storm elsewhere is never
    mistaken for this one.
    """
    lats, lons = sea_level_pressure.lat.values, sea_level_pressure.lon.values
    fields = sea_level_pressure.transpose("lead_time", "lat", "lon").values / PA_PER_HPA
    fixes = []
    last = Fix(lat, lon, np.nan)
    for field in fields:
        last = nearest_low(field, lats, lons, last, within_km)
        fixes.append(last)
    times = np.datetime64(start, "ns") + sea_level_pressure.lead_time.values
    return Track(times, tuple(fixes))


def at(track: Track, time: np.datetime64) -> Fix:
    found = np.flatnonzero(track.times == np.datetime64(time, "ns"))
    if found.size == 0:
        raise ValueError(f"The storm was not followed at {time}")
    return track.fixes[int(found[0])]


def lost(track: Track, until: np.datetime64) -> bool:
    """Whether the storm's centre was missing at any time up to ``until``."""
    until = np.datetime64(until, "ns")
    return any(not fix.centred for time, fix in zip(track.times, track.fixes) if time <= until)


def fall(track: Track, window_opens: np.datetime64) -> float:
    """How far the central pressure falls over the 24 hours of a window, in hPa."""
    return at(track, window_opens).pressure - at(track, window_opens + DAY).pressure


def surroundings(pressure: np.ndarray, lats: np.ndarray, lons: np.ndarray, centre: Fix) -> float:
    """The mean pressure in a ring well outside a storm, in hPa, over as much of the ring as the field holds."""
    km = km_between(centre.lat, centre.lon, lats[:, None], lons[None, :])
    inner, outer = SURROUNDINGS_KM
    weights = np.cos(np.radians(lats))[:, None] * ((km >= inner) & (km < outer))
    if weights.sum() == 0:
        raise ValueError(f"The field holds nothing {inner:.0f} to {outer:.0f} km from {centre.lat}, {centre.lon}")
    return float((pressure * weights).sum() / weights.sum())


def depth(pressure: np.ndarray, lats: np.ndarray, lons: np.ndarray, centre: Fix) -> float:
    """How far a storm's central pressure sits below its surroundings, in hPa.

    Pressure over a whole region rises and falls twice a day with the
    atmosphere's tide, by a hectopascal or two in the tropics: as much as a
    tropical storm deepens in six hours. The depth leaves the tide out.
    """
    return surroundings(pressure, lats, lons, centre) - centre.pressure


def separation(deepening, steady) -> float:
    """The chance that a deepening case shows a larger value than a steady one (AUC)."""
    deepening, steady = np.asarray(deepening, dtype=float), np.asarray(steady, dtype=float)
    if deepening.size == 0 or steady.size == 0:
        return float("nan")
    ahead = deepening[:, None] > steady[None, :]
    level = deepening[:, None] == steady[None, :]
    return float((ahead + 0.5 * level).mean())
