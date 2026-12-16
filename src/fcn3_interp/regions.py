"""Sample a field round a storm: averages over rings and sectors, and a fine grid of points on its core.

The rings reach far enough to hold the weather that steers a storm over a day.
The core points are set where the storm's lowest pressure is, close enough
together to follow the storm's centre on the model's internal grid.
"""

from dataclasses import dataclass

import numpy as np

from fcn3_interp.storms import Box, box_around, grid_inside, km_between

RINGS_KM = ((0.0, 200.0), (200.0, 500.0), (500.0, 1000.0), (1000.0, 1750.0), (1750.0, 2500.0))
# Eight sectors, clockwise from north. Recording eight and not four lets the quarters be
# turned later to face a storm's motion or the wind shear, without recording again.
SECTORS = ("N to NE", "NE to E", "E to SE", "SE to S", "S to SW", "SW to W", "W to NW", "NW to N")
REGION_NAMES = tuple(f"{inner:.0f}-{outer:.0f} km {sector}" for inner, outer in RINGS_KM for sector in SECTORS)
QUARTERS = ("north", "east", "south", "west")
QUARTER_NAMES = tuple(f"{inner:.0f}-{outer:.0f} km {quarter}" for inner, outer in RINGS_KM for quarter in QUARTERS)

# The core is a square of points, this far apart, out to this many steps each way from the centre.
CORE_STEP_KM = 50.0
CORE_STEPS = 3
# Each core point is a mean of the grid weighted by nearness, falling off over this distance.
# It is about half the spacing of the model's internal grid, so a point between two grid
# points takes from both and a point on one takes mostly from it.
CORE_NEARNESS_KM = 30.0
CORE_OFFSETS_KM = tuple(
    (north * CORE_STEP_KM, east * CORE_STEP_KM)
    for north in range(CORE_STEPS, -CORE_STEPS - 1, -1)
    for east in range(-CORE_STEPS, CORE_STEPS + 1)
)
CORE_NAMES = tuple(f"core {north:+.0f} km north {east:+.0f} km east" for north, east in CORE_OFFSETS_KM)
PLACE_NAMES = REGION_NAMES + CORE_NAMES
READ_NAMES = QUARTER_NAMES + CORE_NAMES

_KM_PER_DEGREE = 111.195
_REACH_KM = RINGS_KM[-1][1]


@dataclass(frozen=True)
class Regions:
    """The part of a grid within reach of a storm, and each region's share of every point in it."""

    rows: slice
    columns: np.ndarray
    weights: np.ndarray
    """(place, row, column), in the order of PLACE_NAMES. Each place's weights sum to 1, so applying them takes a weighted mean."""


def box_within(lat: float, lon: float, km: float) -> Box:
    """A box holding every point within a distance of a centre."""
    reach = km / _KM_PER_DEGREE
    widest = max(np.cos(np.radians(min(abs(lat) + reach, 89.0))), 1e-6)
    return Box(max(lat - reach, -90.0), min(lat + reach, 90.0), lon % 360.0, min(reach / widest, 180.0))


def box_holding(lats, lons, km: float) -> Box:
    """A box holding every point within a distance of any of several centres."""
    path = box_around(lats, lons, margin=km / _KM_PER_DEGREE)
    widest = max(np.cos(np.radians(min(max(abs(path.south), abs(path.north)), 89.0))), 1e-6)
    spread = path.lon_half_width - km / _KM_PER_DEGREE
    return Box(path.south, path.north, path.lon_centre, min(spread + km / _KM_PER_DEGREE / widest, 180.0))


def _sector(lats: np.ndarray, lons: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Which sector each point lies in, as an index into SECTORS, by its bearing from the centre."""
    north = lats[:, None] - lat
    east = ((lons[None, :] - lon + 180.0) % 360.0 - 180.0) * np.cos(np.radians(lat))
    bearing = np.degrees(np.arctan2(east, north)) % 360.0
    return (bearing // 45.0).astype(int) % len(SECTORS)


def _ring_weights(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray, area: np.ndarray) -> np.ndarray:
    km = km_between(lat, lon, lats[:, None], lons[None, :])
    sector = _sector(lats, lons, lat, lon)
    return np.stack(
        [
            np.where((km >= inner) & (km < outer) & (sector == index), area, 0.0)
            for inner, outer in RINGS_KM
            for index in range(len(SECTORS))
        ]
    )


def core_points(lat: float, lon: float) -> list[tuple[float, float]]:
    """Where each core point lies, as latitude and longitude, in the order of CORE_NAMES."""
    points = []
    for north, east in CORE_OFFSETS_KM:
        point_lat = lat + north / _KM_PER_DEGREE
        points.append((point_lat, (lon + east / (_KM_PER_DEGREE * np.cos(np.radians(point_lat)))) % 360.0))
    return points


def _core_weights(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray, area: np.ndarray) -> np.ndarray:
    def near(point_lat: float, point_lon: float) -> np.ndarray:
        km = km_between(point_lat, point_lon, lats[:, None], lons[None, :])
        return area * np.exp(-0.5 * (km / CORE_NEARNESS_KM) ** 2)

    return np.stack([near(*point) for point in core_points(lat, lon)])


def regions_round(
    lat: float, lon: float, grid_lat: np.ndarray, grid_lon: np.ndarray, core: tuple[float, float] | None = None
) -> Regions:
    """The rings and sectors round a centre, and the core points, on a grid of latitudes and longitudes.

    The core is set on ``core`` (latitude, longitude) where that is given, and
    on the rings' centre where it is not. Points are weighted by the cosine of
    their latitude, which is their area on a regular grid and close to it on
    the model's internal one.
    """
    rows, columns = grid_inside(box_within(lat, lon, _REACH_KM), grid_lat, grid_lon)
    lats, lons = grid_lat[rows], grid_lon[columns]
    area = np.cos(np.radians(lats))[:, None] * np.ones((len(lats), len(lons)))
    weights = np.concatenate(
        [_ring_weights(lat, lon, lats, lons, area), _core_weights(*(core or (lat, lon)), lats, lons, area)]
    )
    totals = weights.sum(axis=(1, 2))
    if (totals < 1e-6).any():
        empty = [name for name, total in zip(PLACE_NAMES, totals) if total < 1e-6]
        raise ValueError(f"The grid is too coarse round {lat}, {lon}, or the core is out of reach: no points for {empty}")
    return Regions(rows, columns, weights / totals[:, None, None])


def within_reach(field, regions: Regions):
    """The part of a (..., lat, lon) field that the regions cover; works on any array kind."""
    return field[..., regions.rows, :][..., regions.columns]


def region_means(patch: np.ndarray, regions: Regions) -> np.ndarray:
    """The mean in each place of a field already cut to the regions' reach: (..., place)."""
    patch = np.asarray(patch, dtype=float)
    flat = regions.weights.reshape(len(regions.weights), -1)
    return patch.reshape(*patch.shape[:-2], -1) @ flat.T


def averaged(field: np.ndarray, regions: Regions) -> np.ndarray:
    """The mean of a (..., lat, lon) field in each place: (..., place)."""
    return region_means(within_reach(field, regions), regions)


def core_of(means: np.ndarray) -> np.ndarray:
    """The core points of (..., place) means: (..., core point), in the order of CORE_NAMES."""
    return means[..., len(REGION_NAMES) :]


def by_ring_and_sector(means: np.ndarray) -> np.ndarray:
    """The ring averages of (..., place) means, laid out as (..., ring, sector)."""
    rings = means[..., : len(REGION_NAMES)]
    return rings.reshape(*rings.shape[:-1], len(RINGS_KM), len(SECTORS))


def quartered(means: np.ndarray, turned: int = 0) -> np.ndarray:
    """Region means over compass quarters: (..., ring * quarter), in the order of QUARTER_NAMES.

    North is the two sectors either side of north, and so on round. ``turned``
    turns the quarters clockwise by that many sectors.
    """
    sectors = np.roll(by_ring_and_sector(means), 1 - turned, axis=-1)
    pairs = sectors.reshape(*sectors.shape[:-1], len(QUARTERS), 2).mean(axis=-1)
    return pairs.reshape(*pairs.shape[:-2], -1)


def as_read(means: np.ndarray) -> np.ndarray:
    """What a reading is given from (..., place) means: each ring's quarters, then the core points, as READ_NAMES."""
    return np.concatenate([quartered(means), core_of(means)], axis=-1)
