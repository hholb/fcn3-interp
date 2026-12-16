"""The measures forecasters already use to judge a storm's future, worked out from the starting weather.

A signal inside the model is worth something only if it beats these. They are
computed from the same ring-and-sector averages of the starting weather that
the recordings hold, so they need no fields of their own.
"""

import numpy as np
import pandas as pd

from fcn3_interp.regions import SECTORS, by_ring_and_sector

STEERING_LEVELS = (850, 700, 600, 500, 400, 300)
MOIST_LEVELS = (700, 600, 500)
_CORE, _NEAR, _FAR = 0, 1, 2
_AROUND = (_NEAR, _FAR)
# Sectors are clockwise from north, two to a compass quarter.
_NORTH, _EAST, _SOUTH, _WEST = (7, 0), (1, 2), (3, 4), (5, 6)
_WARM_SIDE = (1, 2, 3)
_ALL = tuple(range(len(SECTORS)))


def _mean(inputs: np.ndarray, variables: np.ndarray, names, rings, sectors=_ALL) -> np.ndarray:
    """The mean of some variables over some rings and sectors, for each state."""
    missing = [name for name in names if name not in variables]
    if missing:
        raise ValueError(f"The starting weather has no {missing}; it has {', '.join(sorted(map(str, variables))[:8])}, ...")
    chosen = [int(np.flatnonzero(variables == name)[0]) for name in names]
    laid_out = by_ring_and_sector(inputs[:, chosen])
    return laid_out[:, :, list(rings)][:, :, :, list(sectors)].mean(axis=(1, 2, 3))


def known_measures(inputs: np.ndarray, variables) -> pd.DataFrame:
    """Each state's known measures, from the starting weather's averages (state, variable, region).

    Winds are in m/s, pressure and heights as the model holds them.
    """
    variables = np.asarray(variables).astype(str)

    def mean(names, rings, sectors=_ALL):
        return _mean(inputs, variables, names, rings, sectors)

    def over(letter: str, levels) -> list[str]:
        return [f"{letter}{level}" for level in levels]

    steering_east, steering_north = mean(over("u", STEERING_LEVELS), _AROUND), mean(over("v", STEERING_LEVELS), _AROUND)
    shear_east = mean(["u200"], _AROUND) - mean(["u850"], _AROUND)
    shear_north = mean(["v200"], _AROUND) - mean(["v850"], _AROUND)
    warmer_south = mean(["t850"], (_FAR,), _SOUTH) - mean(["t850"], (_FAR,), _NORTH)
    warmer_east = mean(["t850"], (_FAR,), _EAST) - mean(["t850"], (_FAR,), _WEST)
    return pd.DataFrame(
        {
            "steering wind, eastward": steering_east,
            "steering wind, northward": steering_north,
            "steering wind speed": np.hypot(steering_east, steering_north),
            "wind shear, eastward": shear_east,
            "wind shear, northward": shear_north,
            "wind shear": np.hypot(shear_east, shear_north),
            "mid-level moisture": mean(over("q", MOIST_LEVELS), _AROUND),
            "water vapour near the storm": mean(["tcwv"], (_CORE, _NEAR)),
            "warmth near the surface": mean(["t2m"], (_CORE, _NEAR)),
            "pressure below surroundings": mean(["msl"], (_FAR,)) - mean(["msl"], (_CORE,)),
            "temperature contrast, south minus north": warmer_south,
            "temperature contrast": np.hypot(warmer_south, warmer_east),
            "moist inflow from the south-east": mean(["v850"], _AROUND, _WARM_SIDE) * mean(["q850"], _AROUND, _WARM_SIDE),
            "upper trough to the west": mean(["z300"], (_FAR,), _EAST) - mean(["z300"], (_FAR,), _WEST),
            "upper wind speed": np.hypot(mean(["u300"], (_FAR,)), mean(["v300"], (_FAR,))),
        }
    )
