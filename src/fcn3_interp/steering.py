"""Estimates of the wind that carries a storm along, each worked out from the starting weather round it.

Swapping the starting weather between storms said the model moves a storm
partly by the weather at the storm and partly by the weather round it, and
most by the winds at middle heights. Here the real weather is split the same
way: the wind at each distance from a storm, in each layer, as numbers a
storm's motion can be read from, beside the estimate forecasters already use.

Every estimate is the wind's eastward and northward parts in m/s, averaged
over a ring round the storm and over some heights.
"""

import numpy as np

from fcn3_interp.predictors import AROUND, STEERING_LEVELS, mean_over
from fcn3_interp.regions import RINGS_KM
from fcn3_interp.weather_swaps import WINDS_HIGH, WINDS_LOW, WINDS_MIDDLE, kind_of

# Winds above 200 hPa are in or near the stratosphere and are not taken to steer a storm.
_LEVELS_HPA = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200)
LAYERS = {
    layer: tuple(level for level in _LEVELS_HPA if kind_of(f"u{level}") == layer)
    for layer in (WINDS_LOW, WINDS_MIDDLE, WINDS_HIGH)
}
_FARTHEST_RING = 2


def _called(inner: float, outer: float) -> str:
    return f"within {outer:,.0f} km" if inner == 0 else f"{inner:,.0f} to {outer:,.0f} km out"


DISTANCES = {_called(*RINGS_KM[ring]): ring for ring in range(_FARTHEST_RING + 1)}

USUAL = (
    f"the usual estimate: winds from {max(STEERING_LEVELS)} to {min(STEERING_LEVELS)} hPa, "
    f"{RINGS_KM[min(AROUND)][0]:,.0f} to {RINGS_KM[max(AROUND)][1]:,.0f} km out"
)
EVERY_WIND = "every layer at every distance, together"


def wind(inputs: np.ndarray, variables: np.ndarray, levels, rings) -> np.ndarray:
    """Each state's mean wind over some heights in some rings: (state, eastward and northward)."""
    return np.column_stack(
        [mean_over(inputs, variables, [f"{part}{level}" for level in levels], rings) for part in "uv"]
    )


def wind_estimates(inputs: np.ndarray, variables) -> dict[str, np.ndarray]:
    """Each estimate of the steering wind, from the starting weather's averages (state, variable, region)."""
    variables = np.asarray(variables).astype(str)
    usual = wind(inputs, variables, STEERING_LEVELS, AROUND)
    by_distance = {
        f"the same winds {distance}": wind(inputs, variables, STEERING_LEVELS, (ring,))
        for distance, ring in DISTANCES.items()
    }
    by_layer = {
        f"{layer} {distance}": wind(inputs, variables, levels, (ring,))
        for distance, ring in DISTANCES.items()
        for layer, levels in LAYERS.items()
    }
    return {USUAL: usual, **by_distance, **by_layer, EVERY_WIND: np.hstack(list(by_layer.values()))}
