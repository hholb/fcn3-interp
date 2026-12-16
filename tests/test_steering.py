import numpy as np
import pytest

from fcn3_interp.predictors import STEERING_LEVELS
from fcn3_interp.regions import PLACE_NAMES, REGION_NAMES, SECTORS
from fcn3_interp.signal_report import MODELS_OWN, signals_from
from fcn3_interp.steering import DISTANCES, EVERY_WIND, LAYERS, USUAL, wind, wind_estimates
from fcn3_interp.steering_report import (
    MODELS_STORM,
    PAST_MOTION,
    lines_for,
    motion_told,
    outside_the_model,
    shares_told,
    storms_drawn_again,
    with_range,
)
from fcn3_interp.weather_swaps import WINDS_HIGH, WINDS_LOW, WINDS_MIDDLE, kind_of

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
VARIABLES = np.array(["msl", *(f"{part}{level}" for part in "uv" for level in LEVELS)])
NEAREST, MIDDLE_RING, FARTHEST = "within 200 km", "200 to 500 km out", "500 to 1,000 km out"


def _ring(ring: int) -> slice:
    return slice(ring * len(SECTORS), (ring + 1) * len(SECTORS))


def _calm(states: int) -> np.ndarray:
    return np.zeros((states, len(VARIABLES), len(PLACE_NAMES)), np.float32)


def test_the_distances_are_the_three_rings_nearest_the_storm():
    assert list(DISTANCES) == [NEAREST, MIDDLE_RING, FARTHEST]


def test_each_height_up_to_200_hpa_is_in_one_layer_and_it_is_the_layer_the_swaps_use():
    assert sorted(level for levels in LAYERS.values() for level in levels) == [level for level in LEVELS if level >= 200]
    assert LAYERS[WINDS_LOW] == (1000, 925, 850)
    assert LAYERS[WINDS_MIDDLE] == (700, 600, 500, 400)
    assert LAYERS[WINDS_HIGH] == (300, 250, 200)
    assert all(kind_of(f"v{level}") == layer for layer, levels in LAYERS.items() for level in levels)


def test_a_wind_is_averaged_over_its_own_ring_and_heights_only():
    weather = _calm(2)
    weather[:, VARIABLES == "u500", _ring(1)] = 8.0
    weather[:, VARIABLES == "v500", _ring(1)] = -4.0
    weather[:, VARIABLES == "u500", _ring(2)] = 100.0
    weather[:, VARIABLES == "u200", _ring(1)] = 100.0
    assert wind(weather, VARIABLES, (500, 400), (DISTANCES[MIDDLE_RING],)).tolist() == [[4.0, -2.0]] * 2
    assert wind(weather, VARIABLES, (500,), (DISTANCES[NEAREST],)).tolist() == [[0.0, 0.0]] * 2


def test_the_estimates_are_the_usual_one_then_each_distance_then_each_layer_at_each_distance():
    weather = _calm(1)
    weather[:, VARIABLES == "u500", _ring(0)] = 6.0
    estimates = wind_estimates(weather, VARIABLES)
    assert list(estimates)[0] == USUAL
    assert USUAL == "the usual estimate: winds from 850 to 300 hPa, 200 to 1,000 km out"
    assert estimates[USUAL].tolist() == [[0.0, 0.0]]
    assert estimates[f"the same winds {NEAREST}"][0].tolist() == pytest.approx([6.0 / len(STEERING_LEVELS), 0.0])
    assert estimates[f"{WINDS_MIDDLE} {NEAREST}"].tolist() == [[1.5, 0.0]]
    assert estimates[f"{WINDS_MIDDLE} {FARTHEST}"].tolist() == [[0.0, 0.0]]
    assert estimates[EVERY_WIND].shape == (1, 2 * len(LAYERS) * len(DISTANCES))


def test_a_share_is_one_when_nothing_is_missed_and_none_when_the_average_does_as_well():
    spread = np.array([4.0, 1.0, 5.0])
    drawn = storms_drawn_again(3, draws=50)
    assert drawn[0].tolist() == [0, 1, 2]
    assert shares_told(np.zeros(3), spread, drawn).tolist() == [1.0] * 51
    assert shares_told(spread, spread, drawn).tolist() == [0.0] * 51
    assert shares_told(np.array([2.0, 0.5, 2.5]), spread, drawn) == pytest.approx(0.5)


def test_a_range_is_taken_from_the_draws_and_not_from_the_storms_as_they_are():
    share = with_range(np.array([0.9, *np.linspace(0.0, 1.0, 101)]))
    assert (share.value, share.low, share.high) == pytest.approx((0.9, 0.025, 0.975))


def _signals(moved_by: str, states_each: int = 150, seed: int = 0):
    """Made-up storms carried east by the middle winds in one ring, with past motion that tells a little of it."""
    rng = np.random.default_rng(seed)
    count = 2 * states_each
    weather = rng.standard_normal((count, len(VARIABLES), len(PLACE_NAMES))).astype(np.float32)
    carried = wind(weather, VARIABLES, LAYERS[WINDS_MIDDLE], (DISTANCES[moved_by],))[:, 0]
    east = 100.0 * carried / carried.std() + rng.standard_normal(count)
    records = [
        {
            "name": f"state-{n}",
            "storm": f"storm-{n // 3}",
            "time": f"{2010 if n < states_each else 2018}-08-01T00",
            "east_km_past_12h": float(0.3 * east[n] + 100.0 * rng.standard_normal()),
            "north_km_past_12h": float(rng.standard_normal()),
            "east_km_next_6h": float(east[n]),
        }
        for n in range(count)
    ]
    gathered = {
        "name": np.array([record["name"] for record in records]),
        "blocks": np.zeros((count, 0)),
        "forecast": np.zeros((count, 0)),
        "inputs": weather,
        "input_variables": VARIABLES,
        **{column: rng.standard_normal(count) for column in MODELS_OWN},
    }
    return signals_from(gathered, records)


def test_motion_set_by_the_wind_near_a_storm_is_told_by_it_and_not_by_the_usual_estimate():
    found = motion_told(_signals(moved_by=NEAREST), "east_km_next_6h")
    nearest = found.alone[f"{WINDS_MIDDLE} {NEAREST}"]
    assert nearest.share.value > 0.95
    assert nearest.above_usual.low > 0.8
    assert found.alone[USUAL].share.value < 0.1
    assert found.alone[f"{WINDS_MIDDLE} {FARTHEST}"].share.value < 0.1
    assert found.alone[EVERY_WIND].share.value > 0.9
    assert (found.fitted_on, found.tested_on, found.storms_tested_on) == (150, 150, 50)
    assert found.typical_km == pytest.approx(100.0, rel=0.2)


def test_motion_set_by_the_wind_further_out_is_told_by_the_usual_estimate():
    found = motion_told(_signals(moved_by=FARTHEST), "east_km_next_6h")
    assert found.alone[USUAL].share.value > 0.15
    assert found.alone[f"{WINDS_MIDDLE} {FARTHEST}"].share.value > 0.95
    assert found.alone[f"{WINDS_MIDDLE} {NEAREST}"].share.value < 0.1


def test_the_usual_estimate_stands_nowhere_above_itself():
    usual = motion_told(_signals(moved_by=NEAREST, states_each=60), "east_km_next_6h").alone[USUAL].above_usual
    assert (usual.value, usual.low, usual.high) == (0.0, 0.0, 0.0)


def test_past_motion_is_scored_by_itself_and_added_to_every_estimate():
    found = motion_told(_signals(moved_by=NEAREST), "east_km_next_6h")
    assert 0.02 < found.past_motion.value < 0.3
    assert found.with_past_motion[USUAL].share.value > found.alone[USUAL].share.value
    assert set(found.with_past_motion) == set(found.alone)


def test_the_models_own_storm_is_offered_only_for_what_really_happened():
    signals = _signals(moved_by=NEAREST, states_each=60)
    assert MODELS_STORM in motion_told(signals, "east_km_next_6h").alone
    assert MODELS_STORM not in motion_told(signals, "model_east_km").alone


def test_too_few_storms_to_test_on_are_refused():
    with pytest.raises(ValueError, match="Too few storm-states"):
        motion_told(_signals(moved_by=NEAREST, states_each=60), "east_km_next_6h", tested_on="final")


def test_the_report_names_every_estimate_beside_past_motion():
    found = motion_told(_signals(moved_by=NEAREST, states_each=60), "east_km_next_6h")
    lines = lines_for(found)
    assert lines[0].startswith("eastward motion, next 6 h (fitted on 60 storm-states, tested on 60 from 20 storms")
    assert sum(line.strip().startswith(PAST_MOTION) for line in lines) == 1
    assert all(any(line.strip().startswith(label) for line in lines) for label in found.alone)


def test_what_the_model_made_of_the_weather_is_left_unread():
    stored = {"name": np.array(["a", "b"]), "blocks": np.ones((2, 3, 4, 5)), "forecast": np.ones((2, 4, 5)), "inputs": np.ones((2, 4, 5))}
    kept = outside_the_model(stored)
    assert kept["blocks"].size == 0 and kept["forecast"].size == 0
    assert kept["inputs"].shape == (2, 4, 5)
    assert len(REGION_NAMES) == 5 * len(SECTORS)
