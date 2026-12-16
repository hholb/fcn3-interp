import numpy as np
import pandas as pd
import pytest

from fcn3_interp.inside import gaussian_grid
from fcn3_interp.predictors import MOIST_LEVELS, STEERING_LEVELS, known_measures
from fcn3_interp.readout import CURVED, STRAIGHT, fitted, read, scored, shuffled, skill
from fcn3_interp.recording import Recording, load_recording, lowest_pressure_near, save_recording
from fcn3_interp.regions import (
    CORE_NAMES,
    PLACE_NAMES,
    QUARTER_NAMES,
    READ_NAMES,
    REGION_NAMES,
    RINGS_KM,
    SECTORS,
    as_read,
    averaged,
    core_of,
    quartered,
    regions_round,
)
from fcn3_interp.signal_jobs import era5_deepening, model_storm
from fcn3_interp.signal_report import (
    FORECAST,
    FORECAST_WEATHER,
    KNOWN,
    MODELS_OWN,
    OUTSIDE,
    WEATHER,
    Signals,
    read_from,
    signals_from,
    skills,
)
from fcn3_interp.storm_states import (
    StormState,
    chosen,
    in_the_study,
    part_of,
    records_of,
    state_from,
    storm_states,
    where_later,
)
from fcn3_interp.storms import Fix, between_grid_points, depth, km_between, nearest_low
from toy_storm import _state

KM_PER_DEGREE = 111.195
GRID_LAT = np.arange(60.0, -10.5, -0.5)
GRID_LON = np.arange(0.0, 360.0, 0.5)
VARIABLES = np.array(
    [
        *(f"{letter}{level}" for letter in "uv" for level in sorted({200, 300, *STEERING_LEVELS})),
        *(f"q{level}" for level in sorted({850, *MOIST_LEVELS})),
        "tcwv",
        "t2m",
        "msl",
        "t850",
        "z300",
    ]
)


def _track(storm: str, fixes: int, first: str = "2010-08-01T00", lat: float = 20.0) -> pd.DataFrame:
    step = np.arange(fixes)
    return pd.DataFrame(
        {
            "storm": storm,
            "time": pd.Timestamp(first) + pd.to_timedelta(6 * step, unit="h"),
            "lat": lat,
            "lon": (358.0 + step) % 360.0,
            "strength": 40.0 + 5.0 * step,
        }
    )


def test_a_storm_state_carries_what_the_storm_went_on_to_do():
    states = storm_states(_track("east-2010", 10), "tropical")
    first = states.iloc[0]
    one_degree_east = KM_PER_DEGREE * np.cos(np.radians(20.0))
    assert first.east_km_next_6h == pytest.approx(one_degree_east, rel=1e-3)
    assert first.east_km_next_24h == pytest.approx(4 * one_degree_east, rel=1e-3)
    assert first.north_km_next_24h == pytest.approx(0.0, abs=1e-6)
    assert first.strength_change_next_24h == pytest.approx(20.0)
    assert first.strength_change_past_12h == pytest.approx(10.0)
    assert first.east_km_past_12h == pytest.approx(2 * one_degree_east, rel=1e-3)


def test_only_states_with_a_past_and_a_future_are_kept():
    states = storm_states(_track("east-2010", 10), "tropical")
    assert list(states.time.dt.strftime("%d%H")) == ["0112", "0118", "0200", "0206"]


def test_states_marked_unusable_are_left_out_but_still_give_their_neighbours_a_future():
    track = _track("east-2010", 10).assign(usable=[True] * 3 + [False] * 7)
    assert len(storm_states(track, "tropical")) == 1


def test_storm_states_survive_being_stored_as_records():
    record = records_of(storm_states(_track("east-2010", 10), "tropical"))[0]
    assert state_from(record) == StormState("east-2010-2010080112", "tropical", np.datetime64("2010-08-01T12"), 20.0, 0.0)


def test_an_incomplete_storm_state_is_refused():
    with pytest.raises(ValueError, match="lat"):
        state_from({"name": "x", "population": "tropical", "time": "2010-08-01T12", "lon": 0.0})


def test_a_winter_belongs_to_the_year_it_began_in():
    assert part_of("2016-01-15") == "fit"
    assert part_of("2017-09-01") == "test"
    assert part_of("2023-12-05") == "final"
    assert part_of("2025-07-01") is None


def test_the_year_the_models_accounts_disagree_on_is_left_out():
    assert part_of("2016-09-01") is None


def test_storms_from_a_year_set_aside_are_not_drawn():
    states = pd.concat(
        [storm_states(_track("kept-2010", 10), "tropical"), storm_states(_track("aside-2016", 10, "2016-08-01T00"), "tropical")]
    )
    assert set(in_the_study(states).storm) == {"kept-2010"}


def test_a_storm_state_says_where_its_track_puts_the_storm_later():
    record = records_of(storm_states(_track("east-2010", 10), "tropical"))[0]
    lat, lon = where_later(record, 24)
    assert lat == pytest.approx(20.0)
    assert lon == pytest.approx(4.0, abs=1e-3)


def test_the_same_seed_draws_the_same_states():
    states = pd.concat([storm_states(_track(f"storm-{n}", 12), "tropical") for n in range(5)])
    assert chosen(states, 7, seed=3).name.tolist() == chosen(states, 7, seed=3).name.tolist()
    assert len(chosen(states, 7, seed=3)) == 7


def test_a_flat_field_has_the_same_mean_in_every_region():
    regions = regions_round(20.0, 0.25, GRID_LAT, GRID_LON)
    means = averaged(np.full((3, GRID_LAT.size, GRID_LON.size), 7.0), regions)
    assert means.shape == (3, len(PLACE_NAMES))
    assert means == pytest.approx(7.0)


def test_a_bump_north_of_the_storm_shows_in_the_northern_quarter_only():
    km = km_between(23.0, 0.25, GRID_LAT[:, None], GRID_LON[None, :])
    bump = np.exp(-0.5 * (km / 100.0) ** 2)
    means = dict(zip(QUARTER_NAMES, quartered(averaged(bump, regions_round(20.0, 0.25, GRID_LAT, GRID_LON)))))
    assert means["200-500 km north"] > 10 * means["200-500 km south"]
    assert means["200-500 km north"] > 10 * means["200-500 km east"]
    assert means["200-500 km north"] > 10 * means["500-1000 km north"]


def test_quarters_can_be_turned_to_face_another_way():
    km = km_between(20.0, 4.0, GRID_LAT[:, None], GRID_LON[None, :])
    bump_to_the_east = np.exp(-0.5 * (km / 100.0) ** 2)
    means = averaged(bump_to_the_east, regions_round(20.0, 0.25, GRID_LAT, GRID_LON))
    facing_north = dict(zip(QUARTER_NAMES, quartered(means)))
    a_quarter_turn_on = dict(zip(QUARTER_NAMES, quartered(means, turned=2)))
    assert facing_north["200-500 km east"] > 10 * facing_north["200-500 km north"]
    assert a_quarter_turn_on["200-500 km north"] == pytest.approx(facing_north["200-500 km east"])


def test_regions_follow_distance_not_grid_points_at_high_latitude():
    lats = np.arange(80.0, 39.5, -0.5)
    regions = regions_round(60.0, 180.0, lats, GRID_LON)
    km = km_between(60.0, 180.0, lats[regions.rows][:, None], GRID_LON[regions.columns][None, :])
    outermost = regions.weights[len(REGION_NAMES) - len(SECTORS) : len(REGION_NAMES)].sum(axis=0) > 0
    assert km[outermost].min() >= RINGS_KM[-1][0]
    assert km[outermost].max() < RINGS_KM[-1][1]


@pytest.mark.parametrize("lat", [5.0, 17.3, 31.0, 48.6, 65.0])
def test_every_region_holds_points_on_the_models_internal_grid(lat):
    grid_lat, grid_lon, _ = gaussian_grid(360, 720)
    regions = regions_round(lat, 211.3, grid_lat, grid_lon)
    assert len(regions.weights) == len(PLACE_NAMES)
    assert regions.weights.sum(axis=(1, 2)) == pytest.approx(1.0)


def _bump(lat: float, lon: float, km_wide: float = 60.0) -> np.ndarray:
    return np.exp(-0.5 * (km_between(lat, lon, GRID_LAT[:, None], GRID_LON[None, :]) / km_wide) ** 2)


def test_the_core_points_pick_out_what_the_inner_ring_blurs():
    regions = regions_round(20.0, 0.25, GRID_LAT, GRID_LON)
    core = dict(zip(CORE_NAMES, core_of(averaged(_bump(20.0, 0.25), regions))))
    inner_ring = quartered(averaged(_bump(20.0, 0.25), regions))[: len(QUARTER_NAMES) // len(RINGS_KM)]
    assert core["core +0 km north +0 km east"] > 0.6
    assert core["core +0 km north +0 km east"] > 3 * core["core +0 km north +150 km east"]
    assert core["core +0 km north +0 km east"] > 3 * inner_ring.max()


def test_the_core_can_sit_on_the_storms_own_centre_away_from_the_rings():
    on_the_track = regions_round(20.0, 0.25, GRID_LAT, GRID_LON)
    on_the_storm = regions_round(20.0, 0.25, GRID_LAT, GRID_LON, core=(21.0, 1.25))
    storm = _bump(21.0, 1.25)
    middle = CORE_NAMES.index("core +0 km north +0 km east")
    assert core_of(averaged(storm, on_the_storm))[middle] > 3 * core_of(averaged(storm, on_the_track))[middle]
    assert quartered(averaged(storm, on_the_storm)) == pytest.approx(quartered(averaged(storm, on_the_track)))


def test_a_reading_is_given_each_rings_quarters_and_then_the_core():
    means = averaged(_bump(20.0, 0.25), regions_round(20.0, 0.25, GRID_LAT, GRID_LON))
    assert as_read(means).shape == (len(READ_NAMES),)
    assert as_read(means)[len(QUARTER_NAMES) :] == pytest.approx(core_of(means))


def _states_with_a_signal(states: int, numbers: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    features = rng.standard_normal((states, numbers))
    outcome = 3.0 * features[:, 4] - 2.0 * features[:, 9] + 0.1 * rng.standard_normal(states)
    storms = np.array([f"storm-{n // 6}" for n in range(states)])
    return features, outcome, storms


def test_a_reading_fitted_on_some_storms_holds_on_others():
    features, outcome, storms = _states_with_a_signal(400, 100)
    result = scored(features[:300], outcome[:300], storms[:300], features[300:], outcome[300:])
    assert result.skill > 0.9


def test_a_reading_from_far_more_numbers_than_states_still_finds_part_of_the_signal():
    features, outcome, storms = _states_with_a_signal(300, 600)
    result = scored(features[:200], outcome[:200], storms[:200], features[200:], outcome[200:])
    assert 0.2 < result.skill < 0.6


def test_nothing_is_read_when_the_outcomes_are_shuffled():
    features, outcome, storms = _states_with_a_signal(300, 600)
    dealt = shuffled(outcome[:200], storms[:200], seed=1)
    result = scored(features[:200], dealt, storms[:200], features[200:], outcome[200:])
    assert result.skill < 0.1
    assert sorted(dealt) == sorted(outcome[:200])


def test_a_reading_is_exact_when_there_are_more_states_than_numbers():
    features, outcome, _ = _states_with_a_signal(200, 12)
    reading = fitted(features, outcome, strength=1e-6)
    assert skill(read(reading, features), outcome, reading.level) > 0.99


def test_only_a_reading_that_may_bend_finds_a_winds_strength_from_its_components():
    rng = np.random.default_rng(0)
    wind = rng.standard_normal((400, 2))
    speed = np.hypot(wind[:, 0], wind[:, 1])
    storms = np.array([f"storm-{n // 4}" for n in range(400)])

    def held_out_skill(kind) -> float:
        return scored(wind[:300], speed[:300], storms[:300], wind[300:], speed[300:], kind).skill

    assert held_out_skill(STRAIGHT) < 0.1
    assert held_out_skill(CURVED) > 0.8


def test_a_storms_depth_leaves_out_pressure_that_rises_everywhere():
    lats, lons = np.arange(30.0, -0.5, -0.5), np.arange(0.0, 40.0, 0.5)
    km = km_between(15.0, 20.0, lats[:, None], lons[None, :])
    storm = 1010.0 - 20.0 * np.exp(-0.5 * (km / 150.0) ** 2)
    centre = Fix(15.0, 20.0, float(storm.min()))
    with_the_tide = Fix(15.0, 20.0, centre.pressure + 1.5)
    assert depth(storm + 1.5, lats, lons, with_the_tide) == pytest.approx(depth(storm, lats, lons, centre))
    assert depth(storm, lats, lons, centre) == pytest.approx(20.0, abs=0.5)


def test_era5s_own_storm_is_measured_where_its_track_puts_it_later():
    lats, lons = np.arange(35.0, -0.5, -0.5), np.arange(330.0, 380.0, 0.5) % 360.0

    def storm(lat: float, lon: float, deep: float) -> np.ndarray:
        km = km_between(lat, lon, lats[:, None], lons[None, :])
        return 100.0 * (1010.0 - deep * np.exp(-0.5 * (km / 150.0) ** 2))

    record = records_of(storm_states(_track("east-2010", 10), "tropical"))[0]
    later = [storm(*where_later(record, hours), deep) for hours, deep in ((6, 12.0), (24, 18.0))]
    observed = {
        "pressure": np.stack([storm(record["lat"], record["lon"], 10.0), *later]),
        "hours": np.array([0, 6, 24]),
        "lat": lats,
        "lon": lons,
    }
    found = era5_deepening(observed, record)
    assert found["era5_deepening_next_6h"] == pytest.approx(2.0, abs=0.3)
    assert found["era5_deepening_next_24h"] == pytest.approx(8.0, abs=0.5)
    assert found["era5_surroundings_change_next_24h"] == pytest.approx(0.0, abs=0.5)


def test_era5_deepening_is_missing_where_era5_has_no_storm():
    lats, lons = np.arange(35.0, -0.5, -0.5), np.arange(330.0, 380.0, 0.5) % 360.0
    record = records_of(storm_states(_track("east-2010", 10), "tropical"))[0]
    flat = np.full((3, lats.size, lons.size), 101_000.0)
    found = era5_deepening({"pressure": flat, "hours": np.array([0, 6, 24]), "lat": lats, "lon": lons}, record)
    assert np.isnan(found["era5_deepening_next_6h"])


def _surface(lat: float, lon: float, depth_hpa: float):
    return _state(np.datetime64("2024-09-01T00"), np.timedelta64(0, "h"), lat, lon, depth_hpa, 0.0).isel(
        time=0, lead_time=0, drop=True
    )


def _recording(before, after) -> Recording:
    places = len(PLACE_NAMES)
    return Recording(
        blocks=np.zeros((10, 4, places), np.float32),
        inputs=np.zeros((3, places), np.float32),
        forecast=np.ones((3, places), np.float32),
        input_variables=np.array(["msl", "u10m", "v10m"]),
        core=(15.5, 10.5),
        before=before,
        after=after,
    )


def test_the_models_own_storm_is_followed_through_the_step():
    state = StormState("toy-2024090100", "tropical", np.datetime64("2024-09-01T00"), 15.0, 10.0)
    did = model_storm(_recording(_surface(15.0, 10.0, 10.0), _surface(15.0, 8.0, 13.0)), state)
    assert 0.0 < did["depth_hpa"] < 10.0
    assert did["model_deepening_hpa"] == pytest.approx(0.3 * did["depth_hpa"], rel=0.05)
    assert did["model_east_km"] == pytest.approx(-2.0 * KM_PER_DEGREE * np.cos(np.radians(15.0)), rel=1e-2)
    assert did["model_north_km"] == pytest.approx(0.0, abs=1e-6)
    assert did["centre_from_track_km"] == pytest.approx(0.0, abs=1.0)


def test_pressure_rising_everywhere_shows_as_a_change_round_the_storm_and_not_as_deepening():
    state = StormState("toy-2024090100", "tropical", np.datetime64("2024-09-01T00"), 15.0, 10.0)
    still = model_storm(_recording(_surface(15.0, 10.0, 10.0), _surface(15.0, 10.0, 10.0)), state)
    risen = model_storm(_recording(_surface(15.0, 10.0, 10.0), _surface(15.0, 10.0, 10.0) + 200.0), state)
    assert risen["model_surroundings_change_hpa"] == pytest.approx(2.0, abs=1e-3)
    assert risen["model_deepening_hpa"] == pytest.approx(still["model_deepening_hpa"], abs=1e-3)


def test_the_core_is_set_on_the_lowest_pressure_near_the_tracks_position():
    off_the_track = StormState("toy-2024090100", "tropical", np.datetime64("2024-09-01T00"), 15.0, 11.0)
    lat, lon = lowest_pressure_near(_surface(15.0, 10.0, 10.0), off_the_track)
    assert (lat, lon) == pytest.approx((15.0, 10.0), abs=0.26)


def test_the_core_stays_on_the_track_where_there_is_no_storm_to_find():
    state = StormState("toy-2024090100", "tropical", np.datetime64("2024-09-01T00"), 15.0, 10.0)
    assert lowest_pressure_near(_surface(15.0, 10.0, 0.0), state) == (15.0, 10.0)


def test_a_storm_the_model_loses_has_no_outcome():
    state = StormState("toy-2024090100", "tropical", np.datetime64("2024-09-01T00"), 15.0, 10.0)
    did = model_storm(_recording(_surface(15.0, 10.0, 10.0), _surface(15.0, 8.0, 0.0)), state)
    assert np.isnan(did["model_deepening_hpa"])


def test_a_recording_survives_being_stored(tmp_path):
    recording = _recording(_surface(15.0, 10.0, 10.0), _surface(15.0, 8.0, 13.0))
    path = tmp_path / "storm_signals" / "recordings" / "tropical" / "toy.npz"
    save_recording(recording, path)
    loaded = load_recording(path)
    assert loaded.blocks.shape == recording.blocks.shape
    assert loaded.forecast == pytest.approx(recording.forecast)
    assert loaded.core == recording.core
    assert list(loaded.input_variables) == ["msl", "u10m", "v10m"]
    assert float(loaded.after.sel(variable="msl").min()) == pytest.approx(float(recording.after.sel(variable="msl").min()))
    assert list(tmp_path.rglob("*.npz")) == [path]


def _weather(states: int, rng) -> np.ndarray:
    return rng.standard_normal((states, len(VARIABLES), len(PLACE_NAMES))).astype(np.float32)


def test_known_measures_are_worked_out_from_the_starting_weather():
    weather = np.zeros((2, len(VARIABLES), len(PLACE_NAMES)), np.float32)
    weather[:, VARIABLES == "u200"] = 10.0
    weather[:, VARIABLES == "u850"] = 2.0
    weather[:, VARIABLES == "v200"] = 6.0
    measures = known_measures(weather, VARIABLES)
    assert measures["wind shear, eastward"].tolist() == pytest.approx([8.0, 8.0])
    assert measures["wind shear"].tolist() == pytest.approx([10.0, 10.0])
    assert measures["steering wind, eastward"].tolist() == pytest.approx([2.0 / len(STEERING_LEVELS)] * 2)


def test_known_measures_say_which_variable_the_weather_lacks():
    with pytest.raises(ValueError, match="u850"):
        known_measures(np.zeros((1, 2, len(PLACE_NAMES))), np.array(["msl", "t2m"]))


def _signals(states_each: int = 150, seed: int = 0):
    rng = np.random.default_rng(seed)
    count = 2 * states_each
    blocks = rng.standard_normal((count, 3, 2, len(PLACE_NAMES))).astype(np.float32)
    outcome = 2.0 * quartered(blocks[:, 2])[:, 1, 7] + 0.05 * rng.standard_normal(count)
    years = np.where(np.arange(count) < states_each, 2010, 2019)
    records = [
        {
            "name": f"state-{n}",
            "storm": f"storm-{n // 5}",
            "population": "tropical",
            "time": f"{years[n]}-08-01T00",
            "lat": 15.0 + float(rng.standard_normal()),
            "lon": 300.0,
            "strength": 50.0 + float(rng.standard_normal()),
            "strength_change_past_12h": float(rng.standard_normal()),
            "east_km_past_12h": float(rng.standard_normal()),
            "north_km_past_12h": float(rng.standard_normal()),
            "strength_change_next_6h": float(outcome[n]),
        }
        for n in range(count)
    ]
    gathered = {
        "name": np.array([f"state-{n}" for n in range(count)]),
        "blocks": blocks,
        "inputs": _weather(count, rng),
        "forecast": _weather(count, rng),
        "input_variables": VARIABLES,
        "depth_hpa": rng.standard_normal(count),
        **{column: rng.standard_normal(count) for column in MODELS_OWN},
    }
    return signals_from(gathered, records)


def test_a_signal_in_one_block_is_found_there_and_nowhere_outside_the_model():
    found = skills(_signals(), "strength_change_next_6h")
    assert found.best_block == "block 2"
    assert found.straight["block 2"].skill > 0.8
    assert max(found.straight[label].skill for label in ("block 0", "block 1", *OUTSIDE)) < 0.2
    assert max(found.curved[label].skill for label in OUTSIDE) < 0.2
    assert found.nothing_to_find < 0.2
    assert found.beyond["block 2"] > 0.7
    assert max(found.beyond["block 0"], found.beyond["block 1"]) < 0.2
    assert found.by_latitude == {}


def test_what_really_happened_is_also_read_from_the_models_own_forecast():
    signals = _signals(60)
    assert set(OUTSIDE) <= set(skills(signals, "strength_change_next_6h").straight)
    assert not {FORECAST, FORECAST_WEATHER} & set(skills(signals, "model_east_km").straight)
    assert {KNOWN, WEATHER} <= set(skills(signals, "model_east_km").straight)


def test_a_signal_the_known_measures_already_hold_adds_nothing_beyond_them():
    signals = _signals()
    shear = known_measures(signals.inputs, signals.input_variables)["wind shear"].to_numpy()
    states = signals.states.assign(strength_change_next_6h=3.0 * shear)
    moved = Signals(states, signals.blocks, signals.inputs, signals.forecast, signals.input_variables)
    found = skills(moved, "strength_change_next_6h")
    assert found.best_outside.startswith(KNOWN)
    assert found.straight[KNOWN].skill > 0.8
    assert max(found.beyond.values()) < 0.2


def test_recordings_are_matched_to_their_storm_states_by_name():
    signals = _signals(30)
    assert len(signals.states) == 60
    assert set(signals.states.part) == {"fit", "test"}


def test_every_source_sampled_round_the_storm_is_read_in_the_same_places():
    signals = _signals(30)
    sources = read_from(signals, "strength_change_next_6h")
    extra = {WEATHER: 0, FORECAST_WEATHER: len(MODELS_OWN)}
    per_place = {label: (sources[label].shape[1] - sources[KNOWN].shape[1] + 15 - extra[label]) for label in extra}
    assert per_place[WEATHER] == per_place[FORECAST_WEATHER] == len(VARIABLES) * len(READ_NAMES)


def _low_centred_at(lat: float, lon: float):
    lats, lons = np.arange(30.0, 4.75, -0.25), np.arange(350.0, 375.0, 0.25) % 360.0
    km = km_between(lat, lon, lats[:, None], lons[None, :])
    return 1010.0 - 30.0 * np.exp(-0.5 * (km / 80.0) ** 2), lats, lons


@pytest.mark.parametrize("lat, lon", [(15.0, 2.0), (15.1, 2.0), (15.0, 359.9), (14.93, 0.06), (15.12, 1.88)])
def test_a_lows_centre_is_placed_between_the_grid_points_it_lies_between(lat, lon):
    pressure, lats, lons = _low_centred_at(lat, lon)
    on_the_grid = nearest_low(pressure, lats, lons, Fix(15.0, lon, np.nan), 500.0)

    placed = between_grid_points(pressure, lats, lons, on_the_grid)

    assert float(km_between(lat, lon, *placed)) < 2.0


def test_a_centre_on_flat_pressure_stays_on_its_grid_point():
    lats, lons = np.arange(20.0, 10.0, -0.25), np.arange(0.0, 10.0, 0.25)
    flat = np.full((lats.size, lons.size), 1010.0)

    assert between_grid_points(flat, lats, lons, Fix(15.0, 5.0, 1010.0)) == (15.0, 5.0)


def test_a_storm_that_moves_less_than_a_grid_step_is_still_seen_to_move():
    state = StormState("toy-2024090100", "tropical", np.datetime64("2024-09-01T00"), 15.0, 10.0)

    did = model_storm(_recording(_surface(15.0, 10.0, 10.0), _surface(15.1, 9.9, 10.0)), state)

    assert (did["model_east_km"], did["model_north_km"]) == (0.0, 0.0)
    assert did["model_east_finer_km"] == pytest.approx(-0.1 * KM_PER_DEGREE * np.cos(np.radians(15.0)), abs=2.0)
    assert did["model_north_finer_km"] == pytest.approx(0.1 * KM_PER_DEGREE, abs=2.0)
