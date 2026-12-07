"""The storm-deepening check, run on toy models whose answer is known in advance."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from toy_storm import FAR_LOW, STEPS, ToyStormModel, initial_state, restarted, toy_case

from fcn3_interp.best_track import read_best_track, tropical_cases
from fcn3_interp.cases import case_from, load_cases, record_of, save_cases
from fcn3_interp.experiment import Run, runs_from
from fcn3_interp.lows import lows_followed, winter_cases
from fcn3_interp.rollout import forecast, in_memory
from fcn3_interp.storage import run_path, save_run
from fcn3_interp.storm_check import (
    SEPARATION_BAR,
    STEP_AGREEMENT_BAR,
    around,
    forecasts_for,
    load_forecasts,
    load_observed,
    observed_path,
    report,
    results_for,
    save_observed,
    single_steps_for,
    step_agreement,
    step_changes,
    storm_forecast,
    verdict,
)
from fcn3_interp.storms import box_around, follow, grid_inside, km_between, separation
from fcn3_interp.sun import TRUE_SUN

MEMBERS = 4
# What the toy world's own storms do in favourable surroundings, hPa per step.
TRUTH = 4.0
CASES = [toy_case(index, deepens) for deepens in (True, False) for index in range(6)]


def _index(case) -> int:
    return int(case.name.rsplit("-", 1)[1])


def _truth_states(case) -> list[xr.DataArray]:
    """The toy world's own storm: the starting state and every state after it."""
    first = initial_state(case, _index(case))
    run = Run(case.start, TRUE_SUN, member=99, steps=STEPS, thinning=1)
    return [first, *forecast(ToyStormModel(TRUTH), first, run)]


def _store_observed(case, states, root) -> None:
    seen = xr.concat([in_memory(around(state, case.box)) for state in states], dim="lead_time")
    save_observed(seen, observed_path(root, case))


def _store_forecasts(model, experiment, starting_states, box, root) -> None:
    for start, state in zip(experiment.starts, starting_states):
        for run in runs_from(experiment, start):
            save_run(storm_forecast(model, state, run, box), run_path(root, experiment.name, run))


def _checked(model, root, single_steps: bool = False):
    """Run the whole check on a toy model: store, load back, and judge."""
    for case in CASES:
        states = _truth_states(case)
        _store_observed(case, states, root)
        _store_forecasts(model, forecasts_for(case, MEMBERS), states[:1], case.box, root)
        if single_steps:
            in_window = [restarted(state) for state in states[4:8]]
            _store_forecasts(model, single_steps_for(case), in_window, case.box, root)
    return verdict("tropical", results_for(CASES, root, MEMBERS, STEPS))


def test_a_storm_is_followed_past_a_deeper_low_elsewhere():
    case = CASES[0]
    states = _truth_states(case)[1:]
    pressure = xr.concat([in_memory(state) for state in states], dim="lead_time").sel(variable="msl")
    track = follow(pressure, case.start, case.lat, case.lon, within_km=300.0)

    deepest_anywhere = pressure.isel(lead_time=0).where(lambda p: p == p.min(), drop=True)
    assert float(deepest_anywhere.lat[0]) == FAR_LOW[0]
    assert track.fixes[-1].lat == case.lat
    assert track.fixes[-1].lon == (case.lon - 2.0 * STEPS) % 360.0
    assert track.fixes[-1].pressure < track.fixes[0].pressure - 30.0


def test_a_young_storm_is_followed_beside_its_deeper_neighbour():
    lat, lon = np.arange(60.0, 19.0, -1.0), np.arange(280.0, 341.0, 1.0)

    def dip(centre_lat, centre_lon, depth_pa, width_km):
        km = km_between(centre_lat, centre_lon, lat[:, None], lon[None, :])
        return depth_pa * np.exp(-0.5 * (km / width_km) ** 2)

    young, neighbour = (40.0, 300.0), (46.0, 308.0)
    field = 101_000.0 - dip(*young, 800.0, 150.0) - dip(*neighbour, 3_000.0, 300.0)
    pressure = xr.DataArray(
        field[None],
        dims=("lead_time", "lat", "lon"),
        coords={"lead_time": [np.timedelta64(6, "h")], "lat": lat, "lon": lon},
    )
    within_reach_of_both = float(km_between(*young, *neighbour)) + 100.0
    track = follow(pressure, np.datetime64("2024-01-10T00"), *young, within_km=within_reach_of_both)

    assert (track.fixes[0].lat, track.fixes[0].lon) == young
    assert track.fixes[0].centred
    assert field.min() < track.fixes[0].pressure * 100.0


def test_a_box_may_span_zero_degrees_east():
    box = box_around([10.0, 12.0], [350.0, 5.0], margin=5.0)
    lat, lon = np.arange(40.0, -1.0, -1.0), np.arange(0.0, 360.0, 1.0)
    rows, columns = grid_inside(box, lat, lon)

    assert (lon[columns][0], lon[columns][-1]) == (345.0, 10.0)
    assert len(columns) == 26
    assert (lat[rows][0], lat[rows][-1]) == (17.0, 5.0)


def test_separation_is_one_when_every_deepening_case_falls_further():
    assert separation([5.0, 6.0], [1.0, 2.0]) == 1.0
    assert separation([1.0, 2.0], [1.0, 2.0]) == 0.5
    assert separation([1.0], [5.0]) == 0.0


def test_distance_along_the_equator():
    assert km_between(0.0, 359.0, 0.0, 1.0) == pytest.approx(222.4, abs=0.5)


def test_cases_survive_being_saved(tmp_path):
    save_cases(CASES, tmp_path / "cases.json")
    assert load_cases(tmp_path / "cases.json") == CASES


def test_an_incomplete_case_is_refused():
    record = record_of(CASES[0])
    del record["box"]
    with pytest.raises(ValueError, match="box"):
        case_from(record)
    with pytest.raises(ValueError, match="population"):
        case_from({**record_of(CASES[0]), "population": "polar"})


def test_a_model_that_deepens_the_right_storms_passes(tmp_path):
    found = _checked(ToyStormModel(hpa_per_step=2.5), tmp_path)

    assert found.era5_separates
    assert found.forecast_cases == len(CASES) and found.set_aside == 0
    assert found.forecast_separation >= SEPARATION_BAR
    assert found.size_share == pytest.approx(2.5 / TRUTH, abs=0.1)
    assert found.model_shows_it


def test_a_model_that_deepens_them_too_little_fails_on_size(tmp_path):
    found = _checked(ToyStormModel(hpa_per_step=1.0), tmp_path)

    assert found.forecast_separation >= SEPARATION_BAR
    assert found.size_share < 0.5
    assert not found.model_shows_it


def test_a_model_blind_to_the_surroundings_fails(tmp_path):
    found = _checked(ToyStormModel(hpa_per_step=0.0), tmp_path)

    assert abs(found.forecast_fall) < 1.0
    assert not found.model_shows_it


def test_storms_the_model_misplaces_are_set_aside(tmp_path):
    found = _checked(ToyStormModel(hpa_per_step=2.5, degrees_west_per_step=5.0), tmp_path)

    assert found.set_aside == found.forecast_cases == len(CASES)
    assert found.forecast_separation is None
    assert not found.model_shows_it


def test_era5_alone_can_be_judged_before_any_forecast(tmp_path):
    for case in CASES:
        _store_observed(case, _truth_states(case), tmp_path)
    found = verdict("tropical", results_for(CASES, tmp_path, MEMBERS, STEPS))

    assert found.era5_separates
    assert found.observed_fall == pytest.approx(4 * TRUTH, abs=1.5)
    assert found.forecast_separation is None
    assert any("no forecasts" in line for line in report(CASES, tmp_path, MEMBERS, STEPS))


def test_a_storm_era5_never_holds_is_left_out(tmp_path):
    missing, *others = CASES
    for case in others:
        _store_observed(case, _truth_states(case), tmp_path)
    no_storm = initial_state(missing, _index(missing), storm_present=False)
    _store_observed(missing, [no_storm.assign_coords(lead_time=[lead]) for lead in np.arange(13) * np.timedelta64(6, "h")], tmp_path)
    found = verdict("tropical", results_for(CASES, tmp_path, MEMBERS, STEPS))

    assert found.absent_from_era5 == 1
    assert found.deepening_cases == 5 and found.steady_cases == 6
    assert found.era5_separates


def test_single_steps_follow_the_observed_change(tmp_path):
    _checked(ToyStormModel(hpa_per_step=2.5), tmp_path, single_steps=True)
    modelled, in_era5 = [], []
    for case in CASES:
        steps = load_forecasts(tmp_path, single_steps_for(case))
        model, era5 = step_changes(case, load_observed(tmp_path, case), steps)
        modelled += model
        in_era5 += era5

    assert len(modelled) == 4 * len(CASES)
    assert step_agreement(modelled, in_era5) >= STEP_AGREEMENT_BAR
    assert any("single steps" in line for line in report(CASES, tmp_path, MEMBERS, STEPS))


_RAPID = [30, 30, 30, 35, 40, 50, 60, 70, 80, 90, 95, 95, 95]
_STEADY = [45] * 13


def _fixes(sid, name, season, basin, lat, winds, km_to_land=500):
    times = pd.date_range(f"{season}-09-01", periods=len(winds), freq="6h")
    return [
        {
            "SID": sid,
            "SEASON": season,
            "BASIN": basin,
            "NAME": name,
            "ISO_TIME": str(time),
            "NATURE": "TS",
            "LAT": lat,
            "LON": -50.0 - 0.5 * step,
            "USA_WIND": wind,
            "USA_PRES": 1010 - wind // 2,
            "DIST2LAND": km_to_land,
        }
        for step, (time, wind) in enumerate(zip(times, winds))
    ]


def _best_track_file(path):
    rows = [
        *_fixes("2024001N15310", "ALPHA", 2024, "NA", 15.0, _RAPID),
        *_fixes("2024002N16310", "BRAVO", 2024, "NA", 16.0, _STEADY),
        *_fixes("2024003N15310", "CHARLIE", 2024, "NA", 15.0, _RAPID, km_to_land=50),
        *_fixes("2024004N34140", "DELTA", 2024, "WP", 34.0, _STEADY),
        *_fixes("2023005N15310", "ECHO", 2023, "NA", 15.0, _RAPID),
    ]
    table = pd.DataFrame(rows)
    units = ",".join(" " for _ in table.columns)
    header, *data = table.to_csv(index=False).splitlines()
    path.write_text("\n".join([header, units, *data]) + "\n")
    return path


def test_tropical_cases_are_drawn_by_the_rule(tmp_path):
    best_track = read_best_track(_best_track_file(tmp_path / "ibtracs.csv"), seasons=[2024])
    rapid, steady = tropical_cases(best_track, count=5)

    assert rapid.deepens and rapid.name.startswith("alpha-2024")
    assert rapid.change >= 30.0
    assert not steady.deepens and steady.name.startswith("bravo-2024")
    assert rapid.start == rapid.window_opens - np.timedelta64(24, "h")
    assert 0.0 <= rapid.lon < 360.0
    assert rapid.box.south <= rapid.lat <= rapid.box.north


def test_a_file_that_is_not_best_track_is_refused(tmp_path):
    (tmp_path / "other.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="IBTrACS"):
        read_best_track(tmp_path / "other.csv", seasons=[2024])


def _winter_fields():
    """An Atlantic low that deepens explosively after a day and a Pacific low that holds steady."""
    lat, lon = np.arange(70.0, 19.0, -1.0), np.arange(0.0, 360.0, 1.0)
    times = np.datetime64("2024-01-10T00") + np.arange(11) * np.timedelta64(6, "h")

    def dip(centre_lat, centre_lon, depth):
        km = km_between(centre_lat, centre_lon, lat[:, None], lon[None, :])
        return depth * np.exp(-0.5 * (km / 500.0) ** 2)

    fields = [
        1015.0 - dip(45.0, 300.0 + 5.0 * step, 15.0 + 6.0 * max(step - 4, 0)) - dip(50.0, 170.0 + 3.0 * step, 25.0)
        for step in range(len(times))
    ]
    return np.stack(fields), times, lat, lon


def test_winter_lows_are_followed_and_drawn_by_the_rule():
    pressure, times, lat, lon = _winter_fields()
    tracks = lows_followed(pressure, times, lat, lon, sea=np.ones(pressure.shape[1:], dtype=bool))

    assert tracks.storm.nunique() == 2
    assert (tracks.groupby("storm").size() == len(times)).all()

    explosive, steady = winter_cases(tracks, count=3)
    assert explosive.deepens and explosive.population == "winter"
    assert explosive.change >= 1.0
    assert explosive.window_opens == np.datetime64("2024-01-11T00")
    assert not steady.deepens and steady.change < 0.4
    assert steady.lat == 50.0
