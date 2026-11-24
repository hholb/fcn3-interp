"""The whole pipeline, run on toy models whose answer is known in advance."""

import numpy as np
import pytest
import xarray as xr
from toy_forecaster import (
    LAND,
    ToyForecaster,
    heated_by_the_sun,
    initial_state,
    keeps_its_own_clock,
    relabelled_by_the_sun,
)

from fcn3_interp.daily_cycle import (
    NO_SPIN_UP,
    CycleComparison,
    PhaseResponse,
    agreement_with_observations,
    circular_mean_hours,
    fit_daily_cycle,
    phase_response,
    phase_slope,
    state_carried_cycle,
    wrap_hours,
)
from fcn3_interp.experiment import (
    Experiment,
    experiment_named,
    experiments_repeating,
    runs_from,
    starts_by_date,
)
from fcn3_interp.headline import comparison_lines
from fcn3_interp.response import step_response
from fcn3_interp.rollout import run_forecast
from fcn3_interp.storage import load_experiment, run_path, save_run
from fcn3_interp.sun import TRUE_SUN, ShiftedSun

_JULY_15 = np.datetime64("2020-07-15T00")

ROLLOUTS = Experiment(
    name="toy_rollouts",
    starts=(_JULY_15, _JULY_15 + np.timedelta64(3, "h")),
    clocks=(TRUE_SUN, *(ShiftedSun(hours=h) for h in (3, 6, 9, 24))),
    members=2,
    steps=20,
    thinning=1,
)

SINGLE_STEPS = Experiment(
    name="toy_single_steps",
    starts=tuple(_JULY_15 + np.timedelta64(h, "h") for h in range(0, 24, 3)),
    clocks=(TRUE_SUN, *(ShiftedSun(hours=h) for h in (-3, 3, 6, 24))),
    members=1,
    steps=1,
    thinning=1,
)


def _run_and_load(physics, experiment, root) -> xr.DataArray:
    model = ToyForecaster(physics)
    for start in experiment.starts:
        for run in runs_from(experiment, start):
            result = run_forecast(model, initial_state(start), run, variables=["t2m"])
            save_run(result, run_path(root, experiment.name, run))
    return load_experiment(root, experiment, ["t2m"])


@pytest.fixture(scope="module")
def forecasts(tmp_path_factory):
    def run(physics, experiment) -> xr.DataArray:
        return _run_and_load(physics, experiment, tmp_path_factory.mktemp(physics.__name__))

    return run


@pytest.fixture(scope="module")
def heated_rollouts(forecasts):
    return forecasts(heated_by_the_sun, ROLLOUTS)


@pytest.fixture(scope="module")
def own_clock_rollouts(forecasts):
    return forecasts(keeps_its_own_clock, ROLLOUTS)


def _advance_by_shift(forecast, **options) -> dict[int, float]:
    responses = phase_response(forecast.sel(variable="t2m"), LAND, **options)
    return {r.applied_hours: r.comparison.phase_advance_hours for r in responses}


def _slope(forecast, **options) -> float:
    return phase_slope(phase_response(forecast.sel(variable="t2m"), LAND, **options))


def test_model_heated_by_the_sun_shifts_its_daily_cycle_with_it(heated_rollouts):
    advance = _advance_by_shift(heated_rollouts)
    assert advance[3] == pytest.approx(3.0, abs=0.2)
    assert advance[6] == pytest.approx(6.0, abs=0.2)
    assert advance[9] == pytest.approx(9.0, abs=0.2)
    assert _slope(heated_rollouts) == pytest.approx(1.0, abs=0.05)


def test_model_with_its_own_clock_keeps_its_daily_cycle(own_clock_rollouts):
    assert _slope(own_clock_rollouts) == pytest.approx(0.0, abs=0.05)


def test_a_whole_day_shift_changes_nothing(heated_rollouts):
    assert _advance_by_shift(heated_rollouts)[24] == pytest.approx(0.0, abs=0.2)


def test_shifted_cycle_keeps_its_amplitude(heated_rollouts):
    responses = phase_response(heated_rollouts.sel(variable="t2m"), LAND)
    assert all(r.comparison.amplitude_ratio == pytest.approx(1.0, abs=0.05) for r in responses)


def test_same_member_sees_the_same_noise_under_every_clock(own_clock_rollouts):
    control = own_clock_rollouts.sel(clock="true")
    shifted = own_clock_rollouts.sel(clock="shift+6h")
    np.testing.assert_array_equal(control.values, shifted.values)


def test_members_differ_from_each_other(heated_rollouts):
    control = heated_rollouts.sel(clock="true")
    assert not np.array_equal(control.sel(member=0).values, control.sel(member=1).values)


def test_control_cycle_agrees_with_matching_observations(heated_rollouts):
    control = heated_rollouts.sel(clock="true", variable="t2m")
    agreement = agreement_with_observations(control, control.sel(member=0), LAND)
    assert agreement.amplitude_ratio == pytest.approx(1.0, abs=0.05)
    assert agreement.phase_advance_hours == pytest.approx(0.0, abs=0.2)


@pytest.mark.parametrize("physics", [heated_by_the_sun, relabelled_by_the_sun])
def test_single_steps_from_many_hours_show_the_cycle_following_the_sun(forecasts, physics):
    advance = _advance_by_shift(forecasts(physics, SINGLE_STEPS), spin_up=NO_SPIN_UP)
    assert advance[3] == pytest.approx(3.0, abs=0.2)
    assert advance[-3] == pytest.approx(-3.0, abs=0.2)
    assert advance[24] == pytest.approx(0.0, abs=0.2)


def test_single_steps_show_a_model_with_its_own_clock_ignoring_the_sun(forecasts):
    single_steps = forecasts(keeps_its_own_clock, SINGLE_STEPS)
    assert _slope(single_steps, spin_up=NO_SPIN_UP) == pytest.approx(0.0, abs=0.05)


def test_heat_source_response_is_on_land_and_tracks_daylight_over_the_step(forecasts):
    response = step_response(forecasts(heated_by_the_sun, SINGLE_STEPS), LAND, "shift+3h")
    assert response.rms_land["t2m"] > 3 * response.rms_ocean["t2m"]
    assert response.sunlight_correlation > 0.95
    assert response.sunlight_correlation > response.instant_correlation


def test_heat_source_does_not_respond_where_both_clocks_keep_it_dark(forecasts):
    response = step_response(forecasts(heated_by_the_sun, SINGLE_STEPS), LAND, "shift+3h")
    assert response.rms_dark_land == pytest.approx(0.0, abs=1e-4)
    assert response.rms_lit_land > 1.0


def test_clock_read_from_the_sun_responds_even_in_the_dark(forecasts):
    response = step_response(forecasts(relabelled_by_the_sun, SINGLE_STEPS), LAND, "shift+3h")
    assert response.rms_dark_land > 1.0


def test_a_cycle_that_moves_rigidly_with_the_sun_leaves_nothing_behind(forecasts):
    single_steps = forecasts(relabelled_by_the_sun, SINGLE_STEPS)
    stays = state_carried_cycle(phase_response(single_steps.sel(variable="t2m"), LAND, NO_SPIN_UP))
    assert stays.share == pytest.approx(0.0, abs=0.05)


def test_a_persisting_state_shows_up_as_the_part_of_the_cycle_that_stays():
    stays_put = 0.4 * np.exp(-1j * 2 * np.pi * 6 / 24)
    shifts = (-6, -3, 3, 6, 12)
    cycles = [stays_put + (1 - stays_put) * np.exp(1j * 2 * np.pi * shift / 24) for shift in shifts]
    responses = [
        PhaseResponse(
            clock=f"shift{shift:+d}h",
            applied_hours=shift,
            comparison=CycleComparison(
                phase_advance_hours=float(np.angle(cycle) * 24 / (2 * np.pi)),
                amplitude_ratio=float(abs(cycle)),
            ),
        )
        for shift, cycle in zip(shifts, cycles)
    ]
    stays = state_carried_cycle(responses)
    assert stays.share == pytest.approx(0.4)
    assert stays.lag_hours == pytest.approx(6.0)
    assert stays.misfit == pytest.approx(0.0, abs=1e-9)
    assert stays.rigid_shift_misfit > 0.3


def test_starts_on_the_same_day_are_grouped_together():
    two_days = Experiment(
        name="two_days",
        starts=(_JULY_15, _JULY_15 + np.timedelta64(3, "h"), _JULY_15 + np.timedelta64(27, "h")),
        clocks=(TRUE_SUN,),
        members=1,
        steps=1,
        thinning=1,
    )
    assert [len(day) for day in starts_by_date(two_days)] == [2, 1]


def test_fit_recovers_a_known_daily_cycle():
    hours = np.arange(0.0, 96.0, 3.0)
    values = 285.0 + 4.0 * np.cos(2 * np.pi * (hours - 15.0) / 24.0)
    cycle = fit_daily_cycle(hours, values[:, None])
    assert cycle.mean[0] == pytest.approx(285.0)
    assert cycle.amplitude[0] == pytest.approx(4.0)
    assert cycle.peak_hour[0] == pytest.approx(15.0)


def test_hour_differences_wrap_around_midnight():
    assert wrap_hours(23.0) == pytest.approx(-1.0)
    assert circular_mean_hours(np.array([23.0, 1.0]), np.ones(2)) == pytest.approx(0.0, abs=1e-9)


def test_a_repeat_with_other_noise_changes_the_seed_and_nothing_else():
    original, repeat = experiment_named("one_step"), experiment_named("one_step_other_noise")
    first, again = runs_from(original, original.starts[0])[0], runs_from(repeat, repeat.starts[0])[0]
    assert again.seed != first.seed
    assert (again.start, again.clock, again.steps) == (first.start, first.clock, first.steps)
    assert repeat.starts == original.starts and repeat.clocks == original.clocks


def test_a_repeat_on_other_days_keeps_the_noise_and_the_sun_clocks():
    original, repeat = experiment_named("one_step"), experiment_named("one_step_other_days")
    assert not set(repeat.starts) & set(original.starts)
    assert len(repeat.starts) == len(original.starts) and repeat.clocks == original.clocks
    assert runs_from(repeat, repeat.starts[0])[0].seed == runs_from(original, original.starts[0])[0].seed


def test_findings_of_several_experiments_line_up_side_by_side():
    lines = comparison_lines({
        "first": {"Slope": 1.05, "Land to ocean": 11.2},
        "second": {"Slope": 1.02, "Land to ocean": 10.8},
    })
    assert "first" in lines[0] and "second" in lines[0]
    assert lines[1].startswith("Slope") and "1.05" in lines[1] and "1.02" in lines[1]
    assert len(lines) == 3


def test_repeats_know_which_experiment_they_repeat():
    assert {e.name for e in experiments_repeating("one_step")} == {"one_step_other_noise", "one_step_other_days"}
