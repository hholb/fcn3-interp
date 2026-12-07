"""The Sun forecast job, run on a toy model in place of the real one."""

from contextlib import nullcontext
from functools import partial
from itertools import count

import pytest
from toy_forecaster import ToyForecaster, heated_by_the_sun, initial_state

from fcn3_interp import sun_jobs
from fcn3_interp.experiment import SMOKE, runs_from
from fcn3_interp.rollout import run_forecast

SMOKE_RUNS = sum(len(runs_from(SMOKE, start)) for start in SMOKE.starts)


@pytest.fixture
def toy_model(monkeypatch):
    monkeypatch.setattr(sun_jobs, "load_model", lambda: ToyForecaster(heated_by_the_sun))
    monkeypatch.setattr(sun_jobs, "starting_state", lambda model, start: initial_state(start))
    monkeypatch.setattr(sun_jobs, "sun_shown", lambda *args: nullcontext())
    monkeypatch.setattr(sun_jobs, "run_forecast", partial(run_forecast, variables=["t2m"]))


def a_minute_passes_at_every_look(monkeypatch) -> None:
    minutes = count()
    monkeypatch.setattr(sun_jobs, "monotonic", lambda: 60.0 * next(minutes))


def test_forecast_stores_every_run_then_finds_nothing_left(toy_model, tmp_path):
    assert sun_jobs.forecast("smoke", tmp_path) == {"new": SMOKE_RUNS, "remaining": 0}
    assert sun_jobs.forecast("smoke", tmp_path) == {"new": 0, "remaining": 0}


def test_forecast_begins_nothing_after_its_minutes_and_the_next_call_carries_on(toy_model, tmp_path, monkeypatch):
    a_minute_passes_at_every_look(monkeypatch)
    assert sun_jobs.forecast("smoke", tmp_path, minutes=2.5) == {"new": 1, "remaining": SMOKE_RUNS - 1}
    assert sun_jobs.forecast("smoke", tmp_path) == {"new": SMOKE_RUNS - 1, "remaining": 0}


def test_forecast_keeps_to_the_starts_it_is_given(toy_model, tmp_path):
    first = str(SMOKE.starts[0])
    assert sun_jobs.forecast("smoke", tmp_path, starts=[first])["new"] == len(runs_from(SMOKE, SMOKE.starts[0]))
    assert len(sun_jobs.pending_runs("smoke", tmp_path)) == SMOKE_RUNS - len(runs_from(SMOKE, SMOKE.starts[0]))
