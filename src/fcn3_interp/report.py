"""Print what an experiment found.

    uv run python -m fcn3_interp.report daily_cycle --results results
"""

import argparse
from pathlib import Path

from fcn3_interp.daily_cycle import (
    NO_SPIN_UP,
    PhaseResponse,
    agreement_with_observations,
    phase_response,
    phase_slope,
    state_carried_cycle,
)
from fcn3_interp.experiment import Experiment, experiment_named, starts_by_date
from fcn3_interp.response import step_response
from fcn3_interp.rollout import DIAGNOSTICS
from fcn3_interp.storage import load_experiment, load_reference

_TEMPERATURE_BY_HEIGHT = ("t2m", "t1000", "t925", "t850", "t700", "t500")


# A 24 hour harmonic needs more start hours per day than it has unknowns.
_START_HOURS_FOR_A_CYCLE = 4


def _phase_table(responses: list[PhaseResponse]) -> list[str]:
    stays = state_carried_cycle(responses)
    return [
        "Sun moved ahead (h) | cycle advance (h) | amplitude ratio",
        *(
            f"{r.applied_hours:>+19} | {r.comparison.phase_advance_hours:>+17.2f} | "
            f"{r.comparison.amplitude_ratio:>15.2f}"
            for r in responses
        ),
        "",
        f"Slope (1 follows the Sun, 0 ignores it): {phase_slope(responses):.2f}",
        f"Part of the cycle that stays put when the Sun moves: {stays.share:.2f} of it, "
        f"lagging by {stays.lag_hours:.1f} h",
        f"  misfit {stays.misfit:.2f}, against {stays.rigid_shift_misfit:.2f} "
        "for a cycle that simply moves with the Sun",
    ]


def _traces_the_daily_cycle(experiment: Experiment) -> bool:
    return min(len(day) for day in starts_by_date(experiment)) >= _START_HOURS_FOR_A_CYCLE


def daily_cycle_report(experiment: Experiment, root: Path) -> list[str]:
    reference = load_reference(root, experiment)
    t2m = load_experiment(root, experiment, ["t2m"]).sel(variable="t2m")
    observed = agreement_with_observations(
        t2m.sel(clock="true"), reference.era5_t2m, reference.land
    )
    responses = phase_response(t2m, reference.land)
    return [*_agreement_lines(observed), *_phase_table(responses)]


def _agreement_lines(observed) -> list[str]:
    return [
        "Undisturbed daily cycle vs ERA5 (land):",
        f"  amplitude ratio {observed.amplitude_ratio:.2f}, "
        f"peak arrives {observed.phase_advance_hours:+.1f} h early",
        "",
    ]


def _single_step_cycle(t2m, reference) -> list[str]:
    observed = agreement_with_observations(
        t2m.sel(clock="true"), reference.era5_t2m, reference.land, NO_SPIN_UP
    )
    return [
        *_agreement_lines(observed),
        "Land daily cycle traced by single steps:",
        *_phase_table(phase_response(t2m, reference.land, NO_SPIN_UP)),
        "",
    ]


def one_step_report(experiment: Experiment, root: Path) -> list[str]:
    reference = load_reference(root, experiment)
    forecast = load_experiment(root, experiment, DIAGNOSTICS)
    responses = [
        step_response(forecast, reference.land, str(clock))
        for clock in forecast.clock.values
        if clock != "true"
    ]
    t2m = forecast.sel(variable="t2m")
    phase = _single_step_cycle(t2m, reference) if _traces_the_daily_cycle(experiment) else []
    return [
        *phase,
        "2 m temperature change after one step (K RMS) and what its land pattern follows:",
        "clock      |  land | ocean | ratio | summed daylight | instant Sun",
        *(
            f"{r.clock:<10} | {r.rms_land['t2m']:5.2f} | {r.rms_ocean['t2m']:5.2f} | "
            f"{r.rms_land['t2m'] / r.rms_ocean['t2m']:5.1f} | "
            f"{r.sunlight_correlation:15.2f} | {r.instant_correlation:11.2f}"
            for r in responses
        ),
        "",
        "Land 2 m temperature change by daylight (K RMS). A heat source changes nothing in the dark:",
        "clock      | Sun up under either clock | dark under both",
        *(f"{r.clock:<10} | {r.rms_lit_land:25.2f} | {r.rms_dark_land:15.2f}" for r in responses),
        "",
        "Land temperature change by height (K RMS):",
        "clock      | " + " | ".join(f"{name:>5}" for name in _TEMPERATURE_BY_HEIGHT),
        *(
            f"{r.clock:<10} | "
            + " | ".join(f"{r.rms_land[name]:5.2f}" for name in _TEMPERATURE_BY_HEIGHT)
            for r in responses
        ),
    ]


def report(experiment: Experiment, root: Path) -> list[str]:
    if experiment.steps == 1:
        return one_step_report(experiment, root)
    return daily_cycle_report(experiment, root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print("\n".join(report(experiment_named(args.experiment), args.results)))


if __name__ == "__main__":
    main()
