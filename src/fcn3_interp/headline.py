"""The few numbers that summarise a single-step experiment, for comparing repeats."""

from pathlib import Path

import numpy as np

from fcn3_interp.daily_cycle import (
    NO_SPIN_UP,
    agreement_with_observations,
    phase_response,
    state_carried_cycle,
    phase_slope,
)
from fcn3_interp.experiment import Experiment
from fcn3_interp.response import step_response
from fcn3_interp.rollout import DIAGNOSTICS
from fcn3_interp.storage import load_experiment, load_reference

_DARK_SHARE_HOURS = (1, 3, 6)


def headline(experiment: Experiment, root: Path) -> dict[str, float]:
    """One number per finding, in the order the findings are reported."""
    reference = load_reference(root, experiment)
    forecast = load_experiment(root, experiment, DIAGNOSTICS)
    land = reference.land
    t2m = forecast.sel(variable="t2m")

    observed = agreement_with_observations(t2m.sel(clock="true"), reference.era5_t2m, land, NO_SPIN_UP)
    phases = phase_response(t2m, land, NO_SPIN_UP)
    stays = state_carried_cycle(phases)
    responses = {
        hours: step_response(forecast, land, f"shift{hours:+d}h")
        for hours in (-6, -3, -1, 1, 3, 6, 24)
    }
    six = responses[6]

    def dark_share(hours: int) -> float:
        either_way = (responses[hours], responses[-hours])
        return float(np.mean([r.rms_dark_land / r.rms_lit_land for r in either_way]))

    return {
        "Daily cycle size against ERA5": observed.amplitude_ratio,
        "Daily cycle timing against ERA5 (h early)": observed.phase_advance_hours,
        "Hours the cycle moves per hour the Sun is moved": phase_slope(phases),
        "Share of the daily cycle that stays put": stays.share,
        "Lag of the part that stays (h)": stays.lag_hours,
        "Land response, Sun moved 6 h (K RMS)": six.rms_land["t2m"],
        "Land response as a multiple of ocean": six.rms_land["t2m"] / six.rms_ocean["t2m"],
        "Match with daylight summed over the step": six.sunlight_correlation,
        "Match with the Sun at the start": six.instant_correlation,
        "Response at 500 hPa as a share of 2 m": six.rms_land["t500"] / six.rms_land["t2m"],
        "Whole-day move as a share of the 6 h response": responses[24].rms_land["t2m"] / six.rms_land["t2m"],
        **{
            f"Dark response as a share of sunlit, Sun moved {hours} h": dark_share(hours)
            for hours in _DARK_SHARE_HOURS
        },
    }


def comparison_lines(numbers: dict[str, dict[str, float]]) -> list[str]:
    """The same findings side by side for several experiments."""
    names = list(numbers)
    findings = list(next(iter(numbers.values())))
    widest = max(len(finding) for finding in findings)
    header = f"{'':<{widest}} | " + " | ".join(f"{name:>20}" for name in names)
    return [
        header,
        *(
            f"{finding:<{widest}} | " + " | ".join(f"{numbers[name][finding]:>20.2f}" for name in names)
            for finding in findings
        ),
    ]
