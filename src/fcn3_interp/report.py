"""Print what an experiment found.

    uv run python -m fcn3_interp.report daily_cycle --results results
"""

import argparse
from pathlib import Path

import xarray as xr

from fcn3_interp.daily_cycle import (
    NO_SPIN_UP,
    PhaseResponse,
    agreement_with_observations,
    phase_response,
    phase_slope,
    cycle_split_by_surface,
    state_carried_cycle,
)
from fcn3_interp.blocks import block_effects, largest_difference
from fcn3_interp.experiment import (
    ALL_BLOCKS,
    LOCAL_BLOCKS,
    WHOLE_GLOBE_BLOCKS,
    Experiment,
    experiment_named,
    starts_by_date,
)
from fcn3_interp.headline import comparison_lines, headline
from fcn3_interp.night import (
    DEPTH_BANDS_DEGREES,
    REGION_LABELS,
    NightBand,
    change_by_what_the_model_was_shown,
    clocks_with_shared_night,
    deep_night_match,
    night_response,
)
from fcn3_interp.response import step_response
from fcn3_interp.rollout import DIAGNOSTICS
from fcn3_interp.storage import load_experiment, load_reference
from fcn3_interp.sun import BlockwiseSun, NightlessSun, clock_label, hours_moved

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


def _night_lines(t2m, land, start_temperature) -> list[str]:
    lines = [
        "Land 2 m temperature change in the dark (K), by how far the Sun stays below the horizon.",
        "Mean change on the evening and morning sides, beside what two kinds of clock would give:",
        "a clock on the state resets the weather to the fake time; a clock on the rate only paces the cooling.",
    ]
    for clock in clocks_with_shared_night(t2m):
        match = deep_night_match(t2m, land, start_temperature, clock)
        lines += [
            "",
            f"{clock}: deeper than 12 deg, the change follows a clock on the state with slope "
            f"{match['state_clock'].slope:+.2f} (r {match['state_clock'].correlation:+.2f}), "
            f"a clock on the rate with slope {match['rate_clock'].slope:+.2f} (r {match['rate_clock'].correlation:+.2f})",
            "    depth    |  RMS | seen: eve | morn | state clock: eve | morn | rate clock: eve | morn",
            *(
                f"  {band.nearest_degrees:>3.0f}-{band.farthest_degrees:<3.0f} deg | {band.rms_change:4.2f} | "
                f"{band.change['evening']:>+9.2f} | {band.change['morning']:>+4.2f} | "
                f"{band.state_clock['evening']:>+16.2f} | {band.state_clock['morning']:>+4.2f} | "
                f"{band.rate_clock['evening']:>+15.2f} | {band.rate_clock['morning']:>+4.2f}"
                for band in night_response(t2m, land, start_temperature, clock)
                if band.rms_change == band.rms_change
            ),
        ]
    return [*lines, ""]


def _memory_lines(forecast, land) -> list[str]:
    lines = [
        "Part of each variable's daily cycle that stays put when the Sun moves (share, lag, cycle size):",
        "variable |  land share | lag (h) |   size |  ocean share | lag (h) |   size",
    ]
    for variable, surfaces in cycle_split_by_surface(forecast, land, NO_SPIN_UP).items():
        land_fit, ocean_fit = surfaces["land"], surfaces["ocean"]
        lines.append(
            f"{variable:<8} | {land_fit.share:>11.2f} | {land_fit.lag_hours:>7.1f} | {land_fit.cycle_size:>6.2f} | "
            f"{ocean_fit.share:>12.2f} | {ocean_fit.lag_hours:>7.1f} | {ocean_fit.cycle_size:>6.2f}"
        )
    return [*lines, ""]


def one_step_report(experiment: Experiment, root: Path) -> list[str]:
    reference = load_reference(root, experiment)
    forecast = load_experiment(root, experiment, DIAGNOSTICS)
    responses = [
        step_response(forecast, reference.land, str(clock))
        for clock in forecast.clock.values
        if clock != "true"
    ]
    t2m = forecast.sel(variable="t2m")
    traces_cycle = _traces_the_daily_cycle(experiment)
    phase = _single_step_cycle(t2m, reference) if traces_cycle else []
    follow_ups = (
        [
            *_night_lines(t2m, reference.land, reference.era5_t2m.isel(lead_time=0)),
            *_memory_lines(forecast, reference.land),
        ]
        if traces_cycle
        else []
    )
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
        "",
        *follow_ups,
    ]


_SUN_UP = (-90, 0)


def _band_label(band: NightBand) -> str:
    if band.nearest_degrees < 0:
        return "Sun up"
    return f"{band.nearest_degrees:.0f}-{band.farthest_degrees:.0f} deg"


def _has_land(band: NightBand) -> bool:
    return band.rms_change == band.rms_change


def nightless_report(experiment: Experiment, root: Path) -> list[str]:
    """What changes when the model can no longer see where the Sun is at night."""
    counterpart = experiment_named(experiment.paired_with)
    reference = load_reference(root, counterpart)
    land, began_at = reference.land, reference.era5_t2m.isel(lead_time=0)
    t2m = xr.concat(
        [load_experiment(root, counterpart, ["t2m"]), load_experiment(root, experiment, ["t2m"])],
        dim="clock",
    ).sel(variable="t2m")

    removed = night_response(
        t2m, land, began_at, "nightless_true", bands=(_SUN_UP, *DEPTH_BANDS_DEGREES)
    )
    lines = [
        "Removing the Sun's night-time values, at the true time: change in land 2 m temperature (K).",
        "A model that ignores the Sun below the horizon changes nothing.",
        "  depth      |  RMS | evening mean | morning mean",
        *(
            f"  {_band_label(band):<10} | {band.rms_change:4.2f} | {band.change['evening']:>+12.2f} | "
            f"{band.change['morning']:>+12.2f}"
            for band in removed
            if _has_land(band)
        ),
    ]

    lines += [
        "",
        "The same change, by whether the model's own Sun input at a place was edited (K):",
        *(
            f"  {REGION_LABELS[name]}: RMS {region.rms:.2f}, mean {region.mean:+.2f}"
            for name, region in change_by_what_the_model_was_shown(t2m, land, "nightless_true").items()
        ),
    ]

    moved = [clock for clock in experiment.clocks if hours_moved(clock)]
    for clock in sorted(moved, key=hours_moved):
        seeing, blind = clock_label(clock.clock), clock_label(clock)
        with_night = night_response(t2m, land, began_at, seeing)
        without_night = night_response(t2m, land, began_at, blind, baseline="nightless_true")
        pacing_with = deep_night_match(t2m, land, began_at, seeing)["rate_clock"]
        pacing_without = deep_night_match(t2m, land, began_at, blind, baseline="nightless_true")["rate_clock"]
        lines += [
            "",
            f"Sun moved {hours_moved(clock):+d} h: response in the dark with and without the Sun's night-time values (K).",
            f"  Deeper than 12 deg it follows pacing with slope {pacing_with.slope:+.2f} (r {pacing_with.correlation:+.2f}) "
            f"when the model sees the night Sun, {pacing_without.slope:+.2f} (r {pacing_without.correlation:+.2f}) when it cannot.",
            "  depth      | RMS seeing | RMS blind | mean seeing: eve | morn | mean blind: eve | morn",
            *(
                f"  {_band_label(seen):<10} | {seen.rms_change:>10.2f} | {unseen.rms_change:>9.2f} | "
                f"{seen.change['evening']:>+16.2f} | {seen.change['morning']:>+4.2f} | "
                f"{unseen.change['evening']:>+15.2f} | {unseen.change['morning']:>+4.2f}"
                for seen, unseen in zip(with_night, without_night)
                if _has_land(seen)
            ),
        ]
    return lines


def _kind(block: int) -> str:
    return "whole-globe" if block in WHOLE_GLOBE_BLOCKS else "local"


def blocks_name(blocks: frozenset[int]) -> str:
    if blocks == ALL_BLOCKS:
        return "all ten blocks"
    if blocks == WHOLE_GLOBE_BLOCKS:
        return "the two whole-globe blocks"
    if blocks == LOCAL_BLOCKS:
        return "the eight local blocks"
    if len(blocks) == 1:
        (block,) = blocks
        return f"only block {block} ({_kind(block)})"
    (left_out,) = ALL_BLOCKS - blocks
    return f"all but block {left_out} ({_kind(left_out)})"


def block_report(experiment: Experiment, root: Path) -> list[str]:
    """Which blocks carry the response to a moved Sun."""
    counterpart = experiment_named(experiment.paired_with)
    land = load_reference(root, counterpart).land
    t2m = xr.concat(
        [load_experiment(root, counterpart, ["t2m"]), load_experiment(root, experiment, ["t2m"])],
        dim="clock",
    ).sel(variable="t2m")
    lines = []
    for whole_model in sorted({clock.clock for clock in experiment.clocks}, key=hours_moved):
        label = clock_label(whole_model)
        in_every_block = clock_label(BlockwiseSun(whole_model, ALL_BLOCKS))
        lines += [
            f"Sun moved {hours_moved(whole_model):+d} h. Given to every block it differs from moving it for the "
            f"whole model by at most {largest_difference(t2m, in_every_block, label):.3f} K.",
            "Share of the whole-model change in land 2 m temperature reproduced, and its size (K RMS):",
            "blocks given the moved Sun         | sunlit share |  RMS | dark share |  RMS",
            *(
                f"{blocks_name(effect.blocks):<34} | {effect.sunlit.share:>12.2f} | {effect.sunlit.rms:4.2f} | "
                f"{effect.dark.share:>10.2f} | {effect.dark.rms:4.2f}"
                for effect in block_effects(t2m, land, label)
            ),
            "",
        ]
    return lines


def report(experiment: Experiment, root: Path) -> list[str]:
    if all(isinstance(clock, BlockwiseSun) for clock in experiment.clocks):
        return block_report(experiment, root)
    if all(isinstance(clock, NightlessSun) for clock in experiment.clocks):
        return nightless_report(experiment, root)
    if experiment.steps == 1:
        return one_step_report(experiment, root)
    return daily_cycle_report(experiment, root)


def comparison(names: list[str], root: Path) -> list[str]:
    """The headline findings of several single-step experiments, side by side."""
    return comparison_lines({name: headline(experiment_named(name), root) for name in names})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", nargs="?")
    parser.add_argument("--compare", nargs="+", metavar="EXPERIMENT", help="show several experiments side by side")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.compare:
        print("\n".join(comparison(args.compare, args.results)))
    elif args.experiment:
        print("\n".join(report(experiment_named(args.experiment), args.results)))
    else:
        parser.error("name an experiment or use --compare")


if __name__ == "__main__":
    main()
