"""Which of the model's blocks carry the Sun's effect.

Each forecast gives the moved Sun to some blocks and the true Sun to the rest.
The change that makes is compared with the change from moving the Sun for the
whole model: a share of 1 reproduces all of it, 0 none of it.
"""

from dataclasses import dataclass

import numpy as np
import xarray as xr

from fcn3_interp.daily_cycle import area_weights
from fcn3_interp.night import DEEP_NIGHT_DEGREES, degrees_below_horizon
from fcn3_interp.sun import BlockwiseSun, clock_label, parse_clock, sun_time

REGIONS = ("sunlit", "dark")


@dataclass(frozen=True)
class Reproduced:
    share: float
    """How much of the whole-model change shows up: its regression on that change."""
    rms: float
    """Typical size of the change itself, in kelvin."""


@dataclass(frozen=True)
class BlockEffect:
    blocks: frozenset[int]
    sunlit: Reproduced
    """Land where the Sun is up at some point in the step under either clock."""
    dark: Reproduced
    """Land where the Sun stays well below the horizon under both clocks."""


@dataclass
class ShareSums:
    """Sums over forecasts for comparing a partial change with the whole one, in one region."""

    weight: float = 0.0
    part_times_whole: float = 0.0
    whole_squared: float = 0.0
    part_squared: float = 0.0
    part_total: float = 0.0

    def add(self, part: np.ndarray, whole: np.ndarray, weights: np.ndarray) -> None:
        self.weight += float(weights.sum())
        self.part_times_whole += float((weights * part * whole).sum())
        self.whole_squared += float((weights * whole**2).sum())
        self.part_squared += float((weights * part**2).sum())
        self.part_total += float((weights * part).sum())

    @property
    def reproduced(self) -> Reproduced:
        return Reproduced(
            share=self.part_times_whole / self.whole_squared,
            rms=float(np.sqrt(self.part_squared / self.weight)),
        )

    @property
    def mean(self) -> float:
        """Average of the partial change over the region, in kelvin."""
        return self.part_total / self.weight


def region_weights(start, told, lat, lon, land: np.ndarray) -> dict[str, np.ndarray]:
    """Area weights for sunlit land and for land deep in the night under both Suns."""
    on_land = area_weights(lat) * land
    depth = degrees_below_horizon(start, told, lat, lon)
    return {"sunlit": on_land * (depth < 0), "dark": on_land * (depth >= DEEP_NIGHT_DEGREES)}


def _blockwise_labels(t2m: xr.DataArray, whole_model_clock: str) -> list[str]:
    return [
        str(label)
        for label in t2m.clock.values
        if isinstance(parse_clock(str(label)), BlockwiseSun)
        and clock_label(parse_clock(str(label)).clock) == whole_model_clock
    ]


def block_effects(t2m: xr.DataArray, land: xr.DataArray, whole_model_clock: str) -> list[BlockEffect]:
    """How much of the response to a moved Sun each choice of blocks reproduces.

    ``t2m`` is (start, clock, member, lead_time, lat, lon) with a single lead. It
    holds the true Sun, the Sun moved for the whole model, and the same move
    given to some blocks only.
    """
    first_step = t2m.isel(lead_time=0)
    control = first_step.sel(clock="true")
    whole = first_step.sel(clock=whole_model_clock) - control
    labels = _blockwise_labels(t2m, whole_model_clock)
    lat, lon = t2m.lat.values, t2m.lon.values
    sums = {label: {region: ShareSums() for region in REGIONS} for label in labels}

    for start in t2m.start.values:
        told = sun_time(parse_clock(whole_model_clock), start, start)
        weights = region_weights(start, told, lat, lon, land.values)
        for member in t2m.member.values:
            everywhere = whole.sel(start=start, member=member).values
            before = control.sel(start=start, member=member).values
            for label in labels:
                part = first_step.sel(clock=label, start=start, member=member).values - before
                for region in REGIONS:
                    sums[label][region].add(part, everywhere, weights[region])

    return [
        BlockEffect(
            blocks=parse_clock(label).blocks,
            sunlit=sums[label]["sunlit"].reproduced,
            dark=sums[label]["dark"].reproduced,
        )
        for label in labels
    ]


def largest_difference(t2m: xr.DataArray, clock: str, other: str) -> float:
    """The largest difference in kelvin between forecasts under two clocks."""
    first_step = t2m.isel(lead_time=0)
    return float(np.abs(first_step.sel(clock=clock) - first_step.sel(clock=other)).max())


MODES = ("alone", "frozen")


def switch_summary(sums: dict[str, dict[str, dict[str, ShareSums]]], whole: dict[str, ShareSums]) -> dict:
    """Plain numbers for every choice of units, both ways of swapping them, and both regions."""

    def numbers(region_sums: ShareSums) -> dict:
        reproduced = region_sums.reproduced
        return {"share": reproduced.share, "rms": reproduced.rms, "mean": region_sums.mean}

    return {
        "whole": {region: numbers(whole[region]) for region in REGIONS},
        "choices": {
            name: {mode: {region: numbers(by_mode[mode][region]) for region in REGIONS} for mode in MODES}
            for name, by_mode in sums.items()
        },
    }


def switch_lines(found: dict) -> list[str]:
    whole = found["whole"]
    lines = [
        "Share of the response to a moved Sun that chosen units reproduce when they alone take their",
        "moved-Sun activity, and the share lost when they alone are held at their true-Sun activity.",
        f"Whole response: sunlit land {whole['sunlit']['rms']:.2f} K RMS; land deep in the night "
        f"{whole['dark']['rms']:.2f} K RMS, mean {whole['dark']['mean']:+.3f} K.",
        "units                         | sunlit: alone | lost | dark: alone | lost | dark mean when held",
    ]
    for name, modes in found["choices"].items():
        lines.append(
            f"{name:<29} | {modes['alone']['sunlit']['share']:>13.2f} | {1 - modes['frozen']['sunlit']['share']:>4.2f} | "
            f"{modes['alone']['dark']['share']:>11.2f} | {1 - modes['frozen']['dark']['share']:>4.2f} | "
            f"{modes['frozen']['dark']['mean']:>+19.3f}"
        )
    return lines
