"""Does the model deepen storms when ERA5 does? The check that comes before any intervention.

    uv run python -m fcn3_interp.storm_check cases/tropical.json --results results
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from operator import attrgetter
from pathlib import Path

import numpy as np
import xarray as xr

from fcn3_interp.cases import POPULATIONS, Case, load_cases
from fcn3_interp.experiment import Experiment, Run
from fcn3_interp.lows import FARTHEST_KM
from fcn3_interp.rollout import Forecaster, forecast, in_memory
from fcn3_interp.storage import is_stored, load_experiment
from fcn3_interp.storms import Fix, Track, at, depth, fall, follow, grid_inside, km_between, lost, nearest_low, separation
from fcn3_interp.storms import PA_PER_HPA, Box
from fcn3_interp.sun import TRUE_SUN

CHECK = "storm_check"
FIELDS = ("msl", "u10m", "v10m")
MEMBERS = 8
FORECAST_STEPS = 12
STEP_MEMBERS = 2

# How far a storm's centre may move in one 6-hour step. Winter storms are given the
# same reach they were found with when the cases were drawn.
SEARCH_KM = {"tropical": 300.0, "winter": FARTHEST_KM}

SEPARATION_BAR = 0.75
SIZE_BAR = 0.5
POSITION_BAR_KM = {"tropical": 200.0, "winter": 300.0}
STEP_AGREEMENT_BAR = 0.5

_SIX_HOURS = np.timedelta64(6, "h")


def forecasts_for(case: Case, members: int = MEMBERS, steps: int = FORECAST_STEPS) -> Experiment:
    """Forecasts of one storm, started 24 hours before its window opens."""
    return Experiment(
        name=f"{CHECK}/{case.name}/forecasts",
        starts=(case.start,),
        clocks=(TRUE_SUN,),
        members=members,
        steps=steps,
        thinning=1,
    )


def single_steps_for(case: Case, members: int = STEP_MEMBERS) -> Experiment:
    """One step from each 6-hourly state inside a storm's window."""
    return Experiment(
        name=f"{CHECK}/{case.name}/single_steps",
        starts=tuple(case.window_opens + hours * _SIX_HOURS for hours in range(4)),
        clocks=(TRUE_SUN,),
        members=members,
        steps=1,
        thinning=1,
    )


def around(state: xr.DataArray, box: Box) -> xr.DataArray:
    """The fields the check needs, inside a storm's box."""
    rows, columns = grid_inside(box, state.lat.values, state.lon.values)
    return state.sel(variable=list(FIELDS)).isel(lat=rows).isel(lon=columns)


def storm_forecast(model: Forecaster, initial_state: xr.DataArray, run: Run, box: Box) -> xr.DataArray:
    """One forecast, keeping only the fields around the storm."""
    return xr.concat(
        [in_memory(around(state, box)) for state in forecast(model, initial_state, run)], dim="lead_time"
    )


def observed_leads(steps: int = FORECAST_STEPS) -> np.ndarray:
    """Six-hourly leads from the forecast's start to its end."""
    return np.arange(steps + 1) * _SIX_HOURS


def observed_path(root: Path | str, case: Case) -> Path:
    return Path(root) / CHECK / case.name / "observed.zarr"


def save_observed(fields: xr.DataArray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields.to_dataset(name="observed").to_zarr(path, mode="w")


def load_observed(root: Path | str, case: Case) -> xr.DataArray:
    path = observed_path(root, case)
    if not path.exists():
        raise FileNotFoundError(f"Missing ERA5 fields {path}; fetch the observed storms first")
    return xr.open_zarr(path).observed.load()


def load_forecasts(root: Path | str, experiment: Experiment) -> xr.DataArray:
    """A storm's stored forecasts: (start, member, lead_time, variable, lat, lon)."""
    return load_experiment(root, experiment, FIELDS).isel(clock=0)


def _pressure(fields: xr.DataArray) -> xr.DataArray:
    return fields.sel(variable="msl")


def observed_track(case: Case, observed: xr.DataArray) -> Track:
    return follow(_pressure(observed), case.start, case.lat, case.lon, SEARCH_KM[case.population])


def member_tracks(case: Case, forecasts: xr.DataArray) -> list[Track]:
    """Each member's storm, followed from where the storm is when the forecast starts."""
    return [
        follow(_pressure(forecasts.sel(member=member)), case.start, case.lat, case.lon, SEARCH_KM[case.population])
        for member in forecasts.member.values
    ]


@dataclass(frozen=True)
class CaseResult:
    case: Case
    observed_fall: float
    """ERA5's fall in central pressure over the window, hPa."""
    in_era5: bool = True
    """Whether ERA5 holds a storm centre to follow through the window."""
    member_falls: tuple[float, ...] = ()
    km_from_observed: float | None = None
    """How far the median member's centre is from ERA5's when the window opens."""
    members_lost: int = 0
    """Members whose storm could not be followed to the window's end."""

    @property
    def forecast_fall(self) -> float | None:
        return float(np.median(self.member_falls)) if self.member_falls else None

    @property
    def set_aside(self) -> bool:
        """Forecast, but with the storm lost or too far from ERA5's to compare depths."""
        if not self.member_falls:
            return False
        mostly_lost = 2 * self.members_lost > len(self.member_falls)
        return mostly_lost or self.km_from_observed > POSITION_BAR_KM[self.case.population]


def _km_apart(one: Fix, other: Fix) -> float:
    return float(km_between(one.lat, one.lon, other.lat, other.lon))


def case_result(case: Case, observed: xr.DataArray, forecasts: xr.DataArray | None = None) -> CaseResult:
    """What ERA5 did over a storm's window and, if forecasts are given, what each member did."""
    seen = observed_track(case, observed)
    in_era5 = not lost(seen, case.window_closes)
    if forecasts is None or not in_era5:
        return CaseResult(case, fall(seen, case.window_opens), in_era5)
    tracks = member_tracks(case, forecasts)
    seen_opening = at(seen, case.window_opens)
    return CaseResult(
        case,
        fall(seen, case.window_opens),
        member_falls=tuple(fall(track, case.window_opens) for track in tracks),
        km_from_observed=float(np.median([_km_apart(at(track, case.window_opens), seen_opening) for track in tracks])),
        members_lost=sum(lost(track, case.window_closes) for track in tracks),
    )


def _observed_pressure(case: Case, observed: xr.DataArray, time: np.datetime64) -> np.ndarray:
    """ERA5's sea level pressure round the storm at one time, in hPa."""
    lead = np.datetime64(time, "ns") - np.datetime64(case.start, "ns")
    return _pressure(observed).sel(lead_time=lead).values / PA_PER_HPA


def step_changes(case: Case, observed: xr.DataArray, steps: xr.DataArray) -> tuple[list[float], list[float]]:
    """How much the storm deepens in 6 hours from each state in the window: model, then ERA5.

    ``steps`` is (start, member, lead_time, variable, lat, lon) with one lead.
    The model's storm is looked for around ERA5's centre at the start. Deepening
    is the growth in the storm's depth below its surroundings. States where
    ERA5 or every member has no storm centre are left out.
    """
    seen = observed_track(case, observed)
    lats, lons = steps.lat.values, steps.lon.values
    modelled, in_era5 = [], []
    for start in steps.start.values:
        before, after = at(seen, start), at(seen, start + _SIX_HOURS)
        fields = _pressure(steps.sel(start=start)).isel(lead_time=0).values / PA_PER_HPA
        found = [(field, nearest_low(field, lats, lons, before, SEARCH_KM[case.population])) for field in fields]
        depths = [depth(field, lats, lons, centre) for field, centre in found if centre.centred]
        if not (before.centred and after.centred and depths):
            continue
        seen_lats, seen_lons = observed.lat.values, observed.lon.values
        depth_before = depth(_observed_pressure(case, observed, start), seen_lats, seen_lons, before)
        depth_after = depth(_observed_pressure(case, observed, start + _SIX_HOURS), seen_lats, seen_lons, after)
        modelled.append(float(np.median(depths)) - depth_before)
        in_era5.append(depth_after - depth_before)
    return modelled, in_era5


def step_agreement(modelled: Sequence[float], in_era5: Sequence[float]) -> float:
    """Correlation between the model's and ERA5's 6-hour deepening."""
    return float(np.corrcoef(modelled, in_era5)[0, 1])


@dataclass(frozen=True)
class Verdict:
    population: str
    deepening_cases: int
    steady_cases: int
    observed_separation: float
    observed_fall: float
    """ERA5's median fall over the deepening cases, hPa."""
    absent_from_era5: int = 0
    """Cases with no storm centre in ERA5 to follow; left out of everything else."""
    forecast_cases: int = 0
    set_aside: int = 0
    forecast_separation: float | None = None
    forecast_fall: float | None = None
    """The model's median fall over the deepening cases that were kept, hPa."""

    @property
    def era5_separates(self) -> bool:
        return self.observed_separation >= SEPARATION_BAR

    @property
    def size_share(self) -> float | None:
        """The model's fall as a share of ERA5's."""
        if self.forecast_fall is None or self.observed_fall <= 0:
            return None
        return self.forecast_fall / self.observed_fall

    @property
    def model_shows_it(self) -> bool:
        return (
            self.forecast_separation is not None
            and self.forecast_separation >= SEPARATION_BAR
            and self.size_share is not None
            and self.size_share >= SIZE_BAR
        )


def _falls(results: Sequence[CaseResult], deepens: bool, of) -> list[float]:
    return [of(result) for result in results if result.case.deepens == deepens]


def _median(values: Sequence[float]) -> float:
    return float(np.median(values)) if values else float("nan")


_IN_ERA5 = attrgetter("observed_fall")
_IN_THE_MODEL = attrgetter("forecast_fall")


def era5_verdict(population: str, results: Sequence[CaseResult]) -> Verdict:
    """Whether ERA5 itself deepens the deepening cases more than the steady ones."""
    present = [result for result in results if result.in_era5]
    return Verdict(
        population,
        deepening_cases=sum(result.case.deepens for result in present),
        steady_cases=sum(not result.case.deepens for result in present),
        observed_separation=separation(_falls(present, True, _IN_ERA5), _falls(present, False, _IN_ERA5)),
        observed_fall=_median(_falls(present, True, _IN_ERA5)),
        absent_from_era5=len(results) - len(present),
    )


def verdict(population: str, results: Sequence[CaseResult]) -> Verdict:
    """Judge one population's cases against the agreed bar.

    The model is judged on the cases it has forecasts for and whose storm is
    where ERA5's is; its fall is compared with ERA5's over those same cases.
    """
    in_era5 = era5_verdict(population, results)
    forecast = [result for result in results if result.member_falls]
    kept = [result for result in forecast if not result.set_aside]
    counted = replace(in_era5, forecast_cases=len(forecast), set_aside=len(forecast) - len(kept))
    deepening = _falls(kept, True, _IN_THE_MODEL)
    if not deepening:
        return counted
    return replace(
        counted,
        forecast_separation=separation(deepening, _falls(kept, False, _IN_THE_MODEL)),
        forecast_fall=_median(deepening),
        observed_fall=_median(_falls(kept, True, _IN_ERA5)),
    )


def _passed(passed: bool) -> str:
    return "pass" if passed else "FAIL"


def verdict_lines(found: Verdict) -> list[str]:
    lines = [
        f"{found.population}: {found.deepening_cases} deepening and {found.steady_cases} steady cases"
        f" ({found.absent_from_era5} more have no storm centre in ERA5)",
        f"  ERA5 separates them: {found.observed_separation:.2f} "
        f"(bar {SEPARATION_BAR}) {_passed(found.era5_separates)}",
    ]
    if found.forecast_separation is None:
        return [*lines, f"  ERA5 median fall in deepening cases: {found.observed_fall:.1f} hPa", "  no forecasts to judge yet"]
    share = found.size_share
    return [
        *lines,
        f"  forecast for {found.forecast_cases} cases, {found.set_aside} set aside (storm lost or misplaced)",
        f"  the model separates them: {found.forecast_separation:.2f} "
        f"(bar {SEPARATION_BAR}) {_passed(found.forecast_separation >= SEPARATION_BAR)}",
        f"  median fall in deepening cases: model {found.forecast_fall:.1f} hPa, ERA5 {found.observed_fall:.1f} hPa, "
        f"share {share if share is not None else float('nan'):.2f} (bar {SIZE_BAR}) "
        f"{_passed(share is not None and share >= SIZE_BAR)}",
        f"  the model shows it: {_passed(found.model_shows_it)}",
    ]


def case_lines(results: Sequence[CaseResult]) -> list[str]:
    def line(result: CaseResult) -> str:
        kind = "deepening" if result.case.deepens else "steady"
        modelled = "" if result.forecast_fall is None else (
            f"  model {result.forecast_fall:+6.1f} hPa, {result.km_from_observed:5.0f} km from ERA5"
            + ("  (set aside)" if result.set_aside else "")
        )
        if not result.in_era5:
            return f"  {kind:9s} {result.case.name:30s} no storm centre in ERA5"
        return f"  {kind:9s} {result.case.name:30s} ERA5 {result.observed_fall:+6.1f} hPa{modelled}"

    return [line(result) for result in results]


def _stored(root: Path, experiment: Experiment) -> xr.DataArray | None:
    return load_forecasts(root, experiment) if is_stored(root, experiment) else None


def results_for(cases: Sequence[Case], root: Path, members: int, steps: int) -> list[CaseResult]:
    def one(case: Case) -> CaseResult:
        forecasts = _stored(root, forecasts_for(case, members, steps))
        return case_result(case, load_observed(root, case), None if forecasts is None else forecasts.isel(start=0))

    return [one(case) for case in cases]


def step_lines(cases: Sequence[Case], root: Path) -> list[str]:
    modelled, in_era5 = [], []
    for case in cases:
        steps = _stored(root, single_steps_for(case))
        if steps is not None:
            model, era5 = step_changes(case, load_observed(root, case), steps)
            modelled += model
            in_era5 += era5
    if len(modelled) < 3:
        return []
    agreement = step_agreement(modelled, in_era5)
    return [
        f"  single steps follow ERA5's 6-hour change: r = {agreement:.2f} over {len(modelled)} steps "
        f"(bar {STEP_AGREEMENT_BAR}) {_passed(agreement >= STEP_AGREEMENT_BAR)}"
    ]


def report(cases: Sequence[Case], root: Path, members: int = MEMBERS, steps: int = FORECAST_STEPS) -> list[str]:
    lines = []
    for population in POPULATIONS:
        chosen = [case for case in cases if case.population == population]
        if chosen:
            results = results_for(chosen, root, members, steps)
            lines += [*verdict_lines(verdict(population, results)), *step_lines(chosen, root), *case_lines(results), ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Report whether the model deepens storms when ERA5 does")
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--members", type=int, default=MEMBERS)
    parser.add_argument("--steps", type=int, default=FORECAST_STEPS)
    args = parser.parse_args()
    cases = [case for path in args.cases for case in load_cases(path)]
    print("\n".join(report(cases, args.results, args.members, args.steps)))


if __name__ == "__main__":
    main()
