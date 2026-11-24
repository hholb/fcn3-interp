"""Does the daily temperature cycle follow the Sun the model is told about?"""

from dataclasses import dataclass

import numpy as np
import xarray as xr

from fcn3_interp.sun import ShiftedSun, parse_clock

_HOURS_PER_DAY = 24.0
_RADIANS_PER_HOUR = 2 * np.pi / _HOURS_PER_DAY
_ONE_HOUR = np.timedelta64(1, "h")

SPIN_UP = np.timedelta64(24, "h")
NO_SPIN_UP = np.timedelta64(0, "h")
MIN_AMPLITUDE_K = 2.0


@dataclass(frozen=True)
class DailyCycle:
    mean: np.ndarray
    amplitude: np.ndarray
    peak_hour: np.ndarray
    """UTC hour of the daily maximum."""


def fit_daily_cycle(hours: np.ndarray, values: np.ndarray) -> DailyCycle:
    """Least-squares 24 hour harmonic through ``values`` sampled at ``hours``.

    ``values`` has the samples on its first axis; any further axes are fitted
    independently.
    """
    angle = _RADIANS_PER_HOUR * np.asarray(hours, dtype=float)
    design = np.stack([np.ones_like(angle), np.cos(angle), np.sin(angle)], axis=1)
    samples = values.reshape(len(angle), -1)
    mean, cosine, sine = (np.linalg.pinv(design) @ samples).reshape(3, *values.shape[1:])
    peak_hour = np.mod(np.arctan2(sine, cosine) / _RADIANS_PER_HOUR, _HOURS_PER_DAY)
    return DailyCycle(mean, np.hypot(cosine, sine), peak_hour)


def wrap_hours(hours):
    """Map an hour difference into [-12, 12)."""
    return np.mod(np.asarray(hours) + 12.0, _HOURS_PER_DAY) - 12.0


def circular_mean_hours(hours, weights) -> float:
    angle = _RADIANS_PER_HOUR * np.asarray(hours)
    mean_angle = np.arctan2(np.sum(weights * np.sin(angle)), np.sum(weights * np.cos(angle)))
    return float(wrap_hours(mean_angle / _RADIANS_PER_HOUR))


def area_weights(lat) -> np.ndarray:
    return np.clip(np.cos(np.deg2rad(np.asarray(lat))), 0.0, None)[:, None]


def _settled_samples(
    t2m: xr.DataArray, midnight: np.datetime64, spin_up: np.timedelta64
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten forecasts after spin-up into (UTC hours, [sample, lat, lon])."""
    if "member" not in t2m.dims:
        t2m = t2m.expand_dims("member")
    settled = t2m.sel(lead_time=t2m.lead_time > spin_up).transpose(
        "start", "member", "lead_time", "lat", "lon"
    )
    valid_time = settled.start.values[:, None] + settled.lead_time.values[None, :]
    hours = (valid_time - midnight) / _ONE_HOUR
    hours = np.broadcast_to(hours[:, None, :], settled.shape[:3])
    return hours.reshape(-1), settled.values.reshape(-1, *settled.shape[3:])


def _cycle(t2m: xr.DataArray, midnight: np.datetime64, spin_up: np.timedelta64) -> DailyCycle:
    return fit_daily_cycle(*_settled_samples(t2m, midnight, spin_up))


def _by_date(t2m: xr.DataArray):
    """Group starts on the same day; their staggered hours share one cycle."""
    dates = t2m.start.values.astype("datetime64[D]")
    for date in np.unique(dates):
        yield date, t2m.isel(start=dates == date)


def _cycle_weights(control: DailyCycle, land: xr.DataArray) -> np.ndarray:
    has_cycle = land.values & (control.amplitude > MIN_AMPLITUDE_K)
    return area_weights(land.lat.values) * has_cycle


@dataclass(frozen=True)
class CycleComparison:
    phase_advance_hours: float
    """How much earlier the daily maximum arrives than in the baseline."""
    amplitude_ratio: float


def _compare(cycle: DailyCycle, baseline: DailyCycle, weights: np.ndarray) -> CycleComparison:
    return CycleComparison(
        phase_advance_hours=circular_mean_hours(
            wrap_hours(baseline.peak_hour - cycle.peak_hour), weights
        ),
        amplitude_ratio=float(
            np.sum(weights * cycle.amplitude) / np.sum(weights * baseline.amplitude)
        ),
    )


def _average(comparisons: list[CycleComparison]) -> CycleComparison:
    return CycleComparison(
        phase_advance_hours=circular_mean_hours(
            [c.phase_advance_hours for c in comparisons], np.ones(len(comparisons))
        ),
        amplitude_ratio=float(np.mean([c.amplitude_ratio for c in comparisons])),
    )


@dataclass(frozen=True)
class PhaseResponse:
    clock: str
    applied_hours: int
    comparison: CycleComparison


def phase_response(
    t2m: xr.DataArray, land: xr.DataArray, spin_up: np.timedelta64 = SPIN_UP
) -> list[PhaseResponse]:
    """Shift of the land daily cycle under each Sun clock, relative to the true Sun.

    ``t2m`` is (start, clock, member, lead_time, lat, lon). A model that follows
    the Sun advances its cycle by the hours the Sun was moved ahead. Single-step
    forecasts from many start hours have nothing to spin up; pass ``NO_SPIN_UP``.
    """

    def compare_on(date, forecasts, label) -> CycleComparison:
        control = _cycle(forecasts.sel(clock="true"), date, spin_up)
        shifted = _cycle(forecasts.sel(clock=label), date, spin_up)
        return _compare(shifted, control, _cycle_weights(control, land))

    shifted_labels = [
        label
        for label in t2m.clock.values
        if label != "true" and isinstance(parse_clock(label), ShiftedSun)
    ]
    return [
        PhaseResponse(
            clock=label,
            applied_hours=parse_clock(label).hours,
            comparison=_average(
                [compare_on(date, forecasts, label) for date, forecasts in _by_date(t2m)]
            ),
        )
        for label in shifted_labels
    ]


def phase_slope(responses: list[PhaseResponse]) -> float:
    """Phase advance per hour of applied shift: 1 follows the Sun, 0 ignores it.

    Only shifts under 12 hours either way count, since longer ones are ambiguous
    modulo a day.
    """
    usable = [r for r in responses if 0 < abs(r.applied_hours) < 12]
    applied = np.array([r.applied_hours for r in usable], dtype=float)
    observed = np.array([r.comparison.phase_advance_hours for r in usable])
    return float(np.sum(applied * observed) / np.sum(applied**2))


@dataclass(frozen=True)
class StateCarriedCycle:
    share: float
    """Size of the part of the cycle that stays put, relative to the undisturbed cycle."""
    lag_hours: float
    """How far that part lags the undisturbed cycle."""
    misfit: float
    """RMS distance between observed and fitted cycles, in undisturbed amplitudes."""
    rigid_shift_misfit: float
    """The same for a cycle that simply moves with the Sun."""


def _turned_by(hours) -> np.ndarray:
    return np.exp(1j * _RADIANS_PER_HOUR * np.asarray(hours, dtype=float))


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.abs(values) ** 2)))


def state_carried_cycle(responses: list[PhaseResponse]) -> StateCarriedCycle:
    """Split the daily cycle into a part that moves with the Sun and a part that stays put.

    Each shifted cycle is modelled as ``stays + (1 - stays) * moved``. A model
    that replaces its state with the usual weather for the fake time moves the
    whole cycle, so nothing stays. A model whose state persists while the Sun
    heats it keeps the input state's own cycle where it was.
    """
    informative = [r for r in responses if r.applied_hours % 24 != 0]
    observed = np.array(
        [r.comparison.amplitude_ratio for r in informative]
    ) * _turned_by([r.comparison.phase_advance_hours for r in informative])
    moved = _turned_by([r.applied_hours for r in informative])
    stays = np.sum(np.conj(1 - moved) * (observed - moved)) / np.sum(np.abs(1 - moved) ** 2)
    return StateCarriedCycle(
        share=float(abs(stays)),
        lag_hours=float(-np.angle(stays) / _RADIANS_PER_HOUR),
        misfit=_rms(observed - (stays + (1 - stays) * moved)),
        rigid_shift_misfit=_rms(observed - moved),
    )


@dataclass(frozen=True)
class CycleSplitByPlace:
    stays: np.ndarray
    """Complex, per place: the part of the cycle that stays put, relative to the undisturbed cycle."""
    weight: np.ndarray
    """How much each place's fit counts: it grows with the size of the undisturbed cycle."""


def _cycle_as_complex(cycle: DailyCycle) -> np.ndarray:
    """Amplitude and timing as one number; an earlier peak has a larger angle."""
    return cycle.amplitude * _turned_by(-cycle.peak_hour)


def state_carried_by_place(
    field: xr.DataArray, spin_up: np.timedelta64 = SPIN_UP
) -> CycleSplitByPlace:
    """The fit of :func:`state_carried_cycle`, made separately at every place.

    ``field`` is (start, clock, member, lead_time, lat, lon) for one variable.
    """
    shifts = {
        str(label): parse_clock(str(label)).hours
        for label in field.clock.values
        if label != "true"
        and isinstance(parse_clock(str(label)), ShiftedSun)
        and parse_clock(str(label)).hours % 24 != 0
    }
    grid = (field.sizes["lat"], field.sizes["lon"])
    numerator = np.zeros(grid, dtype=complex)
    denominator = np.zeros(grid)
    for date, forecasts in _by_date(field):
        undisturbed = _cycle_as_complex(_cycle(forecasts.sel(clock="true"), date, spin_up))
        for label, hours in shifts.items():
            shifted = _cycle_as_complex(_cycle(forecasts.sel(clock=label), date, spin_up))
            moved = _turned_by(hours)
            numerator += np.conj((1 - moved) * undisturbed) * (shifted - moved * undisturbed)
            denominator += np.abs((1 - moved) * undisturbed) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return CycleSplitByPlace(stays=numerator / denominator, weight=denominator)


@dataclass(frozen=True)
class RegionalCycleSplit:
    share: float
    lag_hours: float
    cycle_size: float
    """Typical size of the undisturbed cycle in the region, in the field's units."""


def regional_cycle_split(
    split: CycleSplitByPlace, cycle_size: np.ndarray, region: np.ndarray
) -> RegionalCycleSplit:
    """One fit for a whole region, each place counting by area and by the size of its cycle."""
    weights = np.where(np.isfinite(split.stays), split.weight * region, 0.0)
    stays = np.sum(weights * np.nan_to_num(split.stays)) / np.sum(weights)
    return RegionalCycleSplit(
        share=float(abs(stays)),
        lag_hours=float(-np.angle(stays) / _RADIANS_PER_HOUR),
        cycle_size=float(np.sqrt(np.sum(region * cycle_size**2) / np.sum(region))),
    )


def cycle_split_by_surface(
    forecast: xr.DataArray, land: xr.DataArray, spin_up: np.timedelta64 = SPIN_UP
) -> dict[str, dict[str, RegionalCycleSplit]]:
    """For every variable, the part of the daily cycle that stays put over land and over ocean.

    ``forecast`` is (start, clock, member, lead_time, variable, lat, lon).
    """
    area = area_weights(forecast.lat.values)
    surfaces = {"land": area * land.values, "ocean": area * ~land.values}

    def split_for(variable: str) -> dict[str, RegionalCycleSplit]:
        field = forecast.sel(variable=variable)
        split = state_carried_by_place(field, spin_up)
        size = undisturbed_cycle_size(field, spin_up)
        return {name: regional_cycle_split(split, size, region) for name, region in surfaces.items()}

    return {str(variable): split_for(str(variable)) for variable in forecast["variable"].values}


def undisturbed_cycle_size(field: xr.DataArray, spin_up: np.timedelta64 = SPIN_UP) -> np.ndarray:
    """Amplitude of the daily cycle under the true Sun at each place, averaged over days."""
    amplitudes = [
        _cycle(forecasts.sel(clock="true"), date, spin_up).amplitude
        for date, forecasts in _by_date(field)
    ]
    return np.mean(amplitudes, axis=0)


def agreement_with_observations(
    control_t2m: xr.DataArray,
    era5_t2m: xr.DataArray,
    land: xr.DataArray,
    spin_up: np.timedelta64 = SPIN_UP,
) -> CycleComparison:
    """How the model's undisturbed daily cycle compares with ERA5."""
    observed_by_date = dict(_by_date(era5_t2m))

    def compare_on(date, forecasts) -> CycleComparison:
        observed = _cycle(observed_by_date[date], date, spin_up)
        return _compare(
            _cycle(forecasts, date, spin_up), observed, _cycle_weights(observed, land)
        )

    return _average([compare_on(date, f) for date, f in _by_date(control_t2m)])
