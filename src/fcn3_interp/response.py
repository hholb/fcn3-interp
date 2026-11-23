"""Where one forecast step responds when the Sun is moved."""

from dataclasses import dataclass

import numpy as np
import xarray as xr

from fcn3_interp.daily_cycle import area_weights
from fcn3_interp.sun import (
    cos_zenith,
    dark_throughout_step,
    parse_clock,
    sun_time,
    sunlight_over_step,
)


def weighted_rms(field: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sqrt(np.sum(weights * field**2) / np.sum(weights)))


def pattern_correlation(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    def centred(field):
        return field - np.sum(weights * field) / np.sum(weights)

    a, b = centred(a), centred(b)
    return float(
        np.sum(weights * a * b) / np.sqrt(np.sum(weights * a**2) * np.sum(weights * b**2))
    )


@dataclass(frozen=True)
class StepResponse:
    clock: str
    rms_land: dict[str, float]
    rms_ocean: dict[str, float]
    rms_lit_land: float
    """2 m temperature change where either clock puts the Sun up during the step."""
    rms_dark_land: float
    """The same where both clocks keep it dark; sunlight cannot explain a change here."""
    sunlight_correlation: float
    """Land 2 m temperature change vs change in daylight summed over the step."""
    instant_correlation: float
    """The same against the change in the Sun at the input instant."""


def _root_mean_square(values: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def step_response(forecast: xr.DataArray, land: xr.DataArray, clock: str) -> StepResponse:
    """Response of the first forecast step to one Sun clock, paired with the true Sun.

    ``forecast`` is (start, clock, member, lead_time, variable, lat, lon).
    """
    first_step = forecast.isel(lead_time=0)
    change = first_step.sel(clock=clock) - first_step.sel(clock="true")
    lat, lon = forecast.lat.values, forecast.lon.values
    area = area_weights(lat)
    on_land, on_ocean = area * land.values, area * ~land.values
    variables = [str(v) for v in forecast["variable"].values]
    pairs = [(start, member) for start in forecast.start.values for member in forecast.member.values]

    def change_in(variable, start, member) -> np.ndarray:
        return change.sel(variable=variable, start=start, member=member).values

    def rms_over(weights) -> dict[str, float]:
        return {
            variable: _root_mean_square(
                [weighted_rms(change_in(variable, start, member), weights) for start, member in pairs]
            )
            for variable in variables
        }

    def correlation_with(sun_change) -> float:
        return float(
            np.mean(
                [
                    pattern_correlation(change_in("t2m", start, member), sun_change(start), on_land)
                    for start, member in pairs
                ]
            )
        )

    def told(start):
        return sun_time(parse_clock(clock), start, start)

    def dark_under_both_clocks(start) -> np.ndarray:
        return dark_throughout_step(start, lat, lon) & dark_throughout_step(told(start), lat, lon)

    def t2m_rms_on_land_where(region) -> float:
        weighted = [
            (change_in("t2m", start, member), on_land * region(start)) for start, member in pairs
        ]
        values = [weighted_rms(field, weights) for field, weights in weighted if weights.sum() > 0]
        return _root_mean_square(values) if values else float("nan")

    return StepResponse(
        clock=clock,
        rms_land=rms_over(on_land),
        rms_ocean=rms_over(on_ocean),
        rms_lit_land=t2m_rms_on_land_where(lambda start: ~dark_under_both_clocks(start)),
        rms_dark_land=t2m_rms_on_land_where(dark_under_both_clocks),
        sunlight_correlation=correlation_with(
            lambda start: sunlight_over_step(told(start), lat, lon)
            - sunlight_over_step(start, lat, lon)
        ),
        instant_correlation=correlation_with(
            lambda start: cos_zenith(told(start), lat, lon) - cos_zenith(start, lat, lon)
        ),
    )
