"""The signal study's work on a machine that has ERA5 or the model: draw, record, gather.

Each job takes storm-states as plain records and a folder to keep results in,
and skips what is already there, so it can be run again after an interruption.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fcn3_interp.lows import winter_track
from fcn3_interp.model import era5_fields, load_model, network_of, starting_state
from fcn3_interp.recording import (
    STUDY,
    Recording,
    load_recording,
    lowest_pressure_near,
    pressure_round_the_storm,
    recorded_step,
    recording_path,
    save_recording,
)
from fcn3_interp.storm_check import SEARCH_KM
from fcn3_interp.storm_jobs import lows_through
from fcn3_interp.regions import box_holding
from fcn3_interp.rollout import in_memory
from fcn3_interp.storm_states import (
    OUTCOME_HOURS,
    StormState,
    chosen,
    in_the_study,
    moved_km,
    records_of,
    state_from,
    storm_states,
    where_later,
)
from fcn3_interp.storms import (
    PA_PER_HPA,
    Fix,
    between_grid_points,
    grid_inside,
    km_between,
    nearest_low,
    surroundings,
)
from fcn3_interp.swapping import (
    OwnStep,
    as_the_model_takes_it,
    on_host,
    own_step,
    refuse_unless_as_expected,
    step_from,
    swapped_step,
    windows_on_the_models_grid,
)
from fcn3_interp.swaps import NOTHING_SWAPPED, OWN, SWAP_SETS, Swap, windows_for
from fcn3_interp.weather_swaps import ALL_WITHIN_REACH, WEATHER_SWAP_SETS, WeatherRound, WeatherSwap, weather_given

# How near the reference track's later position ERA5's storm is looked for.
NEAR_THE_TRACK_KM = 300.0
# How far round the storm's path ERA5's pressure is kept, to hold its surroundings.
OBSERVED_KM = 1400.0


def _nothing_more() -> None:
    """What to do after each result is stored, where storing it is all there is to do."""


def winter_state_records(periods: Sequence[tuple[str, str]], count: int, seed: int) -> list[dict]:
    """Follow every low through each period and draw ``count`` of their states at random."""
    tracks = pd.concat([lows_through(first_day, last_day) for first_day, last_day in periods], ignore_index=True)
    return records_of(chosen(in_the_study(storm_states(winter_track(tracks), "winter")), count, seed))


def record_storm_states(
    records: Sequence[dict], root: Path | str, after_storing: Callable[[], None] = _nothing_more
) -> int:
    """Record one step of the model from each storm-state; returns how many were new."""
    pending = [
        state for state in map(state_from, records) if not recording_path(root, state).exists()
    ]
    if not pending:
        return 0
    model = load_model()
    network = network_of(model)
    for state in pending:
        recording = recorded_step(model, network, starting_state(model, state.time), state)
        save_recording(recording, recording_path(root, state))
        after_storing()
    return len(pending)


_NO_STORM = {
    "depth_hpa": np.nan,
    "centre_from_track_km": np.nan,
    "model_deepening_hpa": np.nan,
    "model_surroundings_change_hpa": np.nan,
    "model_east_km": np.nan,
    "model_north_km": np.nan,
    "model_east_finer_km": np.nan,
    "model_north_finer_km": np.nan,
}


def _centre_and_surroundings(fields, near: Fix, within_km: float) -> tuple[Fix, float]:
    """A storm's centre in a pressure field, and the pressure of its surroundings, in hPa."""
    pressure = fields.sel(variable="msl").values / PA_PER_HPA
    lats, lons = fields.lat.values, fields.lon.values
    centre = nearest_low(pressure, lats, lons, near, within_km)
    return centre, surroundings(pressure, lats, lons, centre)


def _between_grid_points(fields, centre: Fix) -> tuple[float, float]:
    return between_grid_points(fields.sel(variable="msl").values, fields.lat.values, fields.lon.values, centre)


def storm_through_the_step(before, after, state: StormState) -> dict[str, float]:
    """The storm at the start, and what the model's own storm did in the step.

    ``before`` and ``after`` are sea level pressure round the storm, (variable, lat, lon).

    At the start: its depth below its surroundings, and how far its centre is
    from the reference track's position. In the step: how much it deepened,
    how the pressure of its surroundings changed, and how far it moved, both
    by the grid point of lowest pressure and placed finer than the grid. All
    are missing where no storm centre is found before or after the step.
    """
    reach = SEARCH_KM[state.population]
    start, round_before = _centre_and_surroundings(before, Fix(state.lat, state.lon, np.nan), reach)
    end, round_after = _centre_and_surroundings(after, start, reach)
    if not (start.centred and end.centred):
        return dict(_NO_STORM)
    east, north = moved_km(start.lat, start.lon, end.lat, end.lon)
    finer_east, finer_north = moved_km(*_between_grid_points(before, start), *_between_grid_points(after, end))
    depth_before, depth_after = round_before - start.pressure, round_after - end.pressure
    return {
        "depth_hpa": depth_before,
        "centre_from_track_km": float(km_between(state.lat, state.lon, start.lat, start.lon)),
        "model_deepening_hpa": depth_after - depth_before,
        "model_surroundings_change_hpa": round_after - round_before,
        "model_east_km": float(east),
        "model_north_km": float(north),
        "model_east_finer_km": float(finer_east),
        "model_north_finer_km": float(finer_north),
    }


def model_storm(recording: Recording, state: StormState) -> dict[str, float]:
    return storm_through_the_step(recording.before, recording.after, state)


def observed_path(root: Path | str, state: StormState) -> Path:
    return Path(root) / STUDY / "observed" / state.population / f"{state.name}.npz"


def _hours(hours) -> np.ndarray:
    return np.array([np.timedelta64(int(hour), "h") for hour in hours])


def observe_storm_states(
    records: Sequence[dict], root: Path | str, after_storing: Callable[[], None] = _nothing_more
) -> int:
    """Store ERA5's sea level pressure round each storm now and at each outcome time; returns how many were new.

    Each record needs the storm's motion over the outcome hours, which says where to look later.
    """
    new = 0
    for record in records:
        state = state_from(record)
        path = observed_path(root, state)
        if path.exists():
            continue
        places = [(state.lat, state.lon), *(where_later(record, hours) for hours in OUTCOME_HOURS)]
        box = box_holding([lat for lat, _ in places], [lon for _, lon in places], OBSERVED_KM)
        era5 = era5_fields([state.time], ["msl"], lead_time=_hours((0, *OUTCOME_HOURS)))
        rows, columns = grid_inside(box, era5.lat.values, era5.lon.values)
        kept = in_memory(era5.isel(lat=rows).isel(lon=columns))
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".unfinished.npz")
        np.savez_compressed(
            unfinished,
            pressure=kept.values[:, 0].astype(np.float32),
            hours=np.array((0, *OUTCOME_HOURS)),
            lat=kept.lat.values,
            lon=kept.lon.values,
        )
        unfinished.replace(path)
        after_storing()
        new += 1
    return new


def era5_deepening(observed: dict, record: dict) -> dict[str, float]:
    """What ERA5's own storm did over each outcome time: its deepening, and the change round it.

    Deepening is the change in depth below the surroundings; the other is the
    change in the surroundings' own pressure. ``observed`` holds ``pressure``
    (hour, lat, lon) in Pa with ``hours``, ``lat`` and ``lon``. Missing where
    ERA5 has no storm centre near the reference track's position.
    """
    lats, lons = observed["lat"], observed["lon"]
    fields = dict(zip(observed["hours"].tolist(), observed["pressure"] / PA_PER_HPA))

    def depth_and_surroundings(hours: int, lat: float, lon: float) -> np.ndarray:
        centre = nearest_low(fields[hours], lats, lons, Fix(lat, lon, np.nan), NEAR_THE_TRACK_KM)
        if not centre.centred:
            return np.array([np.nan, np.nan])
        around = surroundings(fields[hours], lats, lons, centre)
        return np.array([around - centre.pressure, around])

    now = depth_and_surroundings(0, float(record["lat"]), float(record["lon"]) % 360.0)
    changes = {hours: depth_and_surroundings(hours, *where_later(record, hours)) - now for hours in OUTCOME_HOURS}
    return {
        **{f"era5_deepening_next_{hours}h": float(change[0]) for hours, change in changes.items()},
        **{f"era5_surroundings_change_next_{hours}h": float(change[1]) for hours, change in changes.items()},
    }


_NOT_OBSERVED = {
    f"era5_{what}_next_{hours}h": np.nan for what in ("deepening", "surroundings_change") for hours in OUTCOME_HOURS
}


def _era5_deepening_stored(root: Path | str, state: StormState, record: dict) -> dict[str, float]:
    path = observed_path(root, state)
    if not path.exists():
        return dict(_NOT_OBSERVED)
    with np.load(path) as stored:
        return era5_deepening({key: stored[key] for key in stored}, record)


def gathered_path(root: Path | str, population: str) -> Path:
    return Path(root) / STUDY / f"{population}.npz"


def gathered_part_path(root: Path | str, population: str, part: int) -> Path:
    return Path(root) / STUDY / f"{population}.part-{part}.npz"


def gather_recordings(records: Sequence[dict], root: Path | str, population: str, part: int | None = None) -> int:
    """Put a population's recordings in one file, with what the model's storm did; returns how many.

    With ``part``, these records' recordings go to a part file of their own,
    for ``merge_gathered`` to join; a part with no recordings writes nothing.
    """
    pairs = [(state_from(record), record) for record in records if record["population"] == population]
    pairs = [(state, record) for state, record in pairs if recording_path(root, state).exists()]
    if not pairs and part is not None:
        return 0
    if not pairs:
        raise FileNotFoundError(f"No {population} recordings under {Path(root) / STUDY}; record them first")
    stored = [state for state, _ in pairs]
    recordings = [load_recording(recording_path(root, state)) for state in stored]
    did = pd.DataFrame(
        [
            {**model_storm(recording, state), **_era5_deepening_stored(root, state, record)}
            for recording, (state, record) in zip(recordings, pairs)
        ]
    )
    np.savez(
        gathered_path(root, population) if part is None else gathered_part_path(root, population, part),
        name=np.array([state.name for state in stored]),
        blocks=np.stack([recording.blocks for recording in recordings]),
        inputs=np.stack([recording.inputs for recording in recordings]),
        forecast=np.stack([recording.forecast for recording in recordings]),
        input_variables=recordings[0].input_variables,
        **{column: did[column].to_numpy() for column in did},
    )
    return len(stored)


def merge_gathered(root: Path | str, population: str, parts: int) -> int:
    """Join a population's gathered parts into its one file, and remove the parts; returns how many recordings."""
    paths = [path for part in range(parts) if (path := gathered_part_path(root, population, part)).exists()]
    if not paths:
        raise FileNotFoundError(f"No {population} recordings under {Path(root) / STUDY}; record them first")
    loaded = []
    for path in paths:
        with np.load(path) as part:
            loaded.append({key: part[key] for key in part})
    merged = {
        key: loaded[0][key] if key == "input_variables" else np.concatenate([part[key] for part in loaded])
        for key in loaded[0]
    }
    np.savez(gathered_path(root, population), **merged)
    for path in paths:
        path.unlink()
    return len(merged["name"])


# Sea level pressure may differ by this much, in Pa, when a storm is given back its own additions.
SAME_WITHIN_PA = 1.0


def swap_path(root: Path | str, pair: Sequence[StormState], swaps: str) -> Path:
    """Where a pair's results are kept for one set of swaps."""
    one, other = pair
    return Path(root) / STUDY / "swaps" / one.population / swaps / f"{one.name}--{other.name}.json"


@dataclass(frozen=True)
class _PairReady:
    """A pair's starting weather, where each storm lies in it, and each storm's own step."""

    model: object
    network: object
    weather: dict[str, xr.DataArray]
    centres: dict[str, tuple[float, float]]
    steps: dict[str, OwnStep]


StormAfter = Callable[[StormState, StormState, object], dict[str, float]]


def _refuse_unless_unchanged(after: xr.DataArray, step: OwnStep, given_back: str) -> None:
    largest = float(np.abs(after.values - step.after.values).max())
    if largest > SAME_WITHIN_PA:
        raise RuntimeError(
            f"Giving {step.state.name} back {given_back} changed its sea level pressure by up to {largest:.1f} Pa. "
            "The swap does not put things back where they came from, so its results would mean nothing."
        )


def _most_poleward(centres: dict[str, tuple[float, float]]) -> float:
    return max(abs(lat) for lat, _ in centres.values())


def _made_ready(model, network, pair: Sequence[StormState]) -> _PairReady:
    """Each storm's step as it is, with windows of one size so that what is swapped lines up."""
    weather = {state.name: starting_state(model, state.time) for state in pair}
    centres = {
        state.name: lowest_pressure_near(pressure_round_the_storm(weather[state.name], state), state) for state in pair
    }
    most_poleward = _most_poleward(centres)
    steps = {
        state.name: own_step(
            model,
            network,
            weather[state.name],
            state,
            windows_on_the_models_grid(centres[state.name], most_poleward),
        )
        for state in pair
    }
    return _PairReady(model, network, weather, centres, steps)


def _with_additions_swapped(ready: _PairReady, checked_first: bool) -> StormAfter:
    """How a storm's step is taken with blocks adding what they added for its donor."""
    if checked_first:
        name, step = next(iter(ready.steps.items()))
        after = swapped_step(ready.model, ready.network, ready.weather[name], step, step, OWN)
        _refuse_unless_unchanged(after, step, "what its own blocks added")

    def storm_after(recipient: StormState, donor: StormState, swap: Swap) -> dict[str, float]:
        took = ready.steps[recipient.name]
        after = swapped_step(
            ready.model, ready.network, ready.weather[recipient.name], took, ready.steps[donor.name], swap
        )
        return storm_through_the_step(took.before, after, recipient)

    return storm_after


def _weather_round(weather: xr.DataArray, centre: tuple[float, float], most_poleward: float) -> WeatherRound:
    return WeatherRound(
        fields=on_host(weather),
        names=tuple(map(str, weather["variable"].values)),
        windows=windows_for(centre, most_poleward, weather.lat.values, weather.lon.values),
    )


def _with_weather_swapped(ready: _PairReady, checked_first: bool) -> StormAfter:
    """How a storm's step is taken from weather that is partly its donor's."""
    round_each = {
        name: _weather_round(weather, ready.centres[name], _most_poleward(ready.centres))
        for name, weather in ready.weather.items()
    }

    def before_and_after(recipient: StormState, donor: StormState, swap: WeatherSwap):
        given = weather_given(round_each[recipient.name], round_each[donor.name], swap)
        return step_from(ready.model, as_the_model_takes_it(given, ready.weather[recipient.name]), recipient)

    if checked_first:
        step = next(iter(ready.steps.values()))
        _, after = before_and_after(step.state, step.state, ALL_WITHIN_REACH)
        _refuse_unless_unchanged(after, step, "its own weather")

    def storm_after(recipient: StormState, donor: StormState, swap: WeatherSwap) -> dict[str, float]:
        return storm_through_the_step(*before_and_after(recipient, donor, swap), recipient)

    return storm_after


def swapped_both_ways(
    model,
    network,
    pair: Sequence[StormState],
    swaps: Sequence[Swap] | Sequence[WeatherSwap],
    swapped: Callable[[_PairReady, bool], StormAfter] = _with_additions_swapped,
    checked_first: bool = False,
) -> list[dict]:
    """What each storm of a pair did in its own step, and with each swap from the other."""
    one, other = pair
    ready = _made_ready(model, network, pair)
    storm_after = swapped(ready, checked_first)
    named = {"pair": f"{one.name}--{other.name}"}
    rows = [
        {**named, "recipient": name, "donor": None, "swap": NOTHING_SWAPPED}
        | storm_through_the_step(step.before, step.after, step.state)
        for name, step in ready.steps.items()
    ]
    for recipient, donor in ((one, other), (other, one)):
        for swap in swaps:
            rows.append(
                {**named, "recipient": recipient.name, "donor": donor.name, "swap": swap.label}
                | storm_after(recipient, donor, swap)
            )
    return rows


def _set_called(name: str) -> tuple[Sequence, Callable[[_PairReady, bool], StormAfter]]:
    """A set's swaps, and how a storm's step is taken with one of them made."""
    if name in SWAP_SETS:
        return SWAP_SETS[name], _with_additions_swapped
    if name in WEATHER_SWAP_SETS:
        return WEATHER_SWAP_SETS[name], _with_weather_swapped
    raise ValueError(f"No set of swaps is called {name!r}. There are: {', '.join((*SWAP_SETS, *WEATHER_SWAP_SETS))}")


def _pairs_of_states(pairs: Sequence[Sequence[dict]]) -> list[tuple[StormState, StormState]]:
    return [(state_from(one), state_from(other)) for one, other in pairs]


def swap_between_storms(
    pairs: Sequence[Sequence[dict]], root: Path | str, swaps: str, after_storing: Callable[[], None] = _nothing_more
) -> int:
    """Make one set of swaps between the storms of each pair, both ways; returns how many pairs were new.

    The first pair is used to check that a storm given back what was its own is unchanged.
    """
    chosen, swapped = _set_called(swaps)
    pending = [pair for pair in _pairs_of_states(pairs) if not swap_path(root, pair, swaps).exists()]
    if not pending:
        return 0
    model = load_model()
    network = network_of(model)
    refuse_unless_as_expected(network)
    for number, pair in enumerate(pending):
        rows = swapped_both_ways(model, network, pair, chosen, swapped, checked_first=number == 0)
        path = swap_path(root, pair, swaps)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".unfinished")
        unfinished.write_text(json.dumps(rows))
        unfinished.replace(path)
        after_storing()
    return len(pending)


def gathered_swaps(pairs: Sequence[Sequence[dict]], root: Path | str, swaps: str) -> list[dict]:
    """Every stored result of one set of swaps between these pairs, one row for each step taken."""
    stored = [swap_path(root, pair, swaps) for pair in _pairs_of_states(pairs)]
    return [row for path in stored if path.exists() for row in json.loads(path.read_text())]
