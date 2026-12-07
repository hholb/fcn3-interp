"""The signal study's work on a machine that has ERA5 or the model: draw, record, gather.

Each job takes storm-states as plain records and a folder to keep results in,
and skips what is already there, so it can be run again after an interruption.
"""

from collections.abc import Callable, Sequence
import json
from pathlib import Path

import numpy as np
import pandas as pd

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
from fcn3_interp.storms import PA_PER_HPA, Fix, grid_inside, km_between, nearest_low, surroundings
from fcn3_interp.swapping import (
    OwnStep,
    own_step,
    refuse_unless_as_expected,
    swapped_step,
    windows_on_the_models_grid,
)
from fcn3_interp.swaps import NOTHING_SWAPPED, OWN, SWAP_SETS, Swap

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
}


def _centre_and_surroundings(fields, near: Fix, within_km: float) -> tuple[Fix, float]:
    """A storm's centre in a pressure field, and the pressure of its surroundings, in hPa."""
    pressure = fields.sel(variable="msl").values / PA_PER_HPA
    lats, lons = fields.lat.values, fields.lon.values
    centre = nearest_low(pressure, lats, lons, near, within_km)
    return centre, surroundings(pressure, lats, lons, centre)


def storm_through_the_step(before, after, state: StormState) -> dict[str, float]:
    """The storm at the start, and what the model's own storm did in the step.

    ``before`` and ``after`` are sea level pressure round the storm, (variable, lat, lon).

    At the start: its depth below its surroundings, and how far its centre is
    from the reference track's position. In the step: how much it deepened,
    how the pressure of its surroundings changed, and how far it moved. All
    are missing where no storm centre is found before or after the step.
    """
    reach = SEARCH_KM[state.population]
    start, round_before = _centre_and_surroundings(before, Fix(state.lat, state.lon, np.nan), reach)
    end, round_after = _centre_and_surroundings(after, start, reach)
    if not (start.centred and end.centred):
        return dict(_NO_STORM)
    east, north = moved_km(start.lat, start.lon, end.lat, end.lon)
    depth_before, depth_after = round_before - start.pressure, round_after - end.pressure
    return {
        "depth_hpa": depth_before,
        "centre_from_track_km": float(km_between(state.lat, state.lon, start.lat, start.lon)),
        "model_deepening_hpa": depth_after - depth_before,
        "model_surroundings_change_hpa": round_after - round_before,
        "model_east_km": float(east),
        "model_north_km": float(north),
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


def _refuse_unless_its_own_additions_change_nothing(model, network, weather, step: OwnStep) -> None:
    after = swapped_step(model, network, weather, step, step, OWN)
    largest = float(np.abs(after.values - step.after.values).max())
    if largest > SAME_WITHIN_PA:
        raise RuntimeError(
            f"Giving {step.state.name} back what its own blocks added changed its sea level pressure by up to "
            f"{largest:.1f} Pa. The swap does not put additions back where they came from, so its results would mean nothing."
        )


def _own_steps(model, network, weather: dict, pair: Sequence[StormState]) -> dict[str, OwnStep]:
    """Each storm's step as it is, with windows of one size so that their additions line up."""
    centres = {
        state.name: lowest_pressure_near(pressure_round_the_storm(weather[state.name], state), state) for state in pair
    }
    most_poleward = max(abs(lat) for lat, _ in centres.values())
    return {
        state.name: own_step(
            model,
            network,
            weather[state.name],
            state,
            windows_on_the_models_grid(centres[state.name], most_poleward),
        )
        for state in pair
    }


def swapped_both_ways(
    model, network, pair: Sequence[StormState], swaps: Sequence[Swap], checked_first: bool = False
) -> list[dict]:
    """What each storm of a pair did in its own step, and with each swap from the other."""
    one, other = pair
    weather = {state.name: starting_state(model, state.time) for state in pair}
    steps = _own_steps(model, network, weather, pair)
    if checked_first:
        _refuse_unless_its_own_additions_change_nothing(model, network, weather[one.name], steps[one.name])
    named = {"pair": f"{one.name}--{other.name}"}
    rows = [
        {**named, "recipient": name, "donor": None, "swap": NOTHING_SWAPPED}
        | storm_through_the_step(step.before, step.after, step.state)
        for name, step in steps.items()
    ]
    for recipient, donor in ((one, other), (other, one)):
        took, gave = steps[recipient.name], steps[donor.name]
        for swap in swaps:
            after = swapped_step(model, network, weather[recipient.name], took, gave, swap)
            rows.append(
                {**named, "recipient": recipient.name, "donor": donor.name, "swap": swap.label}
                | storm_through_the_step(took.before, after, recipient)
            )
    return rows


def _swaps_called(name: str) -> tuple[Swap, ...]:
    if name not in SWAP_SETS:
        raise ValueError(f"No set of swaps is called {name!r}. There are: {', '.join(SWAP_SETS)}")
    return SWAP_SETS[name]


def _pairs_of_states(pairs: Sequence[Sequence[dict]]) -> list[tuple[StormState, StormState]]:
    return [(state_from(one), state_from(other)) for one, other in pairs]


def swap_between_storms(
    pairs: Sequence[Sequence[dict]], root: Path | str, swaps: str, after_storing: Callable[[], None] = _nothing_more
) -> int:
    """Make one set of swaps between the storms of each pair, both ways; returns how many pairs were new.

    The first pair is used to check that a storm given back its own additions is unchanged.
    """
    chosen = _swaps_called(swaps)
    pending = [pair for pair in _pairs_of_states(pairs) if not swap_path(root, pair, swaps).exists()]
    if not pending:
        return 0
    model = load_model()
    network = network_of(model)
    refuse_unless_as_expected(network)
    for number, pair in enumerate(pending):
        rows = swapped_both_ways(model, network, pair, chosen, checked_first=number == 0)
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
