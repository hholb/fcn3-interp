"""Show the real model a Sun other than the true one.

A Sun clock (``sun.py``) says where the model should think the Sun is. Most
clocks need only the time label on the input, which ``rollout.py`` sets. The
rest edit what the model computes from that label: ``sun_shown`` applies
whatever a run's clock needs, so every forecast under a clock goes through it.

PyTorch and Makani are imported inside the functions, so this module can be
imported where neither is installed.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

from fcn3_interp.experiment import Run
from fcn3_interp.model import network_of
from fcn3_interp.rollout import run_forecast
from fcn3_interp.sun import BlockwiseSun, SunClock, sun_as_seen


@contextmanager
def sun_field_seen_as(clock: SunClock) -> Iterator[None]:
    """Hand the model the Sun field this clock shows it.

    The model's wrapper computes the Sun through this function each step, so
    editing its result edits the field the model receives. Raises if the model
    never asked for the Sun, which would mean the edit silently did nothing.
    """
    import makani.models.model_package as wrapper

    compute = wrapper.cos_zenith_angle
    asked = []

    def edited(*args, **kwargs):
        asked.append(True)
        return sun_as_seen(clock, compute(*args, **kwargs))

    wrapper.cos_zenith_angle = edited
    try:
        yield
    finally:
        wrapper.cos_zenith_angle = compute
    if not asked:
        raise RuntimeError("The model did not compute the Sun through the edited function")


def what_blocks_are_shown(model, initial_state, run: Run):
    """The encoded Sun, terrain and noise that every block receives during one forecast."""
    captured = []
    watching = network_of(model).aux_encoder.register_forward_hook(
        lambda module, inputs, output: captured.append(output.detach().clone())
    )
    try:
        with sun_field_seen_as(run.clock):
            run_forecast(model, initial_state, run)
    finally:
        watching.remove()
    (shown,) = captured
    return shown


@contextmanager
def blocks_shown(model, shown, blocks: frozenset[int]) -> Iterator[None]:
    """Hand the chosen blocks ``shown`` in place of what the network encoded for this forecast.

    The network appends the same encoding to the input of every block, as its
    last channels. Terrain and noise are the same in both encodings, so only
    the Sun differs.
    """
    channels = shown.shape[-3]

    def shown_instead(block, inputs):
        (given,) = inputs
        replaced = given.clone()
        replaced[..., -channels:, :, :] = shown.reshape(replaced[..., -channels:, :, :].shape)
        return (replaced,)

    network = network_of(model)
    hooks = [network.blocks[block].register_forward_pre_hook(shown_instead) for block in sorted(blocks)]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def _sun_by_block(model, initial_state, run: Run, encodings: dict) -> Iterator[None]:
    """Apply a Sun that differs by block; other Sun clocks pass through untouched.

    ``encodings`` keeps what the blocks are shown under each other clock, so
    forecasts that differ only in which blocks are chosen share one extra pass.
    """
    if not isinstance(run.clock, BlockwiseSun):
        yield
        return
    if run.steps != 1:
        raise ValueError("A Sun that differs by block is defined for single steps only")
    elsewhere = replace(run, clock=run.clock.clock)
    key = (elsewhere.clock, elsewhere.member)
    if key not in encodings:
        encodings[key] = what_blocks_are_shown(model, initial_state, elsewhere)
    with blocks_shown(model, encodings[key], run.clock.blocks):
        yield


@contextmanager
def sun_shown(model, initial_state, run: Run, encodings: dict) -> Iterator[None]:
    """Everything the run's Sun clock needs done to the model while it forecasts.

    ``encodings`` is shared by the runs from one starting state; start each
    starting state with an empty one.
    """
    with sun_field_seen_as(run.clock), _sun_by_block(model, initial_state, run, encodings):
        yield
