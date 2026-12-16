# Continuing the Sun experiments

A guide for picking up the Sun intervention on FourCastNet3: what is known, how to run it on
ALCF, and how to add a new way of showing the model the Sun.

## What we know

The question was whether FourCastNet3 uses the Sun as a heat source, as a clock, or not at
all. We told the model the Sun was somewhere it was not and watched the forecast. The short
version is in [sun-report.html](sun-report.html); every experiment is recorded in
[sun-intervention-results.md](sun-intervention-results.md) (the page
[sun-intervention-results.html](sun-intervention-results.html) holds the same with figures); the
original plan and hypotheses are in [sun-intervention.md](sun-intervention.md).

- **Mostly a heat source.** Moving the Sun moves daytime heating over land with it (land
  responds about 11 times more than ocean). The response follows the daylight summed over the
  6-hour step more than the Sun at its start. Part of the daily cycle (about 0.4 of it for
  2 m temperature, more higher up and over the ocean) comes from the starting weather and
  stays put.
- **A small response in the dark** (7–16 % of the sunlit one) does not come from night-time
  Sun values. The model reads the Sun field across the whole globe.
- **Three of the ten blocks carry it.** Blocks 0 and 5 (whole-globe, spectral) and block 4
  (local). The first nonlinearity (a GELU) in each block turns the Sun's smooth day/night
  pattern into daylight. A few units act as readable switches (block 4 unit 1180, block 5
  unit 267); the dark response is spread over hundreds of units.
- **The single-step results hold** for another draw of the model's noise and on four other
  days. The night-less, block and unit results have not been repeated.

## Open directions

From the write-up's follow-up paths, plus probes the harness makes cheap:

| Idea | Why | Starting point |
|---|---|---|
| Repeat `nightless`, `block_swap` and the unit measurements on other days and noise | Only the single steps have been repeated | Copy `ONE_STEP_OTHER_DAYS` in `experiment.py` |
| `block_swap` with the night-less Sun | Do the whole-globe blocks also carry the far-side effect? | `BlockwiseSun(NightlessSun(...), blocks)` already works |
| Five-day rollouts (`daily_cycle`) | Which wins when the state and the Sun disagree for days? | Defined, never run; about 1 GPU-hour |
| Edit the Sun field by place: one hemisphere, land only, a dimmed or brightened Sun | Separate local heating from the globe-wide reading | See [Adding a new Sun](#adding-a-new-sun) |
| `season` | Deferred: the Sun's tilt cannot tell spring from autumn and doubles as a latitude cue | Defined; about 18 GPU-hours |

## Running it

Everything runs through [groundhog](https://github.com/Garden-AI/groundhog) from your laptop:
GPU work on Sophia (one 40 GB A100 per call), ERA5 fetching and reports on Crux (CPU), results
on Eagle. The README's [Sun intervention](../README.md#sun-intervention) and
[Running on ALCF](../README.md#running-on-alcf) sections have every command.

### Before your first run

1. **The Sophia endpoint.** `cluster_app.py`'s header uses ALCF's multi-user endpoint on Sophia,
   so there is nothing to start: each job runs as you and is charged to `ALCF_PROJECT`. ALCF
   labels it a test queue. If it stops accepting work, start a personal endpoint on a Sophia
   login node with `cluster/sophia-endpoint-template.yaml.j2` as its template (inside tmux; it
   dies with its terminal), put its UUID under `[tool.hog.sophia]`, and drop `config_key`, which
   only ALCF's template reads.
2. **The torch-harmonics wheel.** `cluster_app.py`'s header installs it from a path on Eagle
   under the original author's folder. Check you can read it, or build your own with
   `cluster/torch_harmonics_wheel.py` and change both paths in the header.
3. **Build the environment and fetch the weights** (`crux_environment`, `crux_fetch`), then
   `sophia_check`. The model build takes about 80 seconds; a step about 2 seconds.
4. **Check Eagle's space** with `myquota` on a login node. The project's 1 TB is shared, and was
   once filled by cached ERA5. The jobs now delete what they fetch.

### What a run looks like

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_sun_reference -- --experiment smoke
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_sun -- --experiment smoke
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_sun_report -- --experiments smoke
```

`sophia_sun` sends one call after another until every forecast is stored. Each call begins
forecasts for about 30 minutes and returns. These limits are why:

- **Calls stay short.** A call that dies loses only its own forecasts, and the harness checks
  that the next one fits in what is left of the current PBS job.
- **A stuck job ends itself.** A call that stores nothing for 12 minutes at first, or 10 after
  that (plus the experiment's longest forecast), exits so it does not hold a GPU. A stalled
  call is tried up to three times in all.
- **Wait about 10 minutes between harness runs.** A call sent while the previous PBS job is
  still alive runs inside it and gets what is left of its time limit.
- **Stop a run** with Ctrl-C, then `ssh sophia 'qselect -u $USER | xargs -r qdel'`. After
  cancelling from outside, change the function's `walltime` before running again: the
  cancelled task is still queued and would otherwise run alongside the new one.

### Where the data is

| What | Where |
|---|---|
| Forecasts made on ALCF | `/lus/eagle/projects/Garden-Ai/<user>/fcn3-results/<experiment>/` |
| Forecasts made on Modal so far (`one_step`, its two repeats, `nightless`, `block_swap`) | Modal volume `fcn3-sun-intervention-results` in the original author's workspace |
| Unit measurements (`inside_blocks.json`, `sun_units.json`, `unit_switches.json`, `unit_ranking.json`) | `results/` on the original author's laptop; ask for a copy |

**Do not pair new forecasts with the stored Modal ones.** H100 and A100 forecasts differ in the
last bits, and the stored Modal forecasts were made before the model decoded its pressure levels
in batches (one field moves by a rounding unit). Both show up in comparisons between runs.
Experiments with `paired_with="one_step"` (`nightless`, `block_swap`) compare against `one_step`,
so rerun `one_step` first on the machine you will use (about 1 GPU-hour on Sophia).

## How the code fits together

```
experiment.py   which forecasts: starts × Sun clocks × members, steps, grid thinning
sun.py          what a Sun clock means: the time the Sun is computed for, and any edit to its field
rollout.py      steps the model forward, setting the time label the clock asks for
sun_edits.py    edits inside the real model: the Sun field, or what chosen blocks are shown
sun_jobs.py     fetch / forecast / check / report, given an experiment name and a results folder
cluster_app.py  groundhog functions (run on ALCF) and harnesses (run on your laptop)
report.py ...   analysis: daily_cycle, response, night, blocks, headline
```

Jobs know nothing about the service that runs them. `cluster_app.py` sends the package as a
compressed archive with each call; a call's whole command, this script included, must stay under 128 KB, which the
harnesses check before sending. Its harnesses run on your laptop without the
package's dependencies, so they must not import `fcn3_interp`.

## Adding a new Sun

Say you want to dim the Sun: the model sees the true Sun field multiplied by a factor. Five
steps.

**1. Describe it in `sun.py`.** Clocks are frozen dataclasses in one union, and each function
that reads a clock matches on it:

```python
@dataclass(frozen=True)
class DimmedSun:
    """The true Sun, with its field multiplied by ``percent`` / 100."""

    percent: int


SunClock = ShiftedSun | FrozenSun | NightlessSun | BlockwiseSun | DimmedSun
```

Then add a case to each function that needs one:

- `sun_time`: `case DimmedSun(): return valid_time` (the Sun is where it truly is).
- `sun_as_seen`: `case DimmedSun(percent=p): return cos_zenith_field * p / 100`. This also
  scales the field's negative night-time values, which the model reads (see What we know). To
  dim only daylight, scale the positive part: `np.where(field > 0, field * p / 100, field)`.
- `clock_label`: `case DimmedSun(percent=p): return f"dimmed{p}"`. Labels name the folders
  forecasts are stored in.
- `parse_clock`: turn `"dimmed50"` back into `DimmedSun(50)`. The analysis reads clocks back
  from stored labels.

`tests/test_sun.py` already checks that every clock's label parses back to the same clock; add
yours to its list. Import the new class there and in `experiment.py`.

A time-only change (the Sun at another moment) needs only `sun_time`. `rollout.py` sets the
model's time label to match. A change to the field goes in `sun_as_seen`. It receives only the
field. For an edit that depends on place (one hemisphere, land only), widen it to take latitude
and longitude: `sun_edits.sun_field_seen_as` wraps Makani's
`cos_zenith_angle(time, lon_grid, lat_grid)`, so those grids are in `args` there.

**2. Make it an experiment in `experiment.py`** and add it to `_EXPERIMENTS`:

```python
DIMMED = Experiment(
    name="dimmed",
    starts=_HOURLY_STARTS,
    clocks=(TRUE_SUN, *(DimmedSun(percent) for percent in (75, 50, 25))),
    members=1,
    steps=1,
    thinning=4,
)
```

Single steps from the 96 hourly starts are the workhorse: they trace the whole daily cycle
without a rollout's drift, and cost about 1 GPU-hour for 9 clocks. Include `TRUE_SUN` so every
comparison has a control from the same noise. It must be `TRUE_SUN` itself, not an equivalent
such as `DimmedSun(100)`: every analysis finds the control by its label, `"true"`. Set
`paired_with="one_step"` instead only if that control is already stored on the same kind of GPU.

**3. Run `uv run pytest`**, then try it with a few starts on Sophia: copy the experiment with
`starts=_HOURLY_STARTS[:2]` under another name, and run `crux_sun_reference`, `sophia_sun` and
`crux_sun_report` on it.

**4. Analyse it.** `report.report` picks block swaps and night-less experiments by the kind of
their clocks, and sends every other single-step experiment to `one_step_report`. That report
assumes the Sun was moved in time: it compares each clock with `"true"` and relates the change to
how far the Sun moved, so for a dimmed Sun it would run but print numbers that do not apply. A new
kind of Sun needs its own function, in a new module or in `response.py` for one-step responses by
surface and daylight, and a branch for it in `report.report` before the single-step line. Load the
forecasts with `storage.load_experiment(root, experiment, ["t2m"])`; they come back with a
`clock` dimension indexed by label.

**5. Write it up** in `sun-intervention-results.md`. To put its numbers in a page, extend
`page_data.py`.

## Known issues

Found in review and not fixed yet:

- **The block check is not retried.** `sophia_sun_blocks_check` sends one call. If it is cut
  off or the GPU is not ready, run it again.
- **The unit measurements fetch some ERA5 starts twice in a call**, costing a minute or two each.
  Results are unaffected.
- **Storing a result renames a finished folder into place.** This has run on local disk but not on
  a Modal Volume. If saves fail on Modal with a rename error, that is the cause.

## Things that bite

- The model runs in bfloat16 under autocast. Cast anything read from a hook to float32 before
  `.numpy()`.
- Recording activations is tight on a 40 GB A100: about 20 GB is free beyond the model. Record
  only the layers you need, and free tensors between starts.
- `ranking` is the slowest unit measurement. If it outruns its job's two-hour walltime, run it on
  fewer starts with `--starts-every 12` (or larger).
- The noise seed depends only on the member and `noise_sample`, so every clock in an experiment
  sees the same noise. Keep it that way; comparisons between clocks depend on it.
