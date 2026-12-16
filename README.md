# FourCastNet3 interpretability

Experiments on what NVIDIA's FourCastNet3 weather model has learned.

To take part, read [CONTRIBUTING.md](CONTRIBUTING.md). The code is under the [MIT license](LICENSE).
Results from earlier runs are in `data/` and, for Garden-Ai members, on Eagle (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Sun intervention

Does the model use the Sun as a heat source, as a clock, or not at all? We tell
the model the Sun is somewhere it is not and watch what the forecast does. The full plan, hypotheses and success criteria are in
[docs/sun-intervention.md](docs/sun-intervention.md).

### Run it

Forecasts run on ALCF: GPU work on Sophia, fetching ERA5 and reporting on Crux, results on Eagle.
Set up the environment first (see [Running on ALCF](#running-on-alcf)).
Handing a colleague the work? Start with [docs/sun-handoff.md](docs/sun-handoff.md).

Store the ERA5 an experiment is compared against (`smoke`, `one_step`, `nightless`, `block_swap`, `daily_cycle`, `season`, ...):

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_sun_reference -- --experiment smoke
```

Run its forecasts. The harness sends one call after another (each about 30 minutes of GPU work)
until every forecast is on Eagle, pausing for a fresh job before a call that could outrun the current
job's time limit. Forecasts already stored are skipped, so run it again after an interruption:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_sun -- --experiment smoke
```

Print what it found, or compare repeats' headline numbers:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_sun_report -- --experiments smoke
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_sun_report -- --experiments one_step,one_step_other_noise,one_step_other_days
```

Before `block_swap`, check that handing chosen blocks a moved Sun works on one forecast:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_sun_blocks_check
```

The measurements inside the blocks that carry the Sun write JSON under `results/`, in this order
(`switches` reads what `units` wrote):

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_sun_units -- --measurement inside
```

Leave about 10 minutes between Sophia harness runs: a call sent sooner joins the previous PBS job and
inherits what is left of its time limit.

The same jobs still run on Modal (`uv run modal run modal_app.py::main --experiment smoke`, and
`::check`, `::check_blocks`, `::inside`, `::units`, `::switches`, `::ranking`), with results on the
`fcn3-sun-intervention-results` volume. Forecasts from Modal's H100s and Sophia's A100s are not
bit-comparable, so keep both sides of a paired experiment on one machine. The Modal forecasts
stored so far were also made before the model decoded its pressure levels in batches (which moves
one field by a rounding unit), so rerun `one_step` before pairing anything new with it, on Modal too.

To refresh the pages or run the analysis locally, copy an experiment's results from Eagle into `results/`:

```bash
rsync -a sophia:/lus/eagle/projects/Garden-Ai/<user>/fcn3-results/smoke results/
```

```bash
uv run python -m fcn3_interp.report smoke --results results
```

The report to share is [docs/sun-report.html](docs/sun-report.html): what we did and what we found, with figures.
The full record of every experiment is [docs/sun-intervention-results.html](docs/sun-intervention-results.html).
Both are single files that open straight from disk. Refresh the numbers embedded in either after a new run
by naming it as the page:

```bash
uv run python -m fcn3_interp.page_data one_step --results results --page docs/sun-intervention-results.html
```

### Experiments

| Name | Sun clocks | Starts × members | Length | Kept grid |
|---|---|---|---|---|
| `smoke` | true, +6 h, +24 h | 2 × 1 | 1 step | 1° |
| `one_step` | true, ±1, ±3, ±6, +12, +24 h | 96 × 1 | 1 step | 1° |
| `one_step_other_noise` | as `one_step`, with another draw of the model's noise | 96 × 1 | 1 step | 1° |
| `one_step_other_days` | as `one_step`, on four days in 2021 | 96 × 1 | 1 step | 1° |
| `nightless` | true, ±1, ±3 h, each with no Sun information at night | 96 × 1 | 1 step | 1° |
| `block_swap` | +3 h given to chosen blocks of the model, 23 choices | 96 × 1 | 1 step | 1° |
| `daily_cycle` | true, +3, 6, 9, 12, 24 h | 8 × 4 | 5 days | 1° |
| `season` | true, +30, 91, 182 days | 4 × 8 | 60 days | 1° |

### Code

| Module | What it does |
|---|---|
| `fcn3_interp/sun.py` | Solar geometry and Sun clocks |
| `fcn3_interp/sun_edits.py` | Shows the real model the Sun a clock describes |
| `fcn3_interp/sun_jobs.py` | Fetch, forecast, check and report jobs; called by `cluster_app.py` and `modal_app.py` |
| `fcn3_interp/sun_unit_jobs.py` | Measurements inside the blocks that carry the Sun |
| `fcn3_interp/experiment.py` | Which forecasts make up each experiment |
| `fcn3_interp/rollout.py` | Rolls a forecast forward under a Sun clock |
| `fcn3_interp/storage.py` | Forecast and reference data on disk |
| `fcn3_interp/daily_cycle.py` | Phase and amplitude of the daily cycle |
| `fcn3_interp/response.py` | One-step response by surface type, height and daylight |
| `fcn3_interp/night.py` | What moves the forecast where no sunlight falls |
| `fcn3_interp/blocks.py` | Which of the model's blocks carry the Sun's effect |
| `fcn3_interp/inside.py` | What a block computes with the Sun |
| `fcn3_interp/headline.py` | The few numbers that summarise an experiment, for comparing repeats |
| `fcn3_interp/report.py` | Prints an experiment's results |
| `fcn3_interp/page_data.py` | Writes an experiment's numbers into the results page |
| `cluster_app.py` | ALCF entry points (`*_sun*` harnesses) |
| `modal_app.py` | Modal entry points |

### Tests

```bash
uv run pytest
```

The tests run the whole pipeline on three toy models with known answers: one
heated by the Sun, one that reads the time from the Sun, and one that keeps its
own clock.

## Storm deepening

Does the model deepen a storm when ERA5 does? This is the check that comes before any
intervention on storms, for tropical storms and for winter storms outside the tropics. The
plan, the cases and the bar are in [docs/storm-deepening.md](docs/storm-deepening.md).

Draw the tropical cases from an IBTrACS v04r01 list file (already drawn into `cases/tropical.json`):

```bash
uv run python -m fcn3_interp.best_track ibtracs.since1980.list.v04r01.csv --seasons 2023 2024
```

Draw the winter cases from ERA5 (CPU only):

```bash
uv run modal run modal_app.py::winter
```

Store ERA5's own storms (CPU only), then see whether ERA5 separates the cases:

```bash
uv run modal run modal_app.py::storms_observed --cases cases/tropical.json
```

```bash
uv run modal volume get --force fcn3-sun-intervention-results storm_check results/
```

```bash
uv run python -m fcn3_interp.storm_check cases/tropical.json --results results
```

Forecast the storms (GPU), first one case of each kind as a smoke run, then all of them:

```bash
uv run modal run modal_app.py::storms --cases cases/tropical.json --limit 1 --members 2
```

```bash
uv run modal run modal_app.py::storms --cases cases/tropical.json
```

Single steps from inside each window, for the first 12 cases of each kind:

```bash
uv run modal run modal_app.py::storm_steps --cases cases/tropical.json
```

| Module | What it does |
|---|---|
| `fcn3_interp/storms.py` | Follows a storm through sea level pressure and measures its deepening |
| `fcn3_interp/cases.py` | The storms a check runs on, and how steady storms are matched to deepening ones |
| `fcn3_interp/best_track.py` | Draws tropical cases from IBTrACS best track |
| `fcn3_interp/lows.py` | Finds winter storms in ERA5 pressure and draws the explosive ones |
| `fcn3_interp/storm_check.py` | Runs, stores and judges the check |

The tests run the whole check on a toy model whose storm deepens only when its surroundings favour it.

## Running on ALCF

The model also runs on ALCF's Sophia (40 GB A100s) through [groundhog](https://github.com/Garden-AI/groundhog),
with CPU-only steps on Crux. Both keep their environment and the model's weights on Eagle. ERA5 fetched there is thrown away
after use: kept, it takes about half a gigabyte for every start time, and Eagle's space is shared
by the whole project.

| File | What it does |
|---|---|
| `cluster_probe.py` | Reports what a compute node can reach: network, storage, GPUs |
| `cluster_app.py` | The model's environment and its jobs: fetch on Crux, model check, Sun and storm forecasts on Sophia |
| `fcn3_interp/storm_jobs.py` | The storm check's fetch, forecast and report steps; shared with `modal_app.py` |
| `cluster/torch_harmonics_wheel.py` | Compiles torch-harmonics for Sophia in a CPU-only Modal job |
| `cluster/sophia-endpoint-template.yaml.j2` | Job template for a personal Globus Compute endpoint on Sophia, if ALCF's is unavailable |
| `fcn3_interp/model.py` | Loads, feeds and measures the real model; shared with `modal_app.py` |

Both clusters use ALCF's Globus Compute endpoints, so there is nothing to start. Each job runs as
whoever sent it. ALCF labels the Sophia one a test queue; if it goes away, start a personal endpoint on a
Sophia login node with the template above and put its UUID under `[tool.hog.sophia]` in
`cluster_app.py`'s header. Set `ALCF_PROJECT` to the allocation to charge (`Garden-Ai`), and
`GROUNDHOG_NO_BOOTSTRAP=1` so groundhog does not try to build the Linux-only environment on your laptop.

Build the environment once, in a CPU job on Crux (Sophia then finds it on Eagle):

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_environment
```

Download the weights to Eagle and time one ERA5 fetch, also on Crux (fetched ERA5 is not kept):

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_fetch
```

Check the model on one Sophia GPU:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_check
```

The storm check runs there too. ERA5 around each storm, and the winter cases, come from Crux:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_winter -- --out cases/winter.json
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_observed -- --cases cases/tropical.json
```

Forecasts and single steps come from Sophia, about 8 GPU-hours for both populations. One script runs
them one job after another and stops at the first failure; run it again to pick up where it left off:

```bash
ALCF_PROJECT=Garden-Ai cluster/storm_check_on_sophia.sh
```

A job that stores nothing for 10 minutes (20 for its first result) ends itself, so a hung job does not
hold its GPU. To stop a run by hand, stop the script and cancel the job:

```bash
pkill -f storm_check_on_sophia.sh
```

```bash
ssh sophia 'qselect -u $USER | xargs -r qdel'
```

The verdict is read from what is stored on Eagle, on Crux:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_report -- --cases cases/tropical.json
```

### Storm signals

A briefing for readers new to the subject is [docs/storm-signals-briefing.html](docs/storm-signals-briefing.html).
The study planned in [docs/storm-signals.md](docs/storm-signals.md) asks what the model carries inside it
that foretells where a storm goes and how it deepens. It records one step of the model from many storms
at many times, then asks how well each outcome can be read from each block.

| File | What it does |
|---|---|
| `fcn3_interp/storm_states.py` | Draws storm-states: a storm at one time, with what it went on to do |
| `fcn3_interp/regions.py` | Averages a field over rings and quarters round a storm, out to 2,500 km, and samples points over its core |
| `fcn3_interp/recording.py` | Records each block's output round a storm during one step, with the starting weather and the forecast in the same places |
| `fcn3_interp/signal_jobs.py` | The jobs: draw winter storm-states, record, gather |
| `fcn3_interp/predictors.py` | The measures forecasters already use, worked out from the starting weather |
| `fcn3_interp/readout.py` | Fits a reading of an outcome, as a weighted sum or one that may bend, and scores it on other storms |
| `fcn3_interp/signal_report.py` | Skill by block, against the known measures, the starting weather and the model's own forecast: its storm and its weather |
| `fcn3_interp/steering.py` | Estimates of the wind that carries a storm along, by distance from the storm and by layer |
| `fcn3_interp/steering_report.py` | Scores those estimates against real storms' motion, beside the usual estimate, past motion and the model's own storm |
| `fcn3_interp/swaps.py` | Chooses pairs of storms to swap between, the sets of swaps to make, and where on the model's grid |
| `fcn3_interp/swapping.py` | Takes a step while chosen blocks add what they added for another storm |
| `fcn3_interp/swap_report.py` | How far each storm followed the storm its blocks' additions came from |

Draw the storm-states. Tropical ones come from the IBTrACS best-track record, on your own machine; winter
ones from ERA5, on Crux:

```bash
uv run python -m fcn3_interp.storm_states results/best_track/ibtracs.since1980.list.v04r01.csv --count 500
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_winter_states
```

Store what ERA5's own storms went on to do, on Crux, for each population. Without it the report
has no ERA5 outcomes for that population, and says so:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_observe -- --states cases/tropical-states.json
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_observe -- --states cases/winter-states.json
```

Record them on Sophia, then gather each population's recordings into one file on Eagle:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_record -- --states cases/tropical-states.json
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_gather -- --states cases/tropical-states.json --population tropical
```

A recording takes 2.3 MB and a gathered file of 450 storm-states about 1 GB; scoring one takes about ten minutes.
Copy the gathered file into `results/storm_signals/` and score it:

```bash
uv run python -m fcn3_interp.signal_report results/storm_signals/tropical.npz cases/tropical-states.json
```

To see whether the wind near a storm tells its motion better than the wind forecasters usually take, score the same file (about a minute):

```bash
uv run python -m fcn3_interp.steering_report results/storm_signals/tropical.npz cases/tropical-states.json
```

To test whether a block does the work of deepening a storm, swap what blocks add between paired storms.
Choose the pairs from a population's gathered recordings, swap on Sophia, bring the results back and score them:

```bash
uv run python -m fcn3_interp.swaps results/storm_signals/tropical.npz cases/tropical-states.json --count 60
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_swap -- --pairs cases/tropical-swaps.json
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_swaps -- --pairs cases/tropical-swaps.json
```

```bash
uv run python -m fcn3_interp.swap_report results/storm_signals/tropical-swaps-each-group.json
```

Those commands make the first set of swaps, `each-group`: each group of blocks in turn.
A second set, `blocks-0-and-5-apart`, takes apart the two blocks that see the whole globe.
It swaps each alone, only the broad or only the fine part of what blocks add, and additions taken well away from the donor's storm.
Name the set to run it; each set's results are kept apart:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_swap -- --pairs cases/tropical-swaps.json --swaps blocks-0-and-5-apart
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_swaps -- --pairs cases/tropical-swaps.json --swaps blocks-0-and-5-apart
```

A third set, `block-5-fine-part`, narrows to the fine part of what block 5 adds, near the storm's centre and away from it.
It is also run on the same storms paired again at random, so that a storm's own deepening says nothing of its donor's:

```bash
uv run python -m fcn3_interp.swaps --again cases/tropical-swaps.json
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py sophia_swap -- --pairs cases/tropical-swaps-paired-again.json --swaps block-5-fine-part
```

A fourth set, `motion-narrowed`, asks where a storm's motion is set: by which of blocks 1 to 4, at the storm or round it, and how much of what block 9 writes is the donor's own.
It runs on the first pairs:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py sophia_swap -- --pairs cases/tropical-swaps.json --swaps motion-narrowed
```

A fifth set, `weather-round-the-storm`, swaps the starting weather itself between partners and not what the blocks add.
It asks which weather a storm's motion is worked out from: what is at the storm, what is round it, and round it one kind of weather at a time (winds low, middle and high; pressure and heights; temperature; moisture).
It runs on the first pairs, and its results are fetched and scored like the others':

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=<project> hog run cluster_app.py sophia_swap -- --pairs cases/tropical-swaps.json --swaps weather-round-the-storm
```

Give the report both of the first two sets' results together.
A storm that loses what its own blocks add moves toward a donor chosen for being unlike it, whatever it is given.
So the report also lists what each swap does beyond the same blocks' additions taken away from the donor's storm, and some of those are in the other set:

```bash
uv run python -m fcn3_interp.swap_report results/storm_signals/tropical-swaps-each-group.json results/storm_signals/tropical-swaps-blocks-0-and-5-apart.json
```

The Sun experiments have not been ported; they still run from `modal_app.py`.
