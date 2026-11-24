# FourCastNet3 interpretability

Experiments on what NVIDIA's FourCastNet3 weather model has learned.

## Sun intervention

Does the model use the Sun as a heat source, as a clock, or not at all? We tell
the model the Sun is somewhere it is not and watch what the forecast does. The full plan, hypotheses and success criteria are in
[docs/sun-intervention.md](docs/sun-intervention.md).

### Run it

Forecasts run on Modal (one 80 GB GPU per day of start times); analysis runs locally.

Check the facts the experiment relies on, on the real model:

```bash
uv run modal run modal_app.py::check
```

Run an experiment (`smoke`, `one_step`, `nightless`, `block_swap`, `daily_cycle` or `season`):

```bash
uv run modal run modal_app.py::main --experiment smoke
```

Download its forecasts:

```bash
uv run modal volume get --force fcn3-sun-intervention-results smoke results/
```

Print what it found:

```bash
uv run python -m fcn3_interp.report smoke --results results
```

Runs are resumable: forecasts already stored are skipped.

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
| `modal_app.py` | Cloud entry points |

### Tests

```bash
uv run pytest
```

The tests run the whole pipeline on three toy models with known answers: one
heated by the Sun, one that reads the time from the Sun, and one that keeps its
own clock.
