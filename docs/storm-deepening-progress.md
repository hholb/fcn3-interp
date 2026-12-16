# Storm deepening in FourCastNet3: progress to 3 December 2026

This is a record of what has been done on the storm-deepening study, what it
has found so far, and how it was run. The plan it follows is
[storm-deepening.md](storm-deepening.md).

## Where things stand

- The check that decides whether the study is worth doing is built, tested,
  and has run in full on ALCF. Both kinds of storm pass it.
- ERA5, the data FourCastNet3 was trained to reproduce, does separate storms
  that deepen from storms that do not. That was the condition for using any
  GPU time on the tropical half.
- FourCastNet3 has forecast four tropical storms as a trial. Four storms say
  nothing about the question; they show that the pipeline works.
- The full set of 96 storms has been forecast on Sophia. FourCastNet3
  deepens the storms ERA5 deepens, and its single steps follow ERA5's
  6-hour change (r = 0.64 tropical, 0.95 winter).

## 1. The question, and how it changed

The starting question was how a weather model anticipates the rapid
intensification of tropical cyclones: a gain of 30 kt or more in wind in 24
hours. Two things changed it.

**The model is fixed.** An early recommendation was to switch to a model built
for cyclones. The project is about FourCastNet3, so the experiment changed
instead. The plan for the other model is parked in
[cyclone-intensification.md](cyclone-intensification.md).

**FourCastNet3 cannot show rapid intensification.** It is trained on ERA5, on
a quarter-degree grid, and ERA5 holds tropical cyclones far too shallow.
Hurricane Milton reached 908 hPa in the best-track record and 993 hPa in
ERA5. A model cannot be studied for a behaviour its training data does not
contain. So the study asks two narrower questions that ERA5 can support:

| Question | What is measured | Why it is there |
|---|---|---|
| Tropical storm deepening at ERA5 scale | The fall in central pressure, over the 24 hours in which the real storm intensified rapidly | Nearest to the original question. It is about the broad storm and its surroundings, not the inner core, and must not be called rapid intensification. |
| Explosive winter storms | The fall in central pressure of mid-latitude lows that deepen by the classical "bomb" rate | These storms are a thousand kilometres across, ERA5 holds them at close to their real depth, and the model has a fair chance of showing them. |

## 2. What was built

All of it is in `src/fcn3_interp/`, with the real-model and cluster code kept
at the edges.

| Part | File | What it does |
|---|---|---|
| Cases | `cases.py`, `best_track.py`, `lows.py` | Draws the storms by rule, never by hand. Tropical cases come from the IBTrACS best-track record; winter cases from following every low in ERA5. Each deepening storm is paired with a steady one from the same region, of similar latitude and strength. |
| Following a storm | `storms.py` | Finds a storm's centre in a pressure field at each time, and measures how far its central pressure falls. |
| The check | `storm_check.py` | Scores forecasts against ERA5 and prints a verdict against the bar agreed in the plan. |
| The jobs | `storm_jobs.py` | Fetching ERA5, forecasting, and reporting, written so that Modal and ALCF run the same code. |
| The model | `model.py` | Loads FourCastNet3 and measures it; shared by `modal_app.py` and `cluster_app.py`. |

The case files are `cases/tropical.json` (24 deepening and 24 steady storms
from the 2023 and 2024 seasons) and `cases/winter.json` (24 and 24 from three
winters). There are 92 local tests, 17 of them for this study, run on a toy
storm so that nothing needs a GPU.

Every forecast starts 24 hours before the storm's 24-hour window opens, so
the model has to produce the deepening itself.

## 3. Where it runs

The work moved from Modal to ALCF, using
[groundhog](https://github.com/Garden-AI/groundhog) so that jobs are still
started from a laptop with one command.

| Machine | Used for |
|---|---|
| Crux (CPU only) | Building the software environment, downloading weights and ERA5, drawing the winter cases, scoring |
| Sophia (40 GB A100 GPUs) | Running the model |
| Eagle (shared storage) | The environment, downloads and all results, at `/lus/eagle/projects/Garden-Ai/hholb` |

What it took to get there:

- **The model did not fit a 40 GB GPU as shipped.** It needed 49.0 GB, all of
  it in the one part that turns the model's internal state back into the 13
  pressure levels at once. Decoding four levels at a time brought the peak to
  19.2 GB. Of nine fields compared, eight were identical bit for bit and the
  ninth differed by 0.00003 K.
- **Sophia has no shared Globus Compute endpoint**, so jobs go through one
  run from a Sophia login node, with its job template kept in
  `cluster/sophia-endpoint-template.yaml.j2`. Crux uses ALCF's own.
- **One package had to be compiled elsewhere.** Crux's compiler is too old
  for torch-harmonics, so it is built by a CPU-only Modal job
  (`cluster/torch_harmonics_wheel.py`) and installed from Eagle.
- **The environment is built once, without a GPU**, by a Crux job, and Sophia
  finds it on Eagle.

Measured on one Sophia A100: 2.06 seconds a step (1.03 on Modal's H100), a
19.2 GB peak, and identical results from identical seeds. Forecasts differ
slightly between the two kinds of GPU, so any comparison must keep both sides
on one machine.

## 4. Results so far

### ERA5 itself (no GPU)

Before asking whether the model deepens these storms, the check asks whether
ERA5 does. Separation is the chance that a deepening storm shows a larger
fall than a steady one: 0.5 is a coin toss and 1.0 is perfect. The bar was
0.75.

| | Tropical storms | Winter storms |
|---|---|---|
| Storms found in ERA5 | 46 of 48 | 43 of 48 |
| Separation of deepening from steady | 0.90 | 1.00 |
| Median 24-hour fall, deepening storms | 7.5 hPa | 26.8 hPa |

- **The tropical half passes**, so it goes on to the model.
- **The winter figure of 1.00 is not a finding.** Those storms were chosen
  from ERA5, so ERA5 separates them by construction. It confirms only that
  the case finder and the follower agree.
- **The sizes are the point.** ERA5's winter storms fall about 27 hPa in a
  day, close to the real thing. Its tropical storms fall 7.5 hPa, a small
  part of what the real storms did.
- **A caution on the tropical cases.** The steady storms start out weaker
  than the deepening ones, so some of the separation may be strength rather
  than deepening. This has not been broken down yet.

### Four trial forecasts

Two members each, on Sophia. A positive number is a fall in central pressure
over the window.

| Storm | Kind | ERA5 | FourCastNet3 | Model's centre from ERA5's |
|---|---|---|---|---|
| Milton 2024 | deepening | +5.8 hPa | +8.7 hPa | 132 km |
| Otis 2023 | deepening | +6.2 hPa | +1.8 hPa | 73 km |
| Ernesto 2024 | steady | +11.1 hPa | +15.4 hPa | 51 km |
| Pilar 2023 | steady | −3.1 hPa | −1.3 hPa | 58 km |

All four were followed and none was set aside for being in the wrong place.
Nothing more should be read into four storms. Ernesto is worth noting all the
same: its wind was steady in the best-track record, yet ERA5 deepens it by
more than it deepens Milton.

### The full check: both kinds of storm pass

All 96 storms were forecast with 8 members, and single steps taken from the
true state, finishing on 3 December 2026 at 01:07 UTC. A positive number is
a fall in central pressure.

| | Tropical | Winter | Bar |
|---|---|---|---|
| Deepening and steady cases with a storm centre in ERA5 | 24 and 22 | 20 and 23 | |
| ERA5 separates deepening from steady | 0.90 | 1.00 | 0.75 |
| FourCastNet3 separates them | 0.82 | 1.00 | 0.75 |
| Median fall in deepening cases, model against ERA5 | 7.2 against 7.5 hPa | 25.8 against 29.2 hPa | half of ERA5's |
| Single steps follow ERA5's 6-hour change | r = 0.64 over 93 steps | r = 0.95 over 90 steps | 0.5 |
| Cases set aside, storm lost or misplaced | 1 | 6 | |

The model shows the behaviour in both populations, and one step from the
true state follows what ERA5 did, which is what the signal study's design
rests on. The tropical result is the weaker of the two, and individual
storms are still missed: the model fills Otis 2023 (-2.4 hPa against ERA5's
+6.2) and gives Kong-rey 2024 a third of its fall (12.8 against 34.2 hPa).
The per-storm lines are in `results/storm_check/tropical-verdict.txt` and
`winter-verdict.txt`.

## 5. Problems found along the way

| Problem | How it showed | What was done |
|---|---|---|
| The follower lost most winter storms | It found 16 of 48 in the very fields they were drawn from | It took the lowest pressure in reach, which for a young low is on the slope toward a deeper neighbour. It now takes the nearest pressure minimum, and finds 43. A test covers this. |
| One winter held too few explosive storms | 9, against the 24 planned | Three winters are pooled. The rule did not change. |
| The model took 48 minutes to load on Sophia | The first trial job spent that long before its first forecast | Memory pooling was blamed at first and switched off, but it happened again without it: at 18:19 UTC on 2 December a call stored nothing for 15 minutes, where a normal one stores its first forecast within 2 to 8. The cause is not known. A call that stalls is now ended after 12 minutes, reports where it was stuck, and is sent again. |
| Jobs were cut off at 50 minutes | Two jobs ended at 50 minutes with their work unfinished | The endpoint ends work that has not returned in that time. Each piece of work is now about half an hour. |
| The project's disk filled up | On 2 December both runs stopped with "Disk quota exceeded": the project was at 1.1 TB of its 1 TB on Eagle | ERA5 fetched for each start time was being kept, about 410 GB in a day. It is now thrown away after use on the clusters, and what had been kept was deleted. |
| The reported 61 GB of GPU memory was not real | A "40 GB" Modal run reported 61 GB | That was the size of a memory pool, not what the model needed. The exact figure is 49.0 GB as shipped. |

The plan records each change that touches the method under "Changes since the
plan was agreed".

## 6. How the full check was run

It finished on 3 December 2026 at 01:07 UTC, after being stopped once by the
disk quota and resumed from what was stored.

Started on 2 December 2026 at 16:35 UTC, and again at 17:43 UTC after the
first job was cut off at 50 minutes (see below), with
`ALCF_PROJECT=Garden-Ai cluster/storm_check_on_sophia.sh`, which runs four
jobs on one Sophia GPU, one after another:

| Job | Work | Expected GPU time |
|---|---|---|
| Tropical forecasts | 48 storms, 8 members, 72 hours each | about 3 hours |
| Winter forecasts | the same for the winter storms | about 3 hours |
| Tropical single steps | 24 storms, one step from each of 4 states in the window, 2 members | about 40 minutes |
| Winter single steps | the same for the winter storms | about 40 minutes |

That is about 8 GPU-hours in all: 6.5 for the forecasts and 1.5 for the
single steps. Each job waits in Sophia's queue first; the trial jobs waited
about 20 minutes. Every forecast is stored on Eagle as it finishes, so a run
that is stopped loses at most the forecast in progress, and running the
script again picks up where it left off.

### What stops a job that has gone wrong

A job that crashes ends by itself. The concern is one that hangs and holds
its GPU. Four things guard against that, from the nearest to the last resort:

1. **The job ends itself if it stops storing results.** It allows 12 minutes
   for its first result, which covers building the model, and 10 minutes
   between results after that, where a forecast normally takes under one.
   This was tried on Crux with a job made to stall: it was ended, and the
   failure reached the laptop.
2. **A failure stops the script.** No later job is submitted.
3. **A watcher on the Sophia login node cancels the job** if it has run for
   30 minutes and nothing has been stored in the last 25. It did this once,
   at 18:34 UTC, when it was still set to 15 minutes; a job cancelled from
   outside leaves the laptop waiting, so the watcher now waits longer than
   the job's own guard, whose failures the laptop does see and retries. This is there in
   case the first guard itself fails. It runs from this session, not from the
   repository.
4. **The job's time limit**: 6 hours for forecasts, 2 hours for single steps.

Sophia's endpoint gives a GPU back about three minutes after its job's work
ends, which is why ending the work is enough.

To stop everything by hand, stop the script on the laptop and cancel the job
on Sophia:

```bash
pkill -f storm_check_on_sophia.sh
```

```bash
ssh -o ControlPath=~/.ssh/cm-%r@%h:%p sophia 'qselect -u $USER | xargs -r qdel'
```

Two things were learned from the trial jobs and shaped this:

- **The endpoint ends any piece of work that has not returned in 50
  minutes.** The first full job, sent as one three-hour piece, was ended at
  50 minutes 55 seconds while forecasting normally, with 18 storms done. The
  first trial job had ended at 50 minutes too, which is why it returned
  nothing. The setting is `idle_heartbeats_hard: 100` in the endpoint's
  template. The storms now go eight at a time, about half an hour a piece.
  Raising that setting would allow one piece per population instead.
- **Pieces sent one straight after another share a GPU job and its time
  limit.** So a job's limit covers all its pieces, and the script waits ten
  minutes between jobs for the GPU to be given back.
- **Work the endpoint cut off is run again** the next time a job with the
  same settings starts. It then finds its forecasts already stored and
  finishes in minutes.
- **Two runs at once would land on the same GPU**, so tropical and winter run
  in turn, not side by side.

To read the verdict once the forecasts are in:

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_report -- --cases cases/tropical.json
```

```bash
GROUNDHOG_NO_BOOTSTRAP=1 ALCF_PROJECT=Garden-Ai hog run cluster_app.py crux_report -- --cases cases/winter.json
```

## 7. Not done yet

- The tropical ERA5 result broken down by how strong each storm was at the
  start.
- The Modal versions of the storm jobs have not been rerun since their code
  moved into `storm_jobs.py`.
- The first intervention is done: what the blocks add was swapped between 60
  pairs of tropical storms ([storm-signals.md](storm-signals.md), Stage 3).
  A second set of swaps on the same pairs took blocks 0 and 5 apart and
  added controls (same place, "The full run of the second set"). Much of the
  first run's shares was storms losing their own additions, not following
  their donors. With that taken out, every group of blocks still carries
  part of the donor's deepening: blocks 0 and 5 without the storm's depth,
  blocks 6 to 8 with it. Of the two blocks that see the globe it is block 5,
  and what it carries is fine structure at the storm, not the wide
  surroundings. Motion is carried by blocks 1 to 4 and 6 to 8.
- Stage 4 is planned in [storm-signals.md](storm-signals.md) and its first
  step is run (7 December): the fine part of what block 5 adds, swapped near
  the centre and away from it, each with its control, on the 60 pairs and on
  the same storms paired again at random. All of its bearing on deepening is
  near the centre. With the control taken out a recipient takes on 0.19
  (first pairs) and 0.31 (paired again) of what set its donor's deepening
  apart. That is on the line of the rule for stopping work on block 5, so
  it stops there (decided 7 December).
- Motion is taken up in its place and planned in
  [storm-signals.md](storm-signals.md): measure motion more finely, narrow
  where blocks 1 to 4 set it, find what in the weather sets it, and test
  that against real storms. The first two are built and run in full on the
  60 first pairs (8 December, 2,040 steps, about 1.4 GPU-hours; repeated
  steps identical to earlier runs, the storm lost in 8 steps). No one block
  sets the motion: with the control taken out, blocks 1, 1 and 2, 1 to 3
  and 1 to 4 carry 0.12, 0.28, 0.55 and 0.72 of what set the donor's
  eastward motion apart (-0.02, 0.11, 0.39, 0.55 northward). It is held in
  the fine part within 200 to 400 km of the centre (0.55 and 0.52), hardly
  at all further out (0.10 and 0.05), and what block 9 writes is the
  donor's own (0.92 of the way to the donor, against 0.12 with additions
  from elsewhere). Placing the centre between grid points changed the
  shares by 0.03 at most. This says where the motion is held, not which
  weather it is worked out from; that is the third step. Finding units in
  blocks 1 to 4 is set aside: there is no narrow place. The third step is
  built and run in full on the 60 first pairs (9 December, 2,040 steps,
  about 1.4 GPU-hours; own steps identical to earlier runs, the storm lost
  in 8 steps, the donor's weather lands where it should): a fifth set of
  swaps, `weather-round-the-storm`, that exchanges the starting weather
  itself between partners, at the storm, round it, and round it one kind of
  weather at a time. The weather within 1,000 km carries about two thirds
  of what sets one storm's next 6 hours of motion apart from another's
  (0.69 eastward, 0.61 northward). The weather within 200 to 400 km of the
  centre and the weather round it each carry a part (0.35 and 0.25
  eastward, 0.23 and 0.37 northward) and the parts add up. Of the kinds of
  weather round the storm the winds at middle heights carry the most, and
  only 0.10 and 0.18; pressure and heights without their winds, temperature
  and moisture carry next to nothing. I had expected the surroundings'
  middle winds to set most of it; they do not. The swap cannot tell the
  storm's own shape from the broad flow passing over it. The last step, the
  test against real storms, is built and run here with no cluster (9
  December, `steering_report`): on 157 held-out storm-states no wind at any
  one distance or height tells a real storm's motion better than the usual
  estimate (850 to 300 hPa, 200 to 1,000 km out). The wind 200 to 500 km
  out equals it; nearer and further out do worse; every layer at every
  distance together gains 0.06 northward at 6 hours and nothing once past
  motion is known. The model's own storm tells real motion no better than
  the usual estimate. So the model moves a storm much as forecasters reckon
  it, and the work on motion stops here (decided 9 December). Whether the
  model carries the broad flow forward over days better than forecasters
  reckon it is a different study and is not planned.
- Not built: finding which of block 5's units carry it (stage 4, step 2),
  the test that pushes a storm along a pattern, and the test that changes
  the weather round a storm.
- Everything, through the motion steps and their write-up, is committed on
  the branch `hholb/storm-cluster`.
