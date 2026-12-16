# What FourCastNet3 learned about storms: finding its internal signals

Proposed on 2 December 2026, for agreement before anything is built. It
replaces sections 4 to 7 of [storm-deepening.md](storm-deepening.md) (the
hypotheses and the edits to the starting weather). The storm check in that
plan, running now, stays as the first step.

## 1. The goal

To find out whether FourCastNet3 learned something in training, about where
storms go or how they deepen, that can be used outside the model or can
inform the design of later models.

That the forecast changes when its starting weather changes is already
known; it is how an ensemble works. This study looks inside the network
instead: at what it represents on the way from one state to the next.

## 2. What a useful result has to be

A signal inside the model is worth reporting only if it passes four tests.
Each is a stage below, and each can end the study.

| Test | Question | If it fails |
|---|---|---|
| It is there | Can a storm's coming change be read from the model's internals, for storms the model never saw? | Nothing to study |
| It adds something | Does that reading beat the same reading taken from the starting weather directly, and beat the predictors forecasters already use? | The model holds only what is already known and easy to compute |
| It is used | When the signal is changed inside the model, does the forecast change to match? | It is a by-product, not something the model relies on |
| It can leave the model | Can it be written as a quantity computed from weather fields alone, and does that quantity still predict? | It is real but locked inside the network |

**The likeliest outcome is that the model has rediscovered known
predictors**: wind shear, moisture and steering flow for tropical storms;
the upper trough and temperature contrast for winter ones. That would still
be a result, since the weights the model gives them are learned from forty
years of data. "New" is defined in advance as skill that remains after the
known predictors are accounted for, on years held out from everything.

## 3. Three targets, chosen for what the model could have learned

| Target | Truth it is scored against | Why it is in | What to expect |
|---|---|---|---|
| **How fast a winter storm deepens** | ERA5 depth below surroundings | The main target. These storms are a thousand kilometres across, ERA5 holds them at close to their real depth (about 27 hPa in a day in our cases), and their deepening comes from several things acting together: the upper trough, the temperature contrast, and moisture. The model has to stand in for the heat that moisture releases without ever seeing rain. | The best chance of learning something |
| **Where a tropical storm goes** in the next 6 and 24 hours | Best-track positions | Over 6 hours a storm goes where the surrounding wind takes it, so a signal is almost certain to exist and almost certain to be the steering wind. It is kept as a test of the method, and to see which blocks do the work: the two that see the whole globe, or the eight that see a neighbourhood. | A signal, probably not a new one |
| **How fast a tropical storm deepens** | ERA5 depth, and best-track wind | The original question. ERA5 holds a small part of the real deepening, so the model was never shown most of it. It costs no extra recording, so it is scored, but nothing rests on it. | Long shot |

Two questions run across all three, and are where this model in particular
can teach something:

- **How does the model make up for what it is not given?** It has no sea
  temperature, no cloud or rain, and no earlier state. What stands in for a
  warm sea, and for the heat released in a deepening winter storm?
- **How is the work divided between the blocks that see the whole globe and
  the blocks that see a neighbourhood?** The Sun study found a sharp split.
  The answer bears directly on how later models should be built.

A third comes from the storm check's forecasts: **storms the model gets right
against storms it misses**. Where the model deepens one explosive winter
storm and not another like it, the difference in what it carries is worth
more than an average over all storms.

## 4. How the model is read

One step of the model is the unit of study. The model never forecasts
"deepening"; it produces the state six hours on, and a 24-hour change is
four such steps in a row. What it has learned sits inside one step.

Facts from the Sun study that shape this:

- Between its encoder and decoder the model carries 641 channels on a
  half-degree grid through ten blocks. Each block adds to those channels.
  Blocks 0 and 5 see the whole globe at once; the other eight see a
  neighbourhood.
- Each block's addition is a weighted sum of 1,354 hidden units, so every
  unit has an exact share of what a block writes. The Sun study found single
  units with readable jobs this way.
- The sea's temperature is not an input. Whatever the model knows about a
  warm sea, it reads from the air above it.

**What is recorded.** For each storm at each 6-hourly time, one step from
the true state with fixed noise. Round the storm's centre, the 641 channels
after each block are averaged over five rings (0 to 200, 200 to 500, 500 to
1,000, 1,000 to 1,750 and 1,750 to 2,500 km) and eight sectors of the
compass, and sampled at 49 points 50 km apart over the storm's core, centred
on its lowest pressure at the start. The fits use quarters (north, east,
south, west) made from pairs of sectors, and the core points; recording
eight sectors lets the quarters be turned later to face a storm's motion or
the wind shear without recording again. The starting weather and the model's
forecast are sampled in the same places, for the comparison in stage 2. (The
first pilot recorded only the three inner rings, and no core.)

**Storms.** Every 6-hourly state over sea of every named tropical storm, and
of every winter low the case finder follows.

| Years | Use |
|---|---|
| 2005 to 2015 | Fitting. Training years by both accounts of the model, which is fair: the question is what it learned. |
| 2016 | Left out. The paper calls it a training year and the model card a test year. |
| 2017 to 2021 | First test. The model was not trained on these, but its makers checked it against them. |
| 2022 to 2024 | Final test, looked at once. Mentioned by neither account. |

The paper gives training as 1980 to 2016, testing as 2017 and checking as
2018 to 2021. The model card gives 1980 to 2015, 2016 to 2017 and 2018 to
2019.

Splits are by storm, never by time within a storm.

## 5. Stages

### Stage 0: the storm check (passed, 3 December 2026)

Both populations pass: the model separates deepening from steady storms
(0.82 tropical, 1.00 winter, against a bar of 0.75) and its single steps
follow ERA5's 6-hour change (r = 0.64 and 0.95, against 0.5). The figures
are in [storm-deepening-progress.md](storm-deepening-progress.md).

Does the model deepen the storms ERA5 deepens, keep them in the right place,
and does its 6-hour change follow ERA5's? If the single steps do not agree,
this design does not stand.

### Stage 1: a pilot of about 1,000 storm-states

Record, then fit, on a small sample. The pilot answers three things before
any large run: whether there is any signal at all, how long a state takes to
fetch when fetches run in parallel, and how much storage the recordings
need.

### Stage 2: is it there, and does it add something?

For each block and each target, the best straight-line reading of the target
from the recorded averages, fitted on the fitting years and scored on storms
held out.

Every reading is made twice: as a weighted sum, and as a reading that may
bend. The measures forecasters use are not weighted sums of the weather: the
strength of the wind shear comes from two components squared. A weighted sum
of what the model carries could pick such a measure up where a weighted sum
of the weather could not, and that would show only that the model is not a
straight line. So what the model carries is compared, like for like, with:

1. **Known measures**, worked out from the starting weather: the steering
   wind, wind shear, mid-level moisture, water vapour, warmth near the
   surface, the storm's depth, the temperature contrast, the upper trough
   and the upper wind speed.
2. **The starting weather's own averages**, in the same regions.
3. **The storm's own record**: its strength, latitude, depth, and its change
   and motion over the last 12 hours. It is added to each of the others.
4. **The model's own 6-hour forecast**, for outcomes that are what really
   happened. A late block sits just before the model's answer, so reading
   the answer from it shows where the answer is made, not that the model
   knows more than it says.
5. **Luck**: the highest skill among 20 fits made after shuffling the
   outcomes.

The figure that decides the stage is skill by block, against those.

### Stage 3: is it used?

The weights of a reading are not the signal. With thousands of numbers, a
reading's weights also cancel whatever varies alongside the signal, so
pushing the model along them can move it somewhere it has never been and
show nothing, or move something else and show too much. So the test is made
two other ways:

1. **Swap between paired storms.** Give one storm, in the block where the
   signal is strongest and in the region round it, the values another storm
   had there, and see whether its forecast follows. Both sets of values are
   ones the model has produced.
2. **Push along the pattern that goes with the signal**: how the model's
   channels change, on average, as the reading's value rises. The forecast
   should move in proportion and reverse with the sign, while fields far
   from the storm stay put.

A random direction of the same size, and the same push 2,000 km away,
should do nothing.

**The swap as built, 3 December 2026.** After the readings
pointed at tropical blocks 6 to 8, the swap was built for tropical storms.
It differs from the sketch above in one way that matters. Each block hands on
what it received plus something it adds. Swapping everything a block hands
on would carry the whole storm across, and the forecast would follow the
donor at any block, which shows nothing about where the work is done. So
the swap exchanges only what blocks **add**: the recipient keeps its own
storm, and the question is which blocks' additions change what it does.

- **Pairs.** 60 pairs from the pilot's tropical storm-states, in
  `cases/tropical-swaps.json`: different storms, the same side of the
  equator, within 5 degrees of latitude and 3 hours by the Sun (the blocks
  carry the Sun, and the grid's columns narrow toward the poles), and
  deepened differently by the model, by 3.9 to 24.5 hPa in 6 hours (median
  6.1). Each pair is swapped both ways.
- **Where.** Round each storm's centre, in full out to 1,000 km, which
  takes in the ring its depth is measured against, easing to nothing at
  1,500 km. The donor's additions are laid centre on centre.
- **Which blocks.** Four groups that between them are all ten: blocks 0
  and 5, which see the globe; blocks 1 to 4; blocks 6 to 8; and block 9.
  Then all ten at once.
- **Two ways each.** With the other blocks free, later blocks answer to
  what the chosen ones now add, so the result counts everything the chosen
  blocks set in motion. With the others held to what they added in the
  recipient's own step, it counts only what the chosen blocks add
  themselves. A block that only makes the deepening ready for a later
  block shows in the first and not in the second.
- **The measure.** How far the recipient's storm went from what it did in
  its own step toward what the donor's did: 1 is all the way, 0 not at all.
  It is given for deepening, for the pressure round the storm and for
  motion, with a range from drawing the pairs again.
- **Checks.** A storm given back its own additions must be unchanged, to
  within 1 Pa, or the job stops before any swap. The swap of all ten
  blocks made 3,000 km to the east should leave the storm as it was.

What it would show: if blocks 6 to 8 do the work, their share is high both
ways and the earlier groups' share is low with the rest held. If the
earlier groups' share is high only with the rest free, they make ready what
blocks 6 to 8 turn into deepening. If all ten together carry little, the
deepening rides on what the blocks are given at the start and not on what
they add, and the test has to change.

What could mislead it: the donor's additions belong to a storm of another
size and shape, over other sea and land, so a share well short of 1 for all
ten blocks would not be surprising; and only single steps of 6 hours are
tested. It takes 22 steps a pair. A trial of two pairs comes first.

**The trial, 3 December 2026.** Two pairs, swapped both ways: 44 steps in
under five minutes with the model's loading, about 70 seconds a pair, so
about 1.3 GPU-hours for all 60. (Two earlier attempts stopped before any
swap: for about an hour that day no ALCF node could reach the internet, and
the starting weather could not be fetched.) Four swaps settle nothing about
storms; they were to test the machinery, and they changed how the result is
scored.

- **The machinery works.** A storm given back its own additions was
  unchanged. The swap made 3,000 km to the east moved the deepening by no
  more than 0.02 of the distance between the storms. No storm was lost.
  Block 9 gave the same result with the rest held as with it free, as it
  must, having no block after it.
- **Motion follows the donor.** With all ten blocks swapped, each
  recipient's storm moved east as its donor's had (0.96 to 1.72 of the way;
  the storm's position is found to the nearest grid point, so these are
  coarse).
- **The last block writes the storm out whole.** With block 9's additions
  alone, the recipient's depth after the step went 0.5 to 1.3 of the way to
  the donor's depth after its step. Every other group, with the rest held,
  moved it by 0.2 at most. So the model does not build its forecast up
  block by block for the last layers to read off: what earlier blocks add
  reaches the forecast almost wholly through block 9. "Rest held" therefore
  says little about the earlier groups, and "rest free" is the test that
  bears on them.
- **Scoring changed.** Both trial pairs set a deep storm that was filling
  against a shallow one that was deepening. A recipient that takes on its
  donor's storm whole then moves away from the donor's deepening, and block
  9 scored -0.1 to -0.9 on the measure as first built. The report now sets
  the recipient's change against two things at once: how much more the
  donor deepened, and how much deeper the donor was to begin with.
  Additions that carry only the deepening score 1 and 0; additions that
  carry the storm whole score 1 and 1. Across the 60 pairs the two differ
  almost independently (r = -0.18), so the same pairs serve.
- **A hint, no more.** With the rest free, blocks 1 to 4 moved the
  recipient's deepening 0.3 to 0.7 of the way toward the donor's, and
  blocks 6 to 8 moved it -0.3 to +0.2. If that held over 60 pairs it would
  go against the reading's suggestion: the deepening would be settled by
  what blocks 1 to 4 add, and blocks 6 to 8 would be where it becomes
  readable and not where it is decided.

**The full run, 3 December 2026.** All 60 pairs, swapped both ways: 1,320
steps in one hour and 15 minutes on one Sophia GPU, with nothing failed. The
storm was lost in 11 steps, ten of them where block 9's or all ten blocks'
additions were swapped; those are left out. The scores are in
`results/storm_signals/tropical-swaps-each-group-report.txt`.

The checks held. No storm changed when given back its own additions. The
swap made 3,000 km to the east moved the deepening by 0.00 of the distance
between the storms (-0.01 to +0.01). With all ten blocks swapped the
recipient took on 0.96 of its donor's deepening (0.92 to 0.99).

Each number below is how far the recipients went toward their donors, with
the range from drawing the pairs again. "Deepening" and "depth" are fitted
together: additions that carry only the donor's deepening score 1 and 0,
additions that carry its storm whole score 1 and 1.

| Blocks swapped | Rest | Donor's deepening | Donor's extra depth | Motion east | Motion north | Pressure round the storm |
|---|---|---|---|---|---|---|
| 0 and 5 | held | 0.00 (-0.03 to +0.02) | -0.06 | 0.03 | 0.01 | 0.12 |
| 0 and 5 | free | 0.41 (0.29 to 0.53) | -0.03 (-0.07 to +0.02) | 0.12 | 0.19 | 0.65 (0.53 to 0.74) |
| 1 to 4 | held | 0.01 (0.00 to 0.01) | 0.00 | 0.00 | 0.01 | 0.01 |
| 1 to 4 | free | 0.50 (0.33 to 0.65) | 0.12 (0.05 to 0.20) | 0.64 | 0.57 | 0.11 |
| 6 to 8 | held | 0.06 (0.04 to 0.08) | 0.04 | 0.04 | 0.06 | 0.01 |
| 6 to 8 | free | 0.66 (0.54 to 0.78) | 0.51 (0.46 to 0.56) | 0.52 | 0.61 | 0.02 |
| 9 | either | 0.92 (0.89 to 0.97) | 0.90 (0.88 to 0.91) | 0.89 | 0.91 | 0.82 (-0.07 to +1.70) |
| all ten | held | 0.96 (0.92 to 0.99) | 0.86 (0.85 to 0.88) | 0.99 | 0.94 | 1.02 (0.19 to 1.82) |
| all ten, 3,000 km east | held | 0.00 (-0.01 to +0.01) | 0.00 | 0.00 | 0.01 | 0.04 |

What it shows:

- **Blocks 6 to 8 do not do the work by themselves.** With the rest held,
  what they add moves the deepening by 0.06. The same is true of every
  group before block 9: nothing an earlier block adds reaches the forecast
  except through the blocks after it. The suggestion from the reading, that
  the deepening is made in blocks 6 to 8, is not borne out.
- **The deepening is not made in one place.** With the rest free, each
  group carries between two fifths and two thirds of the donor's deepening.
  The three shares add to 1.57, so they overlap and are not parts of a
  whole. Either each stage writes the deepening again in its own terms, or
  later blocks enlarge whatever part of it they are handed. This test
  cannot tell those apart.
- **The groups differ in what comes with the deepening.** Blocks 6 to 8
  bring half the donor's depth and most of its motion: by then the blocks
  hold the storm in something near the form it is written out in, which is
  why the reading found deepening easiest to read there. Blocks 1 to 4
  bring the motion and little of the depth. Blocks 0 and 5 bring neither
  the depth (-0.03) nor much of the motion (0.12 and 0.19), yet carry 0.41
  of the deepening.
- **Blocks 0 and 5 set the pressure round a storm.** They carry 0.65 of the
  donor's change in the pressure round it, and no other group before block
  9 carries more than 0.11. The paired storms differ by only 1.2 hPa in
  this, so the last two rows of that column are loose. The re-recording
  pointed the same way: the pressure field round a storm was readable from
  block 5 on.

So the nearest thing to a deepening signal apart from the storm itself lies
in what the two blocks that see the whole globe add.

How far to trust it:

- These are averages. With blocks 0 and 5 swapped, the recipient moved
  toward its donor in 0.73 of the swaps; with blocks 1 to 4, 0.67; with
  blocks 6 to 8, 0.68.
- The pairs are the 60 whose deepening differed most (3.9 to 24.5 hPa), all
  northern tropical storms, over single steps of 6 hours. The deepening is
  the model's own and not the real storm's.
- **Following a donor is not yet told from losing one's own.** The pairs
  were chosen for deepening most unlike each other, so where one storm
  deepens its partner mostly fills (r = -0.90 between the two). A storm
  that only loses its own tendency, whatever it is given, then moves toward
  its partner, and scores up to 0.5. The shares for blocks 0 and 5 (0.41)
  and blocks 1 to 4 (0.50) are within that, so they do not yet show that
  those blocks carry the donor's deepening across. Fitting the two
  separately on these pairs leans toward following for blocks 0 and 5
  (0.61, 0.17 to 0.95) and toward losing for blocks 1 to 4 (following 0.27,
  -0.15 to +0.72), but the ranges are too wide to settle it. Motion does not
  have this trouble (r = -0.04 east, -0.18 north): blocks 1 to 4 and 6 to 8
  follow the donor's motion (0.68 and 0.47 east), and blocks 0 and 5 do not
  (0.04).
- Block 0 has not been told from block 5. Block 5 comes after blocks 1 to
  4, and in the "0 and 5, rest free" swap blocks 1 to 4 are answering to
  what block 0 was given.
- What blocks 0 and 5 add within 1,000 km of a donor may describe the
  donor's wider surroundings and not its storm. Depth is measured against
  the ring round the storm, which removes an even rise or fall in pressure
  but not a broad pattern that curves across the window. No swap here takes
  those blocks' additions from a place with no storm in it, which is the
  control this needs.

The second set of swaps, below, takes up all three. It also shows the claim
about motion in the first of them was too strong: motion shares include
storms losing their own as well.

What follows from it: take blocks 0 and 5 apart, to see whether the
deepening they carry rides on the storm's surroundings or on the storm. If
it is the surroundings, the signal is a description of the environment a
storm sits in, which is the kind of thing that can be computed from weather
fields without the model.

**Blocks 0 and 5 taken apart, as built, 3 December 2026.** A second set of
twelve swaps on the same 60 pairs, in `swaps.py` beside the first and kept
apart from it on Eagle. Every swap leaves the rest free, since held, no
group before block 9 moved the storm.

| Swap | What it asks |
|---|---|
| Block 0 alone; block 5 alone | Which of the two carries the deepening. Block 5 alone leaves blocks 1 to 4 as they were, which the swap of both did not. |
| Blocks 0 and 5 | The first run's swap again. It should give the same numbers, which checks that nothing else changed. |
| Each of the three groups, taken from 3,000 km east of the donor | The recipient is given what those blocks added where the donor's storm is not. What it does then is what losing its own additions does, with nothing of the donor's storm in it. Only what the true swap does beyond this is the donor's storm carried across. |
| Blocks 0 and 5, the broad part; the fine part | Whether the deepening rides on the weather round the storm or on the storm's own structure. |
| Blocks 1 to 4, and blocks 6 to 8, the broad part; the fine part | The same question of the other groups, for comparison. |

The broad part of what a block adds is what is left once each point is
spread over its neighbours with a Gaussian 400 km wide, the same distance
east and west as north and south at every latitude. Features about 1,000 km
across are halved. A storm's core 150 km wide keeps under a tenth of its
height in the broad part, and weather that slopes evenly across the window
is wholly in it. The fine part is the rest, so the two make up the whole.

What could mislead it: a storm also lowers the pressure over a wide area, so
some of the storm is in the broad part; a broad share is an upper limit on
what the surroundings carry. With the rest free the two parts' shares need
not add to the whole's. The smoothing is cut off at the window's rim, 1,500
km out, where the swap has already faded to nothing.

**The trial, 3 December 2026.** Two pairs, 44 steps, seven minutes with the
model's loading. Each storm's own step and the swap of blocks 0 and 5 gave
the first run's numbers again exactly, no storm was lost, and the broad and
fine swaps ran on the model as they do on arrays here.

Four swaps settle nothing, but they showed what the first run could not
rule out. Additions of blocks 0 and 5 taken from 3,000 km east of the donor,
where its storm is not, changed the recipient's deepening nearly as much as
the donor's own did in three of the four (-5.3 against -7.8 hPa, -2.7
against +0.9, -11.2 against -11.6; the fourth, +2.4 against +16.6). That is
a storm losing its own tendency, not taking on another's, and it is why the
first run's shares are now marked as unsettled above. The trial had this
control for blocks 0 and 5 only; the set now has it for all three groups,
which made it twelve swaps. The trial's two pairs are set aside on Eagle and
will be run again with the rest.

All 60 pairs take 26 steps each, about 1.5 GPU-hours.

**The full run of the second set, 4 December 2026.** All 60 pairs, both
ways: 1,560 steps, about 1.2 GPU-hours on Sophia, the GPU released after.

Checks. Each storm's own step and the swap of blocks 0 and 5 gave the first
run's numbers again in all 120 cases, to the last digit, so swaps from the
two runs can be set side by side. The storm was lost in 5 steps, all of them
broad-part swaps (4 of blocks 1 to 4, 1 of blocks 0 and 5).

Two measures are used, and they are not on the same scale.

- **Share of the way to the donor**, as in the first run. A storm that only
  loses what it would have done, and falls back to what storms do on
  average, scores 0.5 on this whatever its partner did.
- **Share of what set the donor apart**, for the three swaps that have a
  control. It is what the swap did that the same blocks' additions from
  3,000 km east of the donor did not, set against how far the donor's storm
  was from the average storm. The recipient lost the same additions of its
  own in both, so its own storm drops out. 1 is all of what set the donor
  apart, 0 is none.

| Blocks whose additions were swapped, rest free | Share of the way to the donor | The same, additions from 3,000 km east of the donor | Share of what set the donor apart, from its storm only |
|---|---|---|---|
| **Deepening** | | | |
| 0 and 5 | 0.41 | 0.27 (0.16 to 0.36) | 0.36 (0.16 to 0.59) |
| 1 to 4 | 0.50 | 0.36 (0.24 to 0.48) | 0.28 (0.07 to 0.47) |
| 6 to 8 | 0.66 | 0.35 (0.29 to 0.41) | 0.60 (0.38 to 0.84) |
| **The donor's extra depth at the start** | | | |
| 0 and 5 | -0.03 | +0.16 | -0.13 (-0.20 to -0.07) |
| 1 to 4 | +0.12 | +0.09 | +0.08 (-0.01 to +0.15) |
| 6 to 8 | +0.51 | +0.28 | +0.44 (0.29 to 0.57) |
| **Change in the pressure round the storm** | | | |
| 0 and 5 | 0.65 | 0.48 (0.33 to 0.63) | 0.28 (0.20 to 0.36) |
| 1 to 4 | 0.11 | 0.07 | 0.06 (0.00 to 0.12) |
| 6 to 8 | 0.02 | 0.01 | -0.01 (-0.04 to +0.02) |
| **Eastward motion** | | | |
| 0 and 5 | 0.12 | 0.09 | 0.03 (-0.05 to +0.12) |
| 1 to 4 | 0.64 | 0.28 (0.25 to 0.31) | 0.72 (0.60 to 0.87) |
| 6 to 8 | 0.52 | 0.15 (0.11 to 0.19) | 0.47 (0.33 to 0.63) |
| **Northward motion** | | | |
| 0 and 5 | 0.19 | 0.16 | 0.07 (-0.03 to +0.16) |
| 1 to 4 | 0.57 | 0.27 | 0.53 (0.32 to 0.71) |
| 6 to 8 | 0.61 | 0.18 | 0.48 (0.27 to 0.69) |

Block 0 against block 5, and the broad part against the fine part, as shares
of the way to the donor. None of these has a control of its own.

| Swap, rest free | Deepening | Pressure round the storm | Eastward | Northward |
|---|---|---|---|---|
| Block 0 | 0.09 (0.02 to 0.17) | -0.01 | 0.06 | 0.06 |
| Block 5 | 0.31 (0.23 to 0.39) | 0.61 (0.50 to 0.70) | 0.08 | 0.16 |
| Blocks 0 and 5 | 0.41 | 0.65 | 0.12 | 0.19 |
| Blocks 0 and 5, the broad part | 0.09 (0.04 to 0.12) | 0.61 (0.49 to 0.71) | 0.02 | 0.02 |
| Blocks 0 and 5, the fine part | 0.32 (0.21 to 0.43) | 0.02 | 0.08 | 0.17 |
| Blocks 1 to 4, the broad part | 0.05 | 0.07 | -0.05 | -0.06 |
| Blocks 1 to 4, the fine part | 0.43 (0.29 to 0.56) | 0.06 | 0.62 | 0.58 |
| Blocks 6 to 8, the broad part | 0.05 | 0.02 | 0.01 | 0.02 |
| Blocks 6 to 8, the fine part | 0.63 (0.51 to 0.74) | 0.01 | 0.42 | 0.60 |

What it shows:

- **Much of the first run's shares was storms losing their own.** Given
  additions that know nothing of the donor's storm, recipients still went
  0.27 to 0.36 of the way to the donor's deepening, and 0.15 to 0.28 of the
  way to its motion. The first run's shares overstate what each group
  carries, for motion as well as deepening. The first write-up said motion
  did not have this trouble; that was wrong.
- **Every group still carries something of the donor's storm.** With the
  loss taken out, blocks 0 and 5 carry 0.36 of what set the donor's
  deepening apart, blocks 1 to 4 carry 0.28, and blocks 6 to 8 carry 0.60.
  No range reaches 0, though the first two come close.
- **Blocks 0 and 5 carry deepening without the storm's depth; blocks 6 to 8
  carry the storm.** Blocks 0 and 5 bring none of the donor's extra depth
  (-0.13). Blocks 6 to 8 bring 0.44 of it. This part of the first run's
  reading stands.
- **It is block 5, not block 0.** Block 5 alone does most of what the two do
  together, for deepening (0.31 of 0.41) and for the pressure round the
  storm (0.61 of 0.65). Block 0 alone changes a storm's deepening by a
  typical 3.6 hPa, but not toward its donor (0.09).
- **The deepening is in the fine part, in every group.** The broad part of
  what blocks 0 and 5 add carries the change in pressure round the storm
  (0.61) and almost none of the deepening (0.09). The fine part is the other
  way round (0.02 and 0.32). So the deepening these blocks carry does not
  ride on weather more than about 1,000 km across. The idea this set was
  built to test, that the two blocks which see the globe pass on a
  description of the storm's wide surroundings, is not supported.
- **The pressure round the storm is the one thing that is wider than the
  storm.** Half of it came across with additions from 3,000 km away from the
  donor (0.48), and paired storms were already alike in it (r = +0.67). The
  daily pressure tide would do this, since pairs are matched on local time,
  but that has not been checked.
- **Motion is carried by blocks 1 to 4 and 6 to 8, in the fine part, and not
  by blocks 0 and 5.** Blocks 1 to 4 carry 0.72 of what set the donor's
  eastward motion apart and 0.53 northward; blocks 6 to 8 carry 0.47 and
  0.48; blocks 0 and 5 carry 0.03 and 0.07.

How far to trust it:

- For deepening, the recipient's own storm drops out of the comparison only
  if what it does with the donor's additions does not depend on its own
  state. The pairs were chosen so that it would be the opposite of its
  donor's (r = -0.90), so any such dependence would pass for the donor's.
  Motion does not have this trouble (r = -0.04 and -0.18). The deepening
  ranges are also wide.
- Block 0 alone, block 5 alone, and the broad and fine parts have no control
  of their own. Their shares include whatever losing its own does to a
  storm. That the broad part carries little is safe; how much of the fine
  part's share is the donor's storm is not known.
- There is one control place for each donor, 3,000 km to its east. Some will
  hold other weather or land.
- A storm lowers the pressure over a wide area, so some of the storm is in
  the broad part. Here that only strengthens the result, since the broad
  part carried so little.
- As before: one 6 h step, 60 pairs chosen for unlike deepening, storms the
  model handles best.

What follows from it: the route hoped for, a signal about the storm's
surroundings that could be computed from weather fields without the model,
is closed for deepening. What block 5 adds that matters is fine structure at
the storm. The open question for Stage 4 is what that structure is: which
of the 641 channels carry it, and what pattern in the weather it answers to.

### Stage 4: what is it, and can it leave the model?

1. **Units.** Which hidden units write the signal, by their exact shares,
   and what each responds to. The Sun study's tools do this.
2. **The pattern in the weather.** Which features of the starting weather
   raise the signal: a map round the storm, for each variable and level.
3. **The test.** Compute that pattern from weather fields alone, with no
   model, on the final test years. Does it predict? Does it add to the known
   predictors?
4. **The check on the pattern.** Apply it to the starting weather as an
   edit. The signal and the forecast should both respond. This is the one
   place the edits from the earlier plan are still used.

**Stage 4 as now planned, 4 December 2026 (not agreed, nothing built).**
The swaps point at block 5: it carries part of the donor's deepening without
the donor's depth, in fine structure at the storm. That makes it the place
to look for a signal about a storm's coming change, as against blocks 6 to
8, which carry more (0.60) but carry the storm itself.

The question is put to units and not to channels. The 641 channels are
shared by every block and nothing makes one of them mean something alone.
Block 5's 1,354 hidden units each pass through their own nonlinear step, and
what the block adds is an exact sum of one piece per unit, so the Sun
study's tools (`write_pieces`, the ranking, the ladder) apply as they are.
Ranking by gradient is not relied on: the model with gradients is reported
not to fit an 80 GB GPU.

What to expect: in the Sun study block 5 was the block with no small set of
units (over 100 for one response, about 500 for another). The likeliest
outcome here is the same. That would end the unit route and leave the
pattern route, step 3b.

1. **Narrow the target and give it a control.** Six swaps, rest free, all
   of the fine part of what block 5 adds: over the whole window, within 300
   km of the centre only, and from 300 km out only; each taken from the
   donor's storm and from 3,000 km east of it. Block 5 alone and the fine
   part have had no control so far, so this is the first clean measure of
   what Stage 4 is to explain. Run on the 60 pairs and on the same storms
   paired again at random, where a recipient's own deepening is not the
   opposite of its donor's. About 1,600 steps, 1.1 GPU-hours.
   *Stop if* the share of what set the donor's deepening apart is under
   about 0.2, or its range reaches 0, on either set of pairs. Block 5's part
   is then too small to take apart, and the choice is between blocks 6 to 8
   and stopping.
2. **Which units.** Rank block 5's units by their exact share of the
   difference between what the block adds at the donor's storm and 3,000 km
   east of it, fine part, summed over all swaps. Then climb the ladder: the
   recipient is given the additions from 3,000 km east, and the leading 8,
   32, 128, 512 and all 1,354 units take their pieces from the donor's storm
   instead. Two rungs are repeated with units picked at random, to show the
   ranking matters. About 1,100 steps on the 60 pairs, 0.8 GPU-hours.
   Before any of it, on the model: the units' pieces must add up to what
   block 5 adds, within rounding.
   *Reading it:* if some 32 units or fewer bring most of the effect, go to
   3a. If it takes hundreds, there is no small set; go to 3b.
3. **What it answers to.**
   a. *Units.* For the few units found: where round a storm each is active,
      and how its activity goes with the weather there, over the storms
      already recorded.
   b. *Pattern.* Treat the whole fine difference as one pattern: its map
      round deepening and filling storms, and which variables and levels of
      the starting weather it goes with.
   Not planned in detail until step 2 says which.
4. **The test outside the model**, as in items 3 and 4 above. This is the
   step that decides whether anything here is of use beyond the model, and
   the pilot is a caution: no block said more about what a storm really did
   than the model's own forecast.

Each of steps 1 and 2 gets a two-pair trial first, and each run waits for a
go-ahead.

**Step 1 as built, 4 December 2026 (not yet run on the model).** A third set
of swaps, `block-5-fine-part`, in `swaps.py` beside the other two: the fine
part of what block 5 adds, rest free, swapped everywhere the swap reaches,
only near the centre, and only away from it, and each of the three again
with additions from 3,000 km east of the donor. Six swaps, 14 steps a pair.

Near the centre counts in full within 200 km and not at all past 400 km, so
half at 300 km. The fine part is worked out over the whole window first and
then kept only near the centre or only away from it, so the two swaps
between them change exactly what the swap made everywhere changes.

The second set of pairs is not the one first planned. The plan was 60 new
pairs of other storms, chosen with no regard to deepening. The storms not
yet paired hardly differ in what the model does with them (their deepening
spreads 1.1 hPa, against 4.2 hPa among the 120 already paired, which were
picked for it), so a donor there has almost nothing for a recipient to
follow. Pairing the same 120 storm-states again at random, like with like
and none with the partner it had, keeps the spread and removes the tie
between partners: 55 pairs (10 states found no partner), donors' deepening
spread 4.1 hPa, and r = -0.13 between partners where it was -0.90. The pairs
are in `cases/tropical-swaps-paired-again.json`. The two sets share their
storms, so each is scored on its own and they are not two independent
samples.

The report now copes with a storm that is in more than one pair, and widens
its first column for the longer names.

**Step 1 tried on two pairs, 7 December 2026.** The first two pairs of the
second set (Karina 2014 with Mitag 2019, Marie 2014 with Soulik 2013), 28
steps, about 7 minutes of one GPU. It is a check that the swaps run on the
model, not a result: four recipients say nothing about shares.

- No storm was lost in any of the 28 steps.
- Each storm's own step matches the first run exactly (largest difference
  0.0), though these storms now have other partners.
- Near the centre and away from it add up to about what the swap made
  everywhere does. The model is not a straight line, so they need not add up
  exactly.

Change in the recipient's deepening, hPa (the donor deepened this much more
than the recipient on its own: +5.0, +9.8, -5.0, -9.8):

| The fine part of what block 5 adds | Karina | Marie | Mitag | Soulik |
|---|---|---|---|---|
| everywhere the swap reaches | +0.96 | -1.87 | -1.00 | -7.44 |
| near the centre | +0.48 | -1.23 | -0.56 | -7.79 |
| away from the centre | +0.17 | -0.29 | -0.22 | +0.25 |
| everywhere, from 3,000 km east of the donor | +2.65 | -0.61 | -1.33 | -1.80 |
| near the centre, from 3,000 km east | +2.64 | -0.18 | -0.45 | -2.51 |
| away from the centre, from 3,000 km east | +0.04 | -0.31 | -0.44 | +0.45 |

Nearly all of the change comes from within a few hundred kilometres of the
centre, with the donor's additions and with additions from elsewhere alike.
Additions from elsewhere move a storm by as much as the donor's own in two
of the four, which is what the control is there to take out. The full run
(both sets of pairs, about 1,600 steps, 1.1 GPU-hours) waits for a go-ahead.

Sophia's login nodes were restarted that day, which stopped the endpoint the
jobs go through. It runs in a tmux session named `endpoint` on
`sophia-login-01` and has to be started again after a restart:
`~/my_endpoint/.venv/bin/globus-compute-endpoint start default`.

**Step 1 run in full, 7 December 2026.** Both sets of pairs: the 60 first
pairs (840 steps) and the same storms paired again at random (55 pairs, 770
steps). About 1.3 hours of one GPU.

Checks:

- No storm was lost in any of the 1,610 steps.
- Every storm's own step matches the first run exactly, in both sets.
- The two pairs of the trial came out the same in the full run (largest
  difference 0.0).
- Near the centre and away from it add up to the swap made everywhere:
  r = 0.99 between the two, typical difference 0.4 hPa of 4.3.

Deepening over the next 6 hours, with the 95% range in brackets:

| The fine part of what block 5 adds | first pairs | paired again |
|---|---|---|
| **Share of the way to the donor** | | |
| everywhere the swap reaches | 0.25 (0.17 to 0.33) | 0.37 (0.25 to 0.50) |
| near the centre | 0.25 (0.17 to 0.33) | 0.37 (0.26 to 0.49) |
| away from the centre | 0.00 (-0.01 to 0.02) | -0.01 (-0.03 to 0.01) |
| **The same with additions from 3,000 km east of the donor** | | |
| everywhere the swap reaches | 0.15 (0.09 to 0.21) | 0.18 (0.08 to 0.27) |
| near the centre | 0.17 (0.11 to 0.22) | 0.19 (0.09 to 0.27) |
| away from the centre | -0.01 (-0.02 to 0.01) | -0.01 (-0.02 to 0.01) |
| **Share of what set the donor apart, donor's storm only** | | |
| everywhere the swap reaches | 0.19 (0.10 to 0.29) | 0.31 (0.17 to 0.45) |
| near the centre | 0.16 (0.07 to 0.26) | 0.30 (0.17 to 0.44) |
| away from the centre | 0.01 (-0.01 to 0.03) | 0.00 (-0.01 to 0.02) |

What it shows:

- **It is all near the centre.** The swap made only away from the centre
  moves a storm's deepening by 0.6 hPa and not toward the donor; the swap
  made only near the centre does all that the swap made everywhere does.
  What block 5 adds that bears on deepening lies within a few hundred
  kilometres of the storm's centre. Block 5 sees the whole globe, but for
  deepening its work is at the storm.
- **Part of it is the donor's own, and the part is small.** With the control
  taken out, a recipient takes on between a fifth and a third of what set
  its donor's deepening apart. Neither range reaches 0.
- **It carries the deepening and not the depth**, as in the second set of
  swaps: the share of the donor's extra depth is 0.01 (-0.02 to 0.04) and
  0.04 (0.00 to 0.07).
- **Nothing else rides on it.** Of what set the donor apart, the fine part
  of block 5 carries none of the pressure round the storm (0.00 in both
  sets), and no motion that can be told from none (eastward 0.03 and 0.02,
  northward 0.05 and 0.06, every range reaching 0).
- **What a donor's additions do depends on who receives them.** The share is
  larger among the storms paired at random than among first partners, who
  were picked to be most unlike: for the 110 donors in both sets, 0.30
  against 0.15, a difference of 0.15 (0.00 to 0.30). The same donor's effect
  on its two recipients agrees only loosely (r = 0.38). So the additions are
  not an instruction to deepen by so much that any storm would follow. Why
  the unlike partners take on less is not known.

**The stop rule.** Step 1 stops the work on block 5 if the donor's own share
is under about 0.2, or its range reaches 0, on either set of pairs. On the
first pairs it is 0.19 everywhere and 0.16 near the centre; on the storms
paired again, 0.31 and 0.30. No range reaches 0. The first pairs are on the
line or under it, so by the rule as written the work on block 5 stops here.
The rule was set for a reason that holds: step 2 would split this share
among sets of units, and a share of 0.2 to 0.3 known to within 0.1 either
way cannot be split into rungs that can be told apart on 60 pairs.

How far to trust it:

- The two sets share their storms, so they are not two samples.
- One place stands in for "elsewhere" for each donor.
- One 6-hour step.
- "Near the centre" is one choice of distance (full within 200 km, none past
  400 km); the result does not say where within it the work is done.

Decided 7 December: the work on block 5 stops here, as the rule says, and
motion is taken up in its place. The largest share any swap carried that
was the donor's own is motion in blocks 1 to 4 (0.72 of eastward motion,
0.53 of northward), and then deepening in blocks 6 to 8 (0.60, with 0.44 of
the donor's depth).

**Motion, as planned 7 December 2026 (not agreed, nothing built).**

What the runs so far say about motion (the 60 first pairs, next 6 hours):

- **Block 9 writes it.** The donor's additions from block 9 alone take the
  recipient 0.89 of the way to the donor's eastward motion and 0.91 of its
  northward motion. No control has been run for block 9.
- **Blocks 1 to 4 and 6 to 8 set it without writing it.** With the other
  blocks held to the recipient's own, their additions move the storm
  nowhere (0.00 and 0.04 eastward). With the other blocks free, 0.64 and
  0.57. So they change what the later blocks do, and it is the later blocks,
  block 9 above all, that move the storm. With the control taken out,
  blocks 1 to 4 carry 0.72 (0.60 to 0.87) of what set the donor's eastward
  motion apart and 0.53 northward; blocks 6 to 8 carry 0.47 and 0.48. The
  shares add to more than 1 because the groups are links in one chain.
- **It is in the fine part** (0.62 eastward for blocks 1 to 4, against -0.05
  for the broad part), not yet tested against a control.
- **Blocks 0 and 5 carry none of it** (0.03 and 0.07).
- **The pairing does not get in the way.** Partners' motion is nearly
  unrelated (r = -0.04 eastward, -0.18 northward), so the first pairs serve
  as they are. The storms paired again are kept as a check for the last
  step only.

Two things the plan has to deal with:

- **Motion is measured too coarsely.** The centre is the grid point of
  lowest pressure, so it moves in steps of about 28 km. A storm's median
  motion in the step is 110 km, and northward motion takes only 14
  different values among the 120 storms. That served for whole groups of
  blocks. It will not serve for telling smaller shares apart.
- **A list of units is not what we are after.** If blocks 1 to 4 hold the
  motion as the Sun study's block 5 held the Sun, in some hundreds of units,
  naming them teaches nothing that can be used outside the model. What
  could be used is what those blocks read: which part of the weather round
  a storm the model moves it by, at which heights and how far out. That is
  the steering of a storm, which forecasters already estimate from the
  winds round it, so the model's version can be set beside theirs.

The steps:

0. **Measure motion more finely.** Place the centre between grid points by
   fitting a curve through the lowest point and its neighbours. Tested here
   on made-up pressure fields with a known centre. The pressure fields of
   earlier steps were not kept, so the finer figures come with step 1's run.
1. **Narrow it, with controls** (the 60 first pairs, about 2,000 steps, 1.6
   GPU-hours). All with the rest free, each beside the same swap taking the
   donor's additions from 3,000 km east:
   - block 1; blocks 1 and 2; blocks 1 to 3; blocks 1 to 4. By which block
     is the motion set?
   - the fine part of blocks 1 to 4: everywhere, near the centre, away from
     it. Is it set at the storm or round it?
   - block 9. How much of what it writes is the donor's own?
2. **What in the weather sets it** (new code; about 2,000 steps, 1.6
   GPU-hours). Swap the weather itself between partners before the model
   sees it, and see whose motion the storm follows: the storm's core alone,
   its surroundings alone (300 to 1,000 km), then the surroundings one kind
   of field at a time (winds low, middle and high; pressure and height;
   temperature; moisture). Each beside the same from 3,000 km east. The
   windows and their fading edges are the ones the swaps already use.
3. **Test it outside the model** (Crux, no GPU). Work out from ERA5 the
   steering that step 2 says the model uses, for the storm-states already
   gathered, and see whether it tells a real storm's motion over the next 6
   and 24 hours better than the usual estimate (the wind averaged through
   the depth of the atmosphere round the storm) and than the storm's motion
   over the past 12 hours.
4. **Units, only if step 1 finds a narrow place.** The ladder planned for
   block 5, on one block and one region.

When to stop:

- After step 1, do not go on to units unless one block, or the blocks up to
  one, carries at least half of what blocks 1 to 4 carry together.
- After step 2, stop if neither the core nor the surroundings carries more
  than about 0.2 of what set the donor's motion apart with the control
  taken out. Swapped weather is out of balance with the storm it is put
  round, and the model may answer that and not the weather.
- Step 3 has an answer either way: the model's steering beats the usual
  estimate on real storms, or it does not.

What I expect, so it can be held against the result: the surroundings'
winds in the middle of the atmosphere set most of the motion, much as the
usual estimate has it, and step 3 finds little to choose between the two.
That would say the model learned what was already known. The chance of
something better than the usual estimate is small, and step 3 is where it
would show.

How far it can be trusted, before any of it is run: one 6-hour step; 60
pairs chosen like with like, so the motions swapped are not far apart (133
km eastward, 92 km northward, typically); one place standing in for
"elsewhere"; and ERA5's storms, not real ones, in everything but step 3.

**Steps 0 and 1 as built, 8 December 2026 (not yet run on the model).**

Step 0. A storm's centre is now also placed between grid points
(`between_grid_points` in `storms.py`): a curve through the lowest grid
point and the points either side of it, north to south and east to west,
and the centre is where each curve bottoms out. On made-up lows with a
known centre it lands within 2 km. Every step now reports the storm's
motion both ways: by the grid point of lowest pressure as before
(`model_east_km`, `model_north_km`), and by the centre placed between grid
points (`model_east_finer_km`, `model_north_finer_km`). Depth, deepening and
the pressure round the storm are measured as before, so a storm's own step
can still be checked against earlier runs. The report scores the finer
motion wherever it was measured, and reports of earlier runs come out
unchanged.

Step 1. A fourth set of swaps, `motion-narrowed`: 16 swaps, 34 steps a
pair, about 2,000 steps on the 60 first pairs. All with the rest free, and
each made a second time with the donor's additions taken from 3,000 km east
of the donor:

- block 1; blocks 1 and 2; blocks 1 to 3; blocks 1 to 4;
- the fine part of what blocks 1 to 4 add: everywhere the swap reaches,
  near the centre, away from it;
- block 9.

Four of these were made in earlier sets (blocks 1 to 4 and its control,
the fine part of blocks 1 to 4, block 9). They are made again here so that
they are scored by the finer motion with the rest, and so that they can be
checked against what they gave before.

**Steps 0 and 1 tried on two pairs, 8 December 2026.** The first two of
the first pairs (Bavi 2020 with Chan-hom 2020, Soudelor 2015 with Soulik
2006), 68 steps, about 8 minutes of one GPU. A check that it runs, not a
result.

- No storm was lost in any of the 68 steps.
- The 20 steps also made in earlier sets (each storm's own step, blocks 1
  to 4 with its control, the fine part of blocks 1 to 4, block 9) match them
  exactly, by every measure the earlier sets had.
- Motion by the centre placed between grid points stays within a grid step
  of motion by the grid point: 8 km apart typically eastward and 11 km
  northward, 26 km at most.

In these four storms the swaps do what the plan supposes. Motion builds up
as blocks are added from block 1, the fine part near the centre does nearly
all that the fine part does everywhere, and additions from elsewhere move a
storm a good deal on their own. Block 9's additions from elsewhere move
three of the four storms hardly at all eastward toward the donor, where the
donor's own take all four most of the way. Four storms settle none of it. The full run
(60 pairs, about 2,000 steps, 1.6 GPU-hours) waits for a go-ahead.

**Step 1 run in full, 8 December 2026.** The 60 first pairs, 2,040 steps,
83 minutes of one GPU (about 1.4 GPU-hours). Results in
`results/storm_signals/tropical-swaps-motion-narrowed.json` and
`-report.txt`.

Checks:

- The 600 steps also made in earlier sets match them exactly, by every
  measure the earlier sets had.
- The storm was lost in 8 of the 2,040 steps, in four pairs: three of block
  9's own swaps (the same three as in the first run), one of block 9's
  control, and four scattered among the others. No more than 3 of 120 are
  missing from any row.
- Motion by the centre placed between grid points stays within a grid step
  of motion by the grid point (10 km apart typically eastward, 11 km
  northward, 28 km at most).
- Near the centre and away from it add up to everywhere: 0.55 + 0.10
  against 0.65 eastward, 0.52 + 0.05 against 0.59 northward.

Motion over the next 6 hours, with the centre placed between grid points.
"Toward the donor" is the share of the way to the donor's motion; "the
donor's own" is the share of what set the donor's motion apart from other
storms, with the control taken out. 95% ranges in brackets.

| Additions swapped (rest free) | Toward the donor, east | Same, from 3,000 km east | The donor's own, east | Toward the donor, north | Same, from 3,000 km east | The donor's own, north |
| --- | --- | --- | --- | --- | --- | --- |
| block 1 | 0.11 | 0.07 | 0.12 (0.03 to 0.22) | 0.13 | 0.08 | -0.02 (-0.18 to 0.12) |
| blocks 1 and 2 | 0.23 | 0.13 | 0.28 (0.17 to 0.43) | 0.27 | 0.15 | 0.11 (-0.07 to 0.28) |
| blocks 1 to 3 | 0.46 | 0.18 | 0.55 (0.42 to 0.71) | 0.45 | 0.21 | 0.39 (0.17 to 0.60) |
| blocks 1 to 4 | 0.65 | 0.29 | 0.72 (0.60 to 0.87) | 0.58 | 0.27 | 0.55 (0.35 to 0.72) |
| blocks 1 to 4, the fine part | 0.62 | 0.29 | 0.65 (0.55 to 0.79) | 0.59 | 0.26 | 0.59 (0.38 to 0.76) |
| the fine part, near the centre | 0.55 | 0.26 | 0.55 (0.45 to 0.67) | 0.53 | 0.23 | 0.52 (0.33 to 0.66) |
| the fine part, away from the centre | 0.11 | 0.07 | 0.10 (0.08 to 0.13) | 0.09 | 0.05 | 0.05 (-0.01 to 0.10) |
| block 9 | 0.92 | 0.12 | 0.79 (0.51 to 1.14) | 0.91 | 0.14 | 1.10 (0.81 to 1.33) |

What it shows:

- **No one block sets the motion.** It builds up across blocks 1 to 4:
  0.12, 0.28, 0.55, 0.72 of the donor's own eastward motion, and -0.02,
  0.11, 0.39, 0.55 northward. Block 3 adds the most (about 0.27 each way),
  but the ranges of neighbouring rows overlap, and no block adds half of
  the whole.
- **It is set at the storm, in the fine part.** The fine part of what
  blocks 1 to 4 add carries about what the whole does (0.65 against 0.72
  eastward, 0.59 against 0.55 northward), and what lies within 200 to 400 km of
  the centre carries nearly all of that (0.55 and 0.52). Away from the
  centre carries 0.10 eastward and 0.05 northward.
- **What block 9 writes is the donor's own.** Its additions from elsewhere
  move the storm 0.12 and 0.14 of the way; the donor's own, 0.92 and 0.91.
  The same control takes the storm 0.46 of the way to the donor's
  deepening, but that is the storm being wiped out and not a deepening
  carried: with the control taken out block 9 still carries 0.91 of the
  donor's own deepening and 0.89 of its depth.
- **The finer centre changed little.** Shares by the grid point and by the
  centre placed between grid points differ by 0.03 at most, and the ranges
  northward are a little tighter. The coarse measure was not what limited
  the earlier runs.
- **Deepening, as a by-product.** Blocks 1 to 4 carry 0.28 (0.07 to 0.47)
  of the donor's own deepening, all of it in the fine part (0.29), most of
  it near the centre (0.22, range reaching 0), and none in block 1, blocks
  1 and 2 or blocks 1 to 3 on their own (0.08, 0.05, 0.16, all ranges
  reaching 0).

**The rule after step 1, and why I read it against units.** By its letter
the rule is met: the blocks up to block 3 carry three quarters of what
blocks 1 to 4 carry (0.55 of 0.72 eastward, 0.39 of 0.55 northward). But
the rule was badly put. A share that builds up block by block must pass
half somewhere, so it could only have failed at block 4. What it was
meant to ask is whether there is a narrow place, and there is not: three
blocks, each adding some, with some 4,000 units between them. Step 4
(units) is not worth its cost on this showing.

**What the result does not say.** That the motion sits in the fine part
near the centre is not evidence that the model moves a storm by what is at
the storm and not by the winds round it. To move a low is to lower the
pressure ahead of it and raise it behind, a fine pattern at the centre, and
that pattern is what these blocks may be building toward block 9. Blocks 1
to 4 see only their neighbourhood each, but four of them in a row reach
further, and how far is not known. So the swaps of additions say where in
the stream the motion is held, not which weather it was worked out from.
That is step 2's question, and step 1 leaves it open. It does weaken what I
expected in one respect: if the surroundings' winds were handed on as a
broad pattern for later blocks to use, the broad part or the part away
from the centre would carry something, and they carry almost nothing.

How far to trust it: one 6-hour step; 60 pairs whose motions are not far
apart (131 km eastward, 92 km northward, typically); one place standing in
for "elsewhere"; the fine part's split near and away was not run for each
block on its own; and "block 3 adds the most" rests on differences between
rows whose ranges overlap.

**Step 2 as built, 9 December 2026 (not yet run on the model).**

A fifth set of swaps, `weather-round-the-storm`. It swaps the starting
weather itself, before the model sees it, and nothing inside the model. The
recipient's step is taken from its own weather with some of it replaced,
round its centre, by the donor's from round the donor's centre. The windows
are the ones the earlier swaps use, laid on the weather's own grid: in full
out to 1,000 km, fading to nothing at 1,500 km; "at the storm" is in full
within 200 km and gone by 400 km; "round the storm" is the rest.

16 swaps, 34 steps a pair, about 2,000 steps on the 60 first pairs:

- all the weather within reach. If this does not bring the donor's motion
  across, the motion is set from further out than the swap reaches, or the
  swap is at fault;
- the weather at the storm;
- the weather round the storm, and the same from 3,000 km east of the
  donor;
- round the storm one kind of weather at a time, each with the same from
  3,000 km east: the winds low down (the surface to 850 hPa), at middle
  heights (700 to 400 hPa) and high up (300 hPa and above); the pressure
  and heights; the temperature; the moisture.

Two changes from the plan, and why:

- **The weather at the storm has no control.** The plan gave every swap
  one. But weather from 3,000 km east laid over the centre leaves no storm,
  so there would be nothing to measure. The same holds for all the weather
  within reach.
- **Those two are scored another way.** A storm that only loses what it
  would have done itself still scores about a half on "share of the way to
  the donor", which is why the controls are there. Without one, the
  recipient's change is set against two things together: what set its
  donor's motion apart from the other donors', and what set its own apart.
  A storm that takes on its donor's motion scores 1 and 1; one that only
  loses its own, 0 and 1; one left alone, 0 and 0. This leans on partners'
  motions being unrelated, which they are on the first pairs (r = -0.04
  eastward, -0.18 northward). It will not serve for deepening on those
  pairs, where partners were chosen to be opposite (r = -0.90).

The rule after step 2 reads on these: stop if neither the weather at the
storm (the donor's share, scored without a control) nor the weather round
it (with the control taken out) carries more than about 0.2 of what set the
donor's motion apart.

How a step is measured: the storm's start is found in the swapped weather,
not the recipient's own, so a storm given its donor's core is followed
from where that core lies. The donor's centre is laid on the recipient's,
grid point on grid point.

What is checked on the model before any result is kept: the first storm of
each call is given back its own weather through the same path, and the run
stops if its pressure after the step differs by more than 1 Pa. Tested
here on made-up weather: the donor's weather lands centre on centre, across
the grid's seam, in the chosen kinds only; at the storm and round it add up
to all within reach; and the scoring tells a storm that follows its donor
from one that only loses its own. Not tested here: handing the changed
weather back to the GPU, which this machine cannot run.

What could mislead, known before it is run:

- Weather swapped in part is out of balance: winds without the pressure
  that goes with them, a core in surroundings it did not grow in. The model
  may answer the imbalance and not the weather.
- Partners are up to 5 degrees of latitude apart, and the weather is laid
  across point for point, so it arrives at a slightly different latitude.
- Weather 3,000 km east at the same latitude and season shares some of the
  broad flow with the donor's surroundings. Taking the control out then
  takes out some of what truly steers, so the shares round the storm are
  on the low side.
- The six kinds are swapped one at a time. If motion needs two of them
  together, the single swaps will each show little and their sum will fall
  short of the whole.

**Step 2 tried on two pairs, 9 December 2026.** The first two of the first
pairs (Bavi 2020 with Chan-hom 2020, Soudelor 2015 with Soulik 2006), 68
steps, 9.5 minutes of one GPU. A check that it runs, not a result.

- The check on the model passed: a storm given back its own weather through
  the swap's path stepped to the same pressure.
- No storm was lost in any of the 68 steps, and each storm's own step
  matches the motion run exactly.
- The donor's weather lands where it should. With all the weather within
  reach swapped, each storm starts as deep as its donor was, to 0.1 hPa
  (28.6 against 28.7, 31.2 against 31.1). At the storm and round it add up
  to that (21.0 + 7.6). The centre at the start is on the same grid point
  in every swap.
- Only the chosen kinds are swapped. Winds, temperature or moisture swapped
  round the storm leave its depth at the start as it was, to 0.0 hPa;
  pressure and heights alone change it by exactly what all the weather
  round the storm does.

In these four storms, all the weather within reach brings most of the
donor's eastward motion across for one pair (111 of 122 km, 139 of 122) and
under half for the other (27 and 29 of 63), and under half of the
northward motion where that differs (75 and 110 of 249 km). The weather
round the storm does more of it than the weather at the storm. Weather
from 3,000 km east moves a storm a good deal on its own (124 km in one
case), so the controls will matter. Four storms settle none of it.

The trial took about two minutes longer than the motion trial of the same
size. If that is the swap and not the model's slow start, the full run is
nearer 2.5 GPU-hours than the 1.6 planned; a call of 15 pairs would then
take about 45 of the 50 minutes a call is allowed. Each pair is stored as it
finishes and a run started again skips the pairs already stored, so a call
cut off would cost minutes, not results.

Whether the GPU was given back after the trial could not be checked from
here (the login to Sophia had lapsed); it is given back by itself about
three minutes after a call ends.

**Step 2 run in full, 9 December 2026.** All 16 swaps between the 60 first
pairs, both ways: 2,040 steps in 86 minutes, about 1.4 GPU-hours. Each call
of 15 pairs took 21 minutes, well inside the 50 allowed, so the trial's
extra two minutes were the model's slow start and not the swap.

The checks:

- Each storm's own step matches the motion run exactly (120 steps, largest
  difference 0.0).
- The storm was lost in 8 of 2,040 steps, none of them in the two swaps
  scored without a control, and at most 2 of 120 in any one row. Four are
  Yagi 2006.
- With all the weather within reach swapped, every storm starts as deep as
  its donor was (typically to 0.03 hPa, 0.33 at worst). Winds, temperature
  or moisture swapped round the storm leave its depth at the start exactly
  as it was. The centre at the start is on the same grid point in all
  1,920 swapped steps.

What the swapped weather does to the motion over the next 6 hours, with the
centre placed between grid points (on grid points the shares differ by 0.04
at most). The first two rows have no control and are scored by how much of
what set the donor's motion apart the recipient takes on, beside how much
of its own it loses. The rest are scored with the control taken out.

| Weather swapped | Eastward | 95% range | Northward | 95% range |
|---|---|---|---|---|
| All within reach: the donor's taken on | 0.69 | 0.53 to 0.79 | 0.61 | 0.45 to 0.76 |
| All within reach: its own lost | 0.81 | 0.75 to 0.90 | 0.73 | 0.61 to 0.85 |
| At the storm: the donor's taken on | 0.35 | 0.27 to 0.42 | 0.23 | 0.13 to 0.34 |
| At the storm: its own lost | 0.46 | 0.38 to 0.53 | 0.50 | 0.37 to 0.63 |
| Round the storm, all kinds | 0.25 | 0.13 to 0.40 | 0.37 | 0.19 to 0.54 |
| Round the storm, the winds low down | 0.02 | -0.03 to 0.08 | 0.09 | 0.02 to 0.17 |
| Round the storm, the winds at middle heights | 0.10 | 0.03 to 0.17 | 0.18 | 0.08 to 0.27 |
| Round the storm, the winds high up | 0.00 | -0.03 to 0.05 | 0.07 | -0.01 to 0.14 |
| Round the storm, the pressure and heights | -0.06 | -0.12 to 0.01 | 0.01 | -0.15 to 0.15 |
| Round the storm, the temperature | 0.00 | -0.04 to 0.02 | 0.05 | 0.01 to 0.08 |
| Round the storm, the moisture | 0.02 | -0.01 to 0.05 | 0.01 | -0.01 to 0.04 |

What it says:

- The weather within 1,000 km at the start carries about two thirds of
  what sets one storm's next 6 hours of motion apart from another's (0.69
  eastward, 0.61 northward), and a storm given it loses about three
  quarters of its own. The rest is not in this weather: it is further out,
  or in where the storm is (partners sit up to 5 degrees of latitude
  apart), or lost to weather that no longer fits together at the join.
- The weather at the storm and the weather round it each carry a part, and
  the parts add up to the whole: 0.35 and 0.25 eastward against 0.69, 0.23
  and 0.37 northward against 0.61. Neither is most of it.
- Of the kinds of weather round the storm, the winds at middle heights
  carry the most, and it is not much: 0.10 eastward, 0.18 northward. The
  pressure and heights swapped without their winds carry nothing, which is
  what the tropics should give, where pressure settles to the wind and not
  the wind to pressure. Temperature and moisture carry next to nothing.
- Northward the six kinds add up to the whole (0.41 against 0.37).
  Eastward they fall short (0.08 against 0.25). That is what motion
  needing kinds together would look like, though the ranges are wide enough
  that it may be chance.

Against the rule for this step: both the weather at the storm and the
weather round it pass 0.2 in one direction and reach it in the other, so
the study goes on to step 3.

Against what I expected: I said the surroundings' winds at middle heights
would set most of the motion. They are the largest single kind, and that
is all. As much of the motion comes from the weather within 200 to 400 km
of the centre as from everything out to 1,000 km. This fits step 1, which
found the model holds a storm's motion in fine structure at the storm.

How far to trust it:

- "The weather at the storm" is not only the storm's own shape. It is also
  the broad flow where it passes over the storm, and this swap cannot tell
  the two apart. The usual estimate of steering also averages the wind
  over the storm, so this result does not yet say the model steers a storm
  differently from the usual estimate.
- The control still shares broad flow with the donor's surroundings: with
  weather from 3,000 km east a storm goes 0.23 (eastward) and 0.31
  (northward) of the way to its donor's motion. Taking that out takes out
  some true steering, so the shares round the storm are low if anything.
- Weather from elsewhere put round a storm is a rough thing to do to it:
  it changes the storm's deepening over the step by 22 hPa typically,
  against 9 hPa for the donor's weather. The motion is disturbed about
  equally by both (66 and 56 km typically), so the controlled shares for
  motion stand, but nothing should be read from this set about deepening.
- One 6-hour step, 60 pairs of like storms, ERA5's storms.

What it changes in step 3: the test outside the model should not be one
steering estimate against the usual one. It should ask how well a real
storm's motion is told by the wind near it (within about 400 km) against
the wind further out (to 1,000 km), layer by layer, since that is the split
the model's own motion shows. Whether the weather at the storm matters
through the storm's shape or through the flow across it needs one more
small set of swaps (the same weather at the storm, its average swapped
apart from what is left), and is not needed before step 3.

**Step 3 built and run, 9 December 2026.** It needed no cluster. The
recordings gathered for stage 2 already hold each storm's starting weather
averaged by distance from the storm, and the storm-states hold what the real
storm went on to do, so the test is a new report run here in a minute
(`fcn3_interp/steering_report.py`, estimates in `fcn3_interp/steering.py`).

What is tested: 457 tropical storm-states, each estimate fitted on the 294
usable ones from 2005 to 2015 and scored on 157 from 2017 to 2021 (99
storms). An estimate is the wind's eastward and northward parts averaged
over one ring round the storm (within 200 km, 200 to 500 km, 500 to 1,000
km) and over some heights: the usual estimate's 850 to 300 hPa, or one layer
(low, middle, high, split as in step 2). Each is scored alone and with the
storm's motion over the past 12 hours. The figure is the share of the
spread in the real storm's motion that is told on the test storms.

| Told by | East, 6 h | North, 6 h | East, 24 h | North, 24 h |
|---|---|---|---|---|
| The storm's motion over the past 12 hours | 0.89 | 0.75 | 0.80 | 0.58 |
| The usual estimate (850 to 300 hPa, 200 to 1,000 km out) | 0.88 | 0.75 | 0.88 | 0.66 |
| The same winds within 200 km | 0.72 | 0.60 | 0.68 | 0.54 |
| The same winds 200 to 500 km out | 0.88 | 0.77 | 0.85 | 0.68 |
| The same winds 500 to 1,000 km out | 0.80 | 0.62 | 0.84 | 0.57 |
| The winds at middle heights 200 to 500 km out | 0.86 | 0.73 | 0.83 | 0.64 |
| Every layer at every distance, together | 0.89 | 0.80 | 0.87 | 0.71 |
| The model's own storm over its 6-hour step | 0.88 | 0.61 | 0.83 | 0.59 |
| The usual estimate with past motion | 0.92 | 0.83 | 0.88 | 0.70 |
| Every layer at every distance with past motion | 0.92 | 0.85 | 0.88 | 0.72 |
| The model's own storm with past motion | 0.93 | 0.81 | 0.86 | 0.67 |

What it says:

- Nothing beats the usual estimate. The wind 200 to 500 km out does as well
  as it (0.00 eastward, +0.02 northward at 6 hours, ranges either side of
  nought). The wind within 200 km does worse (-0.16, -0.15) and so does the
  wind 500 to 1,000 km out (-0.08, -0.12).
- The winds at middle heights carry nearly all of it. The low and the high
  winds alone tell half as much or less.
- Letting every layer at every distance count for itself gains a little
  northward (+0.06, range 0.02 to 0.10, at 6 hours; +0.04, -0.00 to 0.10,
  at 24) and nothing eastward. Once the storm's past motion is known the
  gain is +0.02 with a range either side of nought. That is one of eight
  such comparisons, so it may be chance, and forecasters already hold that
  the best layer varies from storm to storm.
- The model's own storm tells the real storm's next 6 hours no better than
  the usual estimate fitted to past storms: the same eastward, worse
  northward (-0.13, range -0.28 to -0.03), and no different once past
  motion is known.
- The model's own motion is told as well by the usual estimate (0.82
  eastward, 0.54 northward) as by every layer at every distance together
  (0.83, 0.55).

Against what I expected: this is what I expected. The model moves a storm
by the winds at middle heights round it, as forecasters do, and nothing
found in steps 1 and 2 gives a better estimate of a real storm's motion
than the one already in use.

How step 2 and step 3 fit together: step 2 found the weather at the storm
carries as much of the model's motion as the weather round it. Step 3 finds
the wind within 200 km tells real motion worse than the wind further out.
They do not conflict. In real weather the wind at a storm and the wind
round it go together, so either tells most of the motion; only a swap pulls
them apart. And the wind within 200 km of the track's centre, in ERA5, has
some of the storm's own wind left in it wherever ERA5 puts the storm off
the track (32 km typically, 72 km for one storm in ten), which blurs it.

How far to trust it:

- 157 test storm-states from 99 storms. A difference in share of about
  0.05 can be seen; a smaller one cannot.
- The fits are weighted sums. Stage 2 found that fits that may bend did no
  better on motion.
- The model's own motion is measured on grid points 25 km apart, from
  ERA5's centre and not the track's, over one step. That is a coarse
  measure beside a typical northward motion of 50 km, and it is not a test
  of the model's forecasts of track, which are judged over days.
- The years 2022 to 2024 are still unopened. There is nothing here worth
  spending them on.

Where this leaves motion: the model's handling of a storm's next 6 hours
of motion is found (built up over blocks 1 to 4, held in fine structure at
the storm, written by block 9, worked out from the weather within 1,000 km
and most from the winds at middle heights) and it holds nothing that can be
taken out and used in place of what forecasters have. The work on motion
stops here (decided 9 December 2026). If the model has learned something about track that
forecasters lack, it is more likely in how it carries the broad flow
forward over days than in how it moves a storm in one step, and that is a
different study from this one.

## 6. What could mislead

- **Reading the storm's strength, not its future.** A strong storm looks
  different from a weak one in every channel. The targets are changes, and
  present strength is among the known predictors the signal must beat.
- **Too many numbers, too few storms.** Ten blocks of 641 channels in 12
  regions is 7,692 numbers a block. The fits are held back hard, scored only
  on held-out storms, and compared with the shuffled fit.
- **A signal that is present but unused.** Stage 3 exists for this.
- **The model's truth is ERA5.** For tropical deepening the signal is about
  ERA5's storm. The best-track version of that target is the only one that
  touches the real storm, and it is the long shot.
- **Twenty-four hours is not one step.** A reading of the 24-hour outcome
  from one step's internals shows the information is there, not that the
  model computes the outcome. The 6-hour targets are the main ones.
- **One straight line may not be the right shape.** If stage 2 finds
  nothing, the fallback is to swap one block's output between paired storms,
  as the Sun study did, before concluding there is nothing.
- **Analyses thought of after seeing results** will be labelled as such.

## 7. What it needs

| Stage | Model steps | Estimate |
|---|---|---|
| Pilot | about 900 | about 1.5 GPU-hours: the trial recorded a storm-state in about 5 seconds, fetch included |
| Stage 2, all three targets | 10,000 to 20,000 | 15 to 30 GPU-hours at the trial's speed |
| Stage 3 | a few thousand | under 5 GPU-hours |
| Stage 4 | a few thousand | under 5 GPU-hours |

The storm check measured a fetch at about 15 seconds; the recording trial
managed a fetch and a step together in about 5. The pilot will show which
holds over hundreds of storm-states.

To build: the larger draw of storm-states, the recording of averages round a
storm, the fits and their comparisons, and the push along a direction. The
case finders, the storm follower, the single-step job, the Sophia setup and
the unit tools carry over.

## 8. Still to confirm

- That the storm's centre on the model's internal grid falls in the inner
  ring. The internal grid is rebuilt from its definition, and the inner ring
  is only a few grid points across.
- How much one step differs between draws of the model's noise, on 10 to 20
  storm-states, before single recordings are trusted.
- That recording ten blocks fits in the 20 GB of headroom on a 40 GB GPU.
- Whether gradients fit now that decoding is done in batches. The paper says
  they do not on 80 GB; if they do, they would shorten stage 3.

## 9. Order of work

1. Stage 0 finishes; read the verdict. **Decision point.**
2. Locally, with tests on a toy model: storm-states, recording, fits.
3. Pilot. **Decision point.**
4. Stage 2. **Decision point: is there anything that adds to what is known?**
5. Stages 3 and 4, for whichever targets passed.

GPU runs start only with the user's go-ahead.

## Changes after review, 2 December 2026

An outside review of the plan and the code led to these changes, made before
any recording was scored.

- **Winter deepening is now the main target**, and tropical track a test of
  the method. Over one 6-hour step a tropical storm's motion is close to the
  steering wind, so a new finding there is unlikely.
- **Three questions were added**: what stands in for the inputs the model
  lacks, how the work is divided between global and local blocks, and what
  differs between storms the model gets right and storms it misses.
- **The comparisons were strengthened**, as in stage 2: known measures, a
  reading that may bend, the model's own forecast, and 20 shuffles.
- **Stage 3 no longer pushes along a reading's weights.**
- **Deepening is measured as depth below surroundings**, not central
  pressure. The atmosphere's twice-daily tide moves pressure by a
  hectopascal or two in the tropics, as much as a tropical storm deepens in
  six hours in ERA5. This also changes the storm check's single-step
  comparison.
- **The storm check's single steps now leave out storms with no centre.**
- **The years were moved** to fit what the model's two accounts agree on.
- **Fits may be held back harder**, and the report marks any fit that wanted
  more or less than was tried.

A second round of review the same day added these.

- **ERA5's own deepening is now an outcome.** The plan scored winter
  deepening against ERA5's depth below surroundings, but the code had only
  the case finder's raw central pressure. A CPU job now stores ERA5's
  pressure round each storm at the start and 6 and 24 hours on, and the
  deepening is measured there, near where the reference track puts the
  storm.
- **Every reading is given the storm's own record**, the blocks included, so
  that no reading is ahead for knowing what the storm did before.
- **A direct test of "new" was added**: for each block, the share it
  accounts for of what the best outside reading leaves unexplained.
- **Two known measures were added for winter storms**: the size of the
  temperature contrast in any direction, and the inflow of moist air from
  the south-east.
- **The recorded pressure reaches 1,700 km from the storm**, up from 1,300,
  so a fast winter storm's surroundings are whole after the step.
- **Shuffles are made storm by storm**, and scores are given for tropical
  storms within and beyond 30 degrees of the equator.

One caution carried forward: a reading that may bend judges two states by
how far apart all their numbers are, so with hundreds of numbers it bends
little. Among the outside readings it is the known measures that it serves.

Kept as it was, against the review: tropical storm-states poleward of 30
degrees are not removed. They are tropical by the best-track record, and a
storm turning into the mid-latitude flow is where track becomes hard.
Latitude is in the storm's own record, which every reading must beat; scores
are also given separately for the two latitude bands.

## Pilot results, 2 December 2026

The pilot recorded one model step from 431 winter and 457 tropical
storm-states (about 300 of each to fit on, 129 and 158 to test on). The full
tables are printed by `signal_report`; skill is the share of an outcome's
spread accounted for on held-out storms. Ranges in brackets are 95%
intervals from resampling the test storms.

### What it shows

**Winter storms: nothing inside the model says more about deepening than
what is known outside it.** With deepening measured as depth below the
surroundings, the best block and the known measures score the same over 24
hours (0.65 against 0.63; difference +0.02, −0.08 to +0.12). Over 6 hours
the model's own forecast reads ERA5's deepening at 0.69 and no block gets
past 0.42.

**The blocks do say more about the storm's central pressure a day ahead, and
the reason is the surroundings.** The reference track's 24-hour pressure
change is read at 0.75 from block 5 against 0.61 from the known measures
(+0.14, +0.05 to +0.26). Splitting that change into the storm's depth and
the pressure of its surroundings shows where the gain is:

| Read from | Depth below surroundings, 24 h | Pressure of the surroundings, 24 h | Pressure of the surroundings, 6 h |
|---|---|---|---|
| Known measures and record | 0.63 | 0.31 | 0.15 |
| Starting weather and record | 0.54 | 0.31 | 0.13 |
| Best block | 0.65 (block 3) | 0.56 (block 5) | 0.53 (block 5) |

The blocks know where the broad pressure field is heading, most of all from
block 5 on, which is one of the two blocks that look at the whole globe.
Time of day and season do not account for it (adding them to the known
measures moves 0.15 to 0.17). Two explanations remain, and neither is about
storms. The outside readings see only the weather within 1,000 km, while a
block's output at a point has drawn on weather much farther away. And the
later blocks hold the model's forecast of the pressure field, which the
"model's own forecast" reading does not include: it has only the storm's
deepening and motion.

**Tropical storms: the model's own deepening takes shape in blocks 6 to 8.**
A block's reading of the deepening the model goes on to forecast is flat at
about 0.30 through block 5 and jumps to 0.47 to 0.50 at blocks 6 to 8
(block 7 against block 5: +0.19, +0.10 to +0.30), where the outside readings
reach 0.20. This is the one place the pilot points to a location in the
model. It concerns the model's forecast, not what the storm did.

**Tropical deepening as it happened: no.** The change in best-track wind is
read worse from every block (at best 0.16 at 6 hours, 0.29 at 24) than from the
storm's own record and the known measures (0.35 and 0.40). ERA5's deepening
over 24 hours is read as well from block 0 as from any later block (0.47 to
0.49), as well from the starting weather (0.47), and better from the
model's own forecast (0.54), so nothing is added inside.

**Track: readable everywhere, a little better inside over 24 hours.** At 6
hours every reading of a tropical storm's motion scores 0.8 to 0.9, inside
the model or out. Over 24 hours the blocks lead by a little (northward: 0.82
against 0.75, +0.07, +0.03 to +0.11), from the first few blocks on, so there is
no one place where the motion is worked out.

### How far to trust it

- **The recording is coarse.** A block's reading recovers only about half of
  the model's own 6-hour deepening (0.54 winter, 0.50 tropical). The averages
  over quarters of rings 200 km and wider lose the storm's core, so a signal
  that lives there would not be seen.
- **More storm-states of the same kind would not change the picture.**
  Fitted on 75, 150, 225 and 302 winter states, the block and the known
  measures rise together (24-hour pressure change: 0.68 to 0.75 against 0.56
  to 0.61).
- **The best block is picked on the test storms**, which flatters it a
  little. The final years, 2022 to 2024, are untouched.
- **"By luck alone" is the highest of 20 shuffles**, and shuffled fits
  scatter widely (standard deviation about 0.13), so values up to about 0.15
  are no cause for concern.
- The last block reads everything worse than the blocks before it. Its
  output is about ten times larger than theirs; why that hurts the reading
  is not known.

### What it cost, and what went wrong

About 2 GPU-hours on Sophia, model loads and one failed call included (8
seconds a storm-state against the 5 expected), and a few minutes on Crux. The recordings take
0.6 MB a state. Fetching ERA5 was the trouble: kept on disk it took about
half a gigabyte for every start time, 410 GB in a day, and put the project
over its 1 TB on Eagle, which stopped the pilot at 741 of 888 and the storm
check with it. Fetched ERA5 is now thrown away after use on the clusters.

### Decision point

Running the same recording on ten times the storms is not worth its cost:
the comparison would stay unfair in the same way and the recording would
stay too coarse. Before any larger run:

1. Make the outside readings a fair match: give them the weather out to
   about 2,500 km, and add the model's forecast of the surroundings to its
   own forecast. If the winter gain goes, it was the wider view.
2. Record finer near the storm's centre, so the reading can recover the
   model's own deepening; until it can, "nothing is there" cannot be told
   from "the recording missed it".
3. Take the tropical finding to stage 3: swap blocks 6 to 8 between paired
   storms and see whether the model's deepening follows.

## Results after re-recording, 2 December 2026

The same 888 storm-states were recorded again with the two changes the
decision point asked for: the view widened to 2,500 km, with the model's
forecast sampled in the same places as the starting weather and the blocks;
and 49 points added over the storm's core. Skill and the ranges in brackets
mean what they did above.

### The three questions, answered

**1. Was the winter gain only a wider view? No. It was the model's own
forecast showing through.** Given the weather out to 2,500 km, the starting
weather still reads ERA5's change in the pressure round a winter low at only
0.25 over 6 hours and 0.34 over 24, no better than the known measures (0.22,
0.33). What reads it well is the model's own storm: the four numbers saying
what its storm did in the step read ERA5's change at 0.79 over 6 hours and
0.67 over 24. Block 5 reads it at 0.55 and 0.60, which is below the model's
own storm (-0.25, -0.35 to -0.16, over 6 hours; -0.07, -0.18 to +0.02, over
24). So from block 5 on the blocks hold part of the forecast the model is
about to give, and nothing beyond it. The step up at block 5 is real (reading
the model's own change round the storm: 0.48 at block 4, 0.63 at block 5;
+0.15, +0.07 to +0.24), and block 5 is one of the two blocks that see the
whole globe.

With the model's forecast as a fair rival, the other winter gains go too:

| Winter outcome | Best block | Best reading from outside the model | Difference |
|---|---|---|---|
| Change in central pressure, 24 h | 0.74 (block 5) | 0.72, the model's own storm | +0.02 (-0.06 to +0.09) |
| Deepening, 24 h | 0.64 (block 3) | 0.63, known measures | +0.02 (-0.07 to +0.10) |
| Deepening, 6 h | 0.43 (block 4) | 0.67, the model's own storm | well below |
| Eastward motion, 24 h | 0.78 (block 9) | 0.77, the model's forecast weather | +0.01 (-0.02 to +0.04) |
| Northward motion, 24 h | 0.72 (block 6) | 0.70, the model's forecast weather | +0.02 (-0.03 to +0.07) |

**2. Did recording the core finely let a reading recover the model's own
deepening? No, and the earlier diagnosis was wrong.** The best block reads
the model's own deepening at 0.57 in winter (0.54 before) and 0.49 in the
tropics (0.50 before). The core points add nothing: the rings out to 1,000
km alone do as well as everything together (winter block 4: 0.54 against
0.57; tropical block 7: 0.50 against 0.48). Two checks on the model's
finished forecast, where the answer is known to be, show what the limit is:

- Read from the forecast's change from the start, sampled in the same
  places, the model's own deepening comes out at 0.45 to 0.49 in winter and
  0.37 to 0.51 in the tropics. The model's own output read this way does no
  better than the best blocks. About 0.5 is the most this kind of reading
  gives at this size, so the tropical blocks 6 to 8 are at the ceiling, not
  half-way to it.
- Six numbers taken from the forecast (the lowest pressure in the core, the
  pressure at its middle and the pressure of the far ring, before and after)
  read the tropical deepening at 0.84. All 4,968 numbers of the forecast read
  it at 0.20. In winter the six numbers give only 0.31, because a winter low
  commonly moves more than 100 km in a step and some move more than 300, out
  of a core that reaches 150 km from where the storm started.

So there are two limits, and neither is how finely the core is sampled. The
places are fixed where the storm starts, while deepening is measured where
the storm goes, and "the lowest of these points" is not a weighted sum of
them. And there are thousands of numbers to weigh with 300 storm-states to
learn the weights from.

**3. Does the tropical step at blocks 6 to 8 hold? Yes.** The model's own
6-hour deepening is read at 0.23 to 0.29 from blocks 0 to 5, at 0.45, 0.48
and 0.49 from blocks 6, 7 and 8, and at 0.37 from the last. Block 7 is ahead
of block 5 by +0.19 (+0.10 to +0.29), and block 8 ahead of the starting
weather by +0.28 (+0.15 to +0.41). The step is the same whichever part of
the sampling is used. This is where the model's tropical deepening takes a
readable shape: in the three local blocks after the second block that sees
the globe.

### What else it shows

- **Nothing inside reads what really happened to a tropical storm better
  than the model's forecast does.** ERA5's deepening over 6 hours: the
  model's own storm 0.49, no block above 0.25 (-0.25, -0.39 to -0.13). Over
  24 hours: 0.55 against 0.49 (-0.05, -0.19 to +0.08). The best-track change
  in strength is read worse from every block (0.04 to 0.09 over 6 hours, 0.18
  to 0.26 over 24) than from the storm's own record and the known measures
  (0.30 to 0.40).
- **The pressure round a tropical storm is the daily tide, and the model
  has it from the first block.** The change over 6 hours in the pressure
  round a tropical storm is read at 0.84 from the local time of day alone
  (0.83 for ERA5's), at 0.84 to 0.86 from blocks 0 to 4 and 0.92 to 0.94 from
  blocks 5 to 8, and ERA5's is read at 0.99 from the model's own storm. This
  is the atmosphere's twice-daily pressure tide, which the model forecasts
  almost exactly. It belongs with the Sun study and says nothing about
  storms. In winter the time of day adds little (0.28 to 0.34).
- **Track** is read at 0.86 to 0.92 from everything over 6 hours. Over 24
  hours the model's forecast weather matches the best block (0.91 and 0.91
  eastward, 0.80 and 0.81 northward).

### Where this leaves the study

At this size, reading the blocks has found nothing about a storm's real
future that the model's forecast does not already give, in either
population. That is a limit of this reading at this size and not proof that
nothing is there: the reading cannot yet recover even the model's own
deepening from the model's own output. What it has found is where to look.
Tropical deepening takes shape in blocks 6 to 8, and the pressure field
round a storm is set at block 5.

Recording ten times the storms the same way is still not worth its cost.
Three things are, in this order:

1. **Stage 3 on tropical blocks 6 to 8.** Swap those blocks' outputs between
   paired storms and see whether the model's deepening follows. This tests
   whether the blocks do the work, and does not depend on any reading. It is
   not built yet; about a hundred pairs is under one GPU-hour.
2. **Ask what in the starting weather those blocks respond to**, by changing
   the weather round a storm (drier air aloft, more shear, a warmer boundary
   layer) and measuring the deepening that blocks 6 to 8 produce. This is
   the step that could yield something usable outside the model.
3. **Make the reading honest before using it again**: show the ceiling (the
   model's own forecast change, read the same way) beside every block, and
   give it fewer numbers, summaries of the 641 channels in place of all of
   them.

### What it cost

One hour and 19 minutes on one Sophia GPU for all 888 storm-states (5.3
seconds each, nothing failed), and three and a half minutes on Crux to
gather. The recordings take 2.3 MB a state, 2.0 GB in all, and each gathered
file is 1 GB. The project stands at 720 GB of its 1 TB on Eagle.
