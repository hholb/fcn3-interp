# Sun intervention: first results and follow-up paths

Written 2026-11-23, from the `one_step` experiment run the same day, and
extended over the next day with two follow-up analyses of the same forecasts
two further experiments, `nightless` and `block_swap`, and a measurement
inside three of the model's blocks. The
design and the proposed thresholds are in
[sun-intervention.md](sun-intervention.md). An illustrated version is
[sun-intervention-results.html](sun-intervention-results.html).

## Summary

FourCastNet3 uses the Sun channel causally, and what it does with it looks
like heating a state that persists, not telling the time.

- Moving the Sun moves the daily temperature cycle with it (slope 1.05), with
  a response eleven times larger over land than ocean that decays with height.
- The response follows sunlight summed over the coming 6 hours far better
  than the Sun's position at the input instant, so the model accounts for
  where the Sun goes during the step.
- The cycle does not move rigidly. Part of it stays at its true phase, and
  that part matches the input state's own cycle. A model that relabeled the
  state to the fake time would not leave it behind.
- The split holds variable by variable: at the land surface 60 % of the daily
  cycle moves with the Sun, at 500 hPa 5 %, and over ocean almost none.
- Where it is dark under both clocks, the response is small but not zero, at
  3 to 16 % of the sunlit response. It is not leakage from nearby daylight and
  it is not a reset of the weather. A small part of it fits the model pacing
  how fast the night cools by the Sun; most of it is unexplained.
- The model reads the Sun from the whole globe, not place by place. Removing
  the Sun's night-time values cools sunlit land far away by about 1 K, and the
  response in the dark persists when the Sun input there is made identical.

- Inside the model, three of the ten processing blocks carry almost all of the
  Sun's effect: two that work on whole-globe patterns and one local block. The
  whole-globe blocks carry most of the response in the dark.

- Inside those blocks, the Sun arrives as its raw whole-globe pattern, and one
  nonlinear step turns it into something much closer to daylight. In two of
  the three blocks about three hidden units out of 1,354 carry the change.
- Those units are readable. Between them the three blocks follow the Sun at the
  start, middle and end of the forecast step. Some units switch on with
  daylight, some only over land, and some only at night, and the ones in the
  later blocks write mostly to the model's surface and lowest-level channels.
- Swapping the units' activity confirms two of them as causes: one unit in
  block 4 carries 27 % of the sunlit-land response and one land-only unit in
  block 5 carries 15 %. The 18 units we followed carry about 60 % between them.
  The night units carry almost nothing, and block 0's two leading units work
  as a pair whose large effects cancel.
- How concentrated the Sun's effect is depends on the block. In block 4 a
  single unit carries most of it. In block 0 it takes 8 to 32 units that partly
  cancel one another. In block 5 it takes over a hundred units for sunlit land
  and about five hundred for the response in the dark, which is spread thinly
  across the block.

These are results from single forecast steps.

## What was run

- **Model:** `nvidia/fourcastnet3` through Earth2Studio at commit `0083dc7`,
  on Modal H100s, in bf16 with the compiled convolution kernels.
- **Forecasts:** 864 single 6-hour steps. 96 starts (every hour of 15 January,
  April, July and October 2020, from ERA5) under 9 Sun clocks: the true Sun,
  and the Sun moved by ±1, ±3, ±6, +12 and +24 hours.
- **Pairing:** one ensemble member, with the same noise seed under every
  clock, so each difference from the control is the effect of the Sun alone.
- **Kept:** nine fields thinned to 1°.

Facts measured on the model before the run:

| Fact | Result |
|---|---|
| Packaged config | no positional or grid input, Sun channel on, 10 blocks |
| Auxiliary inputs → latent channels | 12 → 36, so the Sun has 3 latent channels |
| Speed | 1.03 s per step |
| Same seed, run twice | identical |
| Different seed | up to 17 K apart in 2 m temperature at single points after one step |
| Our solar geometry vs the model's | within 0.005 in cosine zenith |

## Results

### Against the planned checks

| Check | Proposed threshold | Measured | Reading |
|---|---|---|---|
| Control daily cycle vs ERA5 | amplitude within 30 %, phase within 1.5 h | amplitude ratio 1.00, phase 0.1 h late | passes |
| Phase slope | 0.8 to 1.2 | 1.05 | driven by the Sun |
| Placebo, 24 h shift | under 5 % of the 6 h response | 0.03 K against 5.6 K | passes |
| Opposite shifts | opposite sign | opposite phase, equal size | passes |
| Summed daylight vs instantaneous Sun | summed correlates better | 0.69–0.77 against 0.24–0.28 | model advances the Sun |
| Land/ocean ratio at 2 m | above 3 | about 11 | passes |
| Decay with height | monotone | see below | passes |
| Dark-land share of lit-land response | under 10 % heat source, over 30 % clock | 3 to 16 % | near the heat-source band |

The thresholds were proposals and had not been agreed before the run.

### The daily cycle under a moved Sun

Land 2 m temperature, traced across the 24 start hours of each day.

| Sun moved ahead | Cycle advance | Amplitude ratio |
|---|---|---|
| −6 h | −4.68 h | 1.43 |
| −3 h | −2.48 h | 1.25 |
| −1 h | −0.88 h | 1.09 |
| +1 h | +0.95 h | 0.91 |
| +3 h | +3.29 h | 0.74 |
| +6 h | +8.22 h | 0.76 |
| +12 h | −8.98 h | 1.35 |
| +24 h | 0.00 h | 1.00 |

A cycle that simply moved with the Sun would advance by exactly the shift and
keep its amplitude. Instead the cycle grows when the Sun is moved back and
shrinks when it is moved ahead, and overshoots at +6 hours.

That pattern is what two superposed cycles produce: one that moves with the
Sun and one that stays put. Fitting each shifted cycle as
`stays + (1 − stays) × moved`, with one complex number for the part that
stays:

| | Value |
|---|---|
| Size of the part that stays | 0.43 of the undisturbed cycle |
| Its lag behind the undisturbed cycle | 5.7 h |
| RMS misfit of this model | 0.07 |
| RMS misfit of a cycle that moves rigidly | 0.50 |

The lag was not imposed. Six hours is what the input state's own cycle would
show, because the input is six hours older than the output. So the part that
stays is consistent with the model carrying its input state forward and adding
heating that follows the Sun it is told about.

### Where the response is

RMS change in temperature over land after one step, in kelvin.

| Sun moved | 2 m | 1000 hPa | 925 hPa | 850 hPa | 700 hPa | 500 hPa | Ocean 2 m |
|---|---|---|---|---|---|---|---|
| ±1 h | 1.13 | 0.69 | 0.55 | 0.37 | 0.18 | 0.11 | 0.11 |
| ±3 h | 3.15 | 1.94 | 1.50 | 0.99 | 0.48 | 0.27 | 0.30 |
| ±6 h | 5.56 | 3.31 | 2.54 | 1.62 | 0.76 | 0.45 | 0.50 |
| +12 h | 7.42 | 4.23 | 3.18 | 2.00 | 0.92 | 0.53 | 0.60 |
| +24 h | 0.03 | 0.02 | 0.02 | 0.01 | 0.01 | 0.01 | 0.01 |

Values for ± shifts are averaged; the two signs agree to within 0.15 K.

### The dark test

RMS change in land 2 m temperature, in kelvin, where the Sun is up under
either clock against where it stays below twilight under both.

| Sun moved | Sun up under either clock | Dark under both | Share |
|---|---|---|---|
| −6 h | 5.59 | 0.40 | 7 % |
| −3 h | 3.34 | 0.37 | 11 % |
| −1 h | 1.25 | 0.19 | 15 % |
| +1 h | 1.24 | 0.20 | 16 % |
| +3 h | 3.34 | 0.38 | 11 % |
| +6 h | 5.74 | 0.41 | 7 % |
| +12 h | 7.50 | 0.19 | 3 % |
| +24 h | 0.04 | 0.02 | n/a |

A pure heat source would show nothing in the dark. The measured response is
small, but it is about ten times the placebo, so it is real.

## Follow-up results

Both analyses use the stored `one_step` forecasts and print in the report.

### The response in the dark

Dark land is grouped by how far the Sun stays below the horizon through the
step under both clocks. That depth is also the distance, in degrees of arc
(about 111 km each), to the nearest place that sees the Sun.

RMS change in land 2 m temperature, in kelvin. Opposite shifts are averaged.

| Sun moved | 0–6° | 6–12° | 12–20° | 20–30° | 30–45° |
|---|---|---|---|---|---|
| 1 h | 0.31 | 0.24 | 0.20 | 0.18 | 0.18 |
| 3 h | 0.53 | 0.44 | 0.38 | 0.36 | 0.38 |
| 6 h | 0.67 | 0.49 | 0.33 | 0.30 | n/a |

The response falls from the edge of night to about 12° and then levels off.
It is still there more than 3,000 km from any sunlit place, so it is not
leakage from neighbours.

We compared the change deeper than 12° with what two kinds of clock would do:

- **A clock on the state** resets the weather to the fake time. Its prediction
  is the forecast started at the fake time minus the one started at the true
  time.
- **A clock on the rate** leaves the weather alone and uses the Sun's position
  to pace the night-time cooling. Its prediction is the 6-hour change forecast
  from the fake time minus the 6-hour change forecast from the true time.

| Sun moved ahead | Model, mean (K) | Reset would give (K) | Share of a reset seen | Pacing would give (K) | Share of pacing seen | Match with pacing (r) |
|---|---|---|---|---|---|---|
| −6 h | −0.02 | +0.19 | 0.02 | +0.09 | 0.02 | 0.16 |
| −3 h | −0.14 | +0.57 | 0.02 | −0.77 | 0.08 | 0.36 |
| −1 h | −0.06 | +0.23 | 0.06 | −0.33 | 0.09 | 0.39 |
| +1 h | +0.06 | −0.23 | 0.06 | +0.33 | 0.11 | 0.42 |
| +3 h | +0.14 | −0.57 | 0.02 | +0.77 | 0.08 | 0.36 |
| +6 h | +0.02 | −0.19 | 0.02 | −0.09 | 0.02 | 0.12 |

"Share seen" is the regression slope of the model's change on the prediction,
place by place: 1 would be the full effect.

- **Not a reset.** Told the Sun is further ahead, the model warms the night
  slightly, where a reset would cool it. Only 2 to 6 % of a reset shows up.
- **Partly pacing.** For moves of 1 and 3 hours the change has the sign of the
  pacing prediction on both sides of the night, about a tenth of its size
  place by place, with a correlation near 0.4.
- **Mostly unexplained.** Pacing accounts for roughly 15 % of the variance.
  The rest has no consistent sign and is about the size of the response over
  ocean. It does not fade with distance, which points at the two blocks that
  work on whole-globe patterns; that is untested.

Cautions on the pacing reading: the prediction is built from forecasts of
different real weather, which adds noise and biases the slope toward zero, so
a tenth is likely an underestimate. It does not hold for 6-hour moves, where
few places stay dark under both clocks and most are at high latitudes.

### Removing the Sun's night-time values

The `nightless` experiment repeats the single steps with a Sun that carries no
information below the end of twilight: every such place is shown the same
value. It ran at the true time and with the Sun moved ±1 and ±3 hours, 480
forecasts from the same starts and noise as before. Daytime places keep exactly
the Sun input they had.

Change in 2 m temperature at the true time, night-less Sun minus true Sun:

| Where | RMS (K) | Mean (K) |
|---|---|---|
| Land, Sun at least 30° up all step: own input untouched, far from night | 1.13 | −1.00 |
| Land, above twilight at the start: own input untouched | 0.93 | −0.12 |
| Land, below twilight at the start: own input edited | 1.08 | +0.20 |
| Ocean, above twilight at the start | 0.12 | −0.02 |
| Ocean, below twilight at the start | 0.13 | +0.04 |

The same change over land by depth into the night:

| Depth | RMS (K) | Evening mean (K) | Morning mean (K) |
|---|---|---|---|
| Sun up at some point in the step | 1.04 | +0.27 | −0.67 |
| 0–6° | 0.82 | +0.24 | +0.68 |
| 6–12° | 0.90 | +0.52 | +0.69 |
| 12–20° | 0.86 | +0.56 | +0.66 |
| 20–30° | 0.89 | +0.63 | +0.72 |
| 30–45° | 0.95 | +0.77 | +0.76 |
| 45–60° | 1.08 | +1.02 | +0.90 |

Sunlit land far from any edited place cools by 1 K, and land deep in the night
warms by up to 1 K. The contrast between day and night shrinks everywhere, so
what the model does with the Sun at a place depends on the Sun over the whole
globe.

The response in the dark to moving the Sun, with the night-time values present
and with them removed from both forecasts of each pair. RMS in kelvin, opposite
shifts averaged:

| Sun moved | Night-time Sun | 0–6° | 6–12° | 12–20° | 20–30° | 30–45° |
|---|---|---|---|---|---|---|
| 1 h | seen | 0.31 | 0.24 | 0.20 | 0.18 | 0.18 |
| 1 h | removed | 0.48 | 0.29 | 0.23 | 0.20 | 0.16 |
| 3 h | seen | 0.53 | 0.44 | 0.38 | 0.36 | 0.38 |
| 3 h | removed | 0.82 | 0.57 | 0.47 | 0.40 | 0.32 |

Share of the pacing prediction seen deeper than 12°, with its correlation:

| Sun moved ahead | Night-time Sun seen | Night-time Sun removed |
|---|---|---|
| −3 h | 0.08 (r 0.36) | 0.10 (r 0.42) |
| −1 h | 0.09 (r 0.39) | 0.07 (r 0.29) |
| +1 h | 0.11 (r 0.42) | 0.07 (r 0.30) |
| +3 h | 0.08 (r 0.36) | 0.10 (r 0.41) |

With the night-time values removed, the Sun input is identical under both
clocks wherever it is dark under both. If the response there came from those
values it would vanish. It persists: larger out to 30° below the horizon,
slightly smaller beyond, and its pacing signature is unchanged. The model must be working out the time of night from where daylight
is elsewhere on the globe.

Two cautions:

- **The night-less Sun is far from training.** Among other things it gives the
  Sun field a non-zero global average, which a real Sun never has. Some of the
  1 K change at the true time may be the model reacting to an unfamiliar
  input. The pacing question that motivated the test is therefore not cleanly
  answered by the first two tables.
- **The paired comparison does not have this problem**, because both forecasts
  of each pair see the same unfamiliar input.

Two of the model's ten blocks work on whole-globe patterns, and the Sun input
is itself an exact whole-globe pattern. Those blocks are the likely route for
both results; that is untested.

### Which blocks carry the Sun

The model has ten processing blocks. Blocks 0 and 5 work on whole-globe
patterns; the other eight work on each place's neighbourhood. Every block
receives the same encoding of the Sun. The `block_swap` experiment gives the
Sun moved 3 hours ahead to chosen blocks and the true Sun to the rest: 2,208
forecasts covering 23 choices of blocks from the same 96 starts.

The share is the regression of the change a choice of blocks makes on the
change from moving the Sun for the whole model: 1 reproduces all of it. Giving
the moved Sun to all ten blocks matches moving it for the whole model exactly
(0.000 K), so the Sun reaches the network by this route alone.

| Blocks given the moved Sun | Sunlit land | Land deeper than 12° into the night |
|---|---|---|
| The two whole-globe blocks | 0.45 | 0.73 |
| The eight local blocks | 0.55 | 0.21 |

Block by block, alone and left out:

| Block | Kind | Alone, sunlit | Lost without it, sunlit | Alone, dark | Lost without it, dark |
|---|---|---|---|---|---|
| 0 | whole-globe | 0.15 | 0.20 | 0.59 | 0.48 |
| 1 | local | 0.00 | 0.00 | −0.02 | −0.02 |
| 2 | local | 0.04 | 0.05 | 0.04 | 0.03 |
| 3 | local | 0.02 | 0.02 | 0.02 | 0.02 |
| 4 | local | 0.40 | 0.38 | 0.17 | 0.21 |
| 5 | whole-globe | 0.25 | 0.27 | 0.32 | 0.12 |
| 6 | local | 0.03 | 0.03 | 0.00 | −0.01 |
| 7 | local | 0.01 | 0.01 | −0.01 | −0.01 |
| 8 | local | 0.01 | 0.00 | 0.01 | 0.01 |
| 9 | local | 0.03 | 0.03 | 0.02 | 0.02 |

- **Three blocks matter.** Blocks 4, 5 and 0 reproduce 0.40, 0.25 and 0.15 of
  the sunlit response alone. The other seven carry 0.14 between them.
- **On sunlit land the blocks act nearly independently.** What a block
  reproduces alone matches what is lost without it, the two kinds of block add
  to 1.00, and the ten single-block shares sum to 0.94.
- **The whole-globe blocks carry most of the response in the dark**, block 0
  above all. There the single-block shares sum to about 1.15, so the blocks
  overlap somewhat.
- **The last four blocks barely use the Sun directly.** By block 6 its effect
  is already in the weather the blocks pass along.

This confirms what the night-less experiment suggested: the response in the
dark comes mainly through the blocks that see the whole globe.

One tension is unresolved. Local block 4 carries about a fifth of the response
in the dark here, yet in the night-less experiment making the Sun input
identical in the dark did not shrink that response. The two tests run under
different conditions, and the night-less Sun is far from training.

The first attempt at this run was cancelled part-way with no error from the
forecasting code and no cause found; a rerun resumed from the stored forecasts
and completed.

### Inside blocks 0, 4 and 5

Each block mixes its input linearly, applies one nonlinear step in a hidden
layer of 1,354 units, and writes the result back to 641 channels. The Sun's
encoding going in is itself linear in the Sun's height, so that nonlinear step
is the first place "daylight" could be made.

We gave one block at a time the Sun moved 3 hours ahead, from 32 starts, and
recorded how three of its layers changed. For each layer we fitted the change
with three kinds of pattern, one fit per kind, with fixed weights across all
starts:

- **Dipole:** the Sun's raw pattern, positive by day and negative by night.
- **Daylight:** zero wherever the Sun is down.
- **Daylight on land:** the same, on land only.

The kinds overlap, since daylight resembles a dipole on the day side, so the
shares below need not add to 1. "All" fits the three kinds together.

| Block | Layer | Dipole | Daylight | Daylight on land | All | Share at night | Units carrying the change |
|---|---|---|---|---|---|---|---|
| 0 | before the nonlinear step | 0.99 | 0.76 | 0.21 | 0.99 | 0.06 | 7 of 1,354 |
| 0 | after the nonlinear step | 0.19 | 0.45 | 0.14 | 0.54 | 0.02 | 3 of 1,354 |
| 0 | written back | 0.07 | 0.24 | 0.15 | 0.41 | 0.05 | 190 of 641 |
| 4 | before the nonlinear step | 0.99 | 0.78 | 0.21 | 0.99 | 0.05 | 6 of 1,354 |
| 4 | after the nonlinear step | 0.33 | 0.63 | 0.21 | 0.74 | 0.02 | 3 of 1,354 |
| 4 | written back | 0.13 | 0.27 | 0.19 | 0.54 | 0.03 | 248 of 641 |
| 5 | before the nonlinear step | 0.98 | 0.81 | 0.22 | 0.98 | 0.04 | 95 of 1,354 |
| 5 | after the nonlinear step | 0.20 | 0.20 | 0.30 | 0.47 | 0.03 | 51 of 1,354 |
| 5 | written back | 0.07 | 0.07 | 0.13 | 0.20 | 0.03 | 64 of 641 |

"Units carrying the change" counts how many units the change is spread over,
with equal shares counting as one each.

- **The Sun arrives as a dipole.** Before the nonlinear step the change is 98
  to 99 % a dipole in all three blocks, as it must be if everything upstream is
  linear.
- **The nonlinear step makes daylight in blocks 0 and 4.** After it, daylight
  explains more than twice what a dipole does (0.45 against 0.19, and 0.63
  against 0.33), and the share of the change at night halves.
- **Very few units are involved in blocks 0 and 4.** About six or seven hidden
  units carry the Sun's change going into the nonlinear step and about three
  coming out, of 1,354. Block 5 uses many more.
- **What is written back depends on more than the Sun.** The three kinds of
  pattern together explain 41, 54 and 20 % of what blocks 0, 4 and 5 write.
  The rest must depend on the weather the block is processing.

Two expectations were not met. Block 0 does not write a dipole, so that is not
why it dominates the response in the dark; its write has only slightly more of
its energy at night than the others (5 % against 3 %). And block 4's write is
not mainly daylight on land.

Cautions: the patterns are our candidates, and a large share of each write is
unexplained by them. The model's internal grid was reconstructed from the
standard formula; the Sun's own encoding matches a dipole on it at 0.96, which
supports the reconstruction but is not exact.

### The units that carry the Sun

For each of blocks 0, 4 and 5 we took the units that carry most of the Sun's
change after the nonlinear step and asked three things of each.

- **When it reads the Sun.** The model is given the Sun at the start of the
  step. A unit's weights on the Sun at the start and at the end of the step
  amount to following the Sun at one moment in between, given as hours into
  the 6-hour step.
- **How it responds.** Its average activity at each height of the Sun, over
  land and over ocean, across 32 forecasts under the true Sun.
- **Where it writes.** How its output is split between the model's surface
  channels and its channels for each pressure level. A level's channels are
  7 % of the total and the surface channels 9 %, so those are the shares an
  indifferent unit would show.

| Block | Unit | Share of the change | Follows the Sun at | Responds | Writes mostly to |
|---|---|---|---|---|---|
| 0 | 748 | 0.54 | 4.9 h into the step | once the Sun is well up, about 25° or more; land and ocean alike | 1000 hPa 0.19, 50 hPa 0.17, 100 hPa 0.12 |
| 0 | 98 | 0.16 | 5.6 h | once the Sun is well up; land and ocean alike | 50 hPa 0.18, 100 hPa 0.14, 1000 hPa 0.13 |
| 0 | 60 | 0.04 | 5.3 h | from a little above the horizon; land slightly more | 1000 hPa 0.19, 100 hPa 0.12, 150 hPa 0.12 |
| 0 | 805 | 0.04 | 5.9 h | only deep in the night | 50 hPa 0.20, 1000 hPa 0.14, 100 hPa 0.11 |
| 4 | 1180 | 0.56 | 0.9 h | from just above the horizon; land and ocean alike | surface 0.22, 700 hPa 0.08, 850 hPa 0.08 |
| 4 | 21 | 0.11 | 1.0 h | once the Sun is well up; land and ocean alike | surface 0.14, 850 hPa 0.11, 925 hPa 0.10 |
| 4 | 663 | 0.05 | 0.9 h | in daylight, over land only | surface 0.20, 925 hPa 0.10, 850 hPa 0.08 |
| 4 | 970 | 0.03 | 1.0 h | once the Sun is well up, weakly; land more than ocean | 1000 hPa 0.12, surface 0.12, 200 hPa 0.10 |
| 5 | 267 | 0.10 | 4.6 h | in daylight from the horizon, over land only | surface 0.22, 1000 hPa 0.22, 850 hPa 0.12 |
| 5 | 645 | 0.05 | 3.8 h | in daylight; land a little more than ocean | 1000 hPa 0.27, surface 0.13, 925 hPa 0.11 |
| 5 | 62 | 0.04 | 3.0 h | in daylight, over land only | 1000 hPa 0.20, surface 0.16, 925 hPa 0.14 |
| 5 | 40 | 0.04 | 5.4 h | only at night; land and ocean alike | surface 0.25, 1000 hPa 0.18, 925 hPa 0.14 |

- **The blocks follow the Sun at different moments of the step.** Block 4's
  units follow it about 1 hour in, block 5's between 3 and 5 hours, and block
  0's between 5 and 6 hours. Together they cover the start, middle and end,
  which fits the forecast tracking sunlight summed over the coming 6 hours.
- **Each unit is a switch.** Its input rises in a straight line with the Sun's
  height, and its activity stays near zero until that input turns positive.
  Where it turns positive differs: just above the horizon for block 4's main
  unit, only with the Sun well up for block 0's.
- **Knowing about land comes later.** Block 0's units respond alike over land
  and ocean. Land-only units appear in block 4 and are prominent in block 5.
- **Some units are night units.** They are active only with the Sun down and
  go quiet by the horizon. Block 5's write to the surface and lowest-level
  channels, which made them candidates for the weak pacing of night-time
  cooling. The swap test below shows they do not carry it.
- **The later blocks write towards the surface.** Units in blocks 4 and 5 put
  two to four times the indifferent share into the surface and 1000 hPa
  channels. Block 0's units favour the top and bottom levels instead.

Cautions:

- **The response curves are averages** over many places and weather states. A
  clean switch in the average does not mean every place behaves that way.
- **The reading time uses only two of a unit's four weights** on the Sun. It
  ignores how the unit weights the Sun's north-south slope.
- **"Where it writes" is an indication only.** Each block adds to the channel
  groups directly, but nine more blocks follow block 0 and five follow block 4,
  and they can move information between groups.
- **This subsection is descriptive.** It shows what the units respond to. The
  next one tests whether they cause the effects.

### Swapping the units' activity

To test cause we did not switch units to zero, which the model never sees.
Each chosen unit was instead given the activity it had in another forecast of
the same weather. Against the response to a Sun moved 3 hours ahead, from 16
starts, each choice was tested two ways:

- **Alone:** the model sees the true Sun and only the chosen units take their
  moved-Sun activity. The share is how much of the response they produce.
- **Held:** the model sees the moved Sun and only the chosen units keep their
  true-Sun activity. The share lost is how much of the response goes missing.

As a check, giving every unit its own activity back left the forecast exactly
unchanged. The whole response was 3.56 K RMS on sunlit land and 0.40 K RMS on
land deep in the night, where it averaged +0.21 K.

| Units | Sunlit: alone | Sunlit: lost when held | Dark: alone | Dark: lost when held | Dark mean when held (K) |
|---|---|---|---|---|---|
| Block 0 unit 748 | 0.90 | 0.56 | 7.23 | −1.43 | +1.00 |
| Block 0 unit 98 | −0.21 | −0.49 | 0.69 | −3.05 | +1.91 |
| Block 0 unit 60 | 0.04 | 0.02 | 0.04 | 0.06 | +0.18 |
| Block 0 unit 805 (night) | 0.00 | 0.04 | 0.03 | 0.03 | +0.20 |
| Block 4 unit 1180 | 0.27 | 0.27 | 0.29 | 0.17 | +0.17 |
| Block 4 unit 21 | −0.02 | 0.04 | −0.09 | −0.12 | +0.29 |
| Block 4 unit 663 (land) | 0.00 | 0.00 | 0.01 | 0.00 | +0.21 |
| Block 4 unit 970 | 0.00 | −0.01 | −0.05 | −0.03 | +0.24 |
| Block 5 unit 267 (land) | 0.15 | 0.15 | 0.00 | 0.00 | +0.22 |
| Block 5 unit 645 | 0.02 | 0.01 | 0.00 | 0.00 | +0.21 |
| Block 5 unit 62 (land) | 0.03 | 0.03 | 0.01 | 0.01 | +0.21 |
| Block 5 unit 40 (night) | 0.00 | 0.00 | 0.01 | 0.01 | +0.20 |
| All 4 night units | 0.02 | 0.06 | 0.08 | 0.08 | +0.19 |
| All 6 land-daylight units | 0.19 | 0.19 | −0.04 | −0.03 | +0.25 |
| All 8 other daylight units | 0.42 | 0.42 | 0.25 | 0.32 | +0.14 |
| All 18 followed units | 0.57 | 0.61 | 0.27 | 0.33 | +0.19 |

- **Two units are confirmed as causes.** Block 4's unit 1180 produces 27 % of
  the sunlit-land response alone and 27 % is lost without it. Block 5's unit
  267, the land-only daylight unit, does the same for 15 %, and does nothing
  in the dark. The two ways of testing agree for both.
- **Block 0's leading units are a balanced pair, not independent switches.**
  Unit 748 alone produces 90 % of the sunlit response and seven times the
  dark response; unit 98 alone pushes the other way. Swapped together with the
  other daylight units they give a sensible 42 %. In normal operation they
  move together, so swapping one alone puts the model in a state it never
  sees, and the single-unit numbers for block 0 should not be read as shares.
- **The night units do not carry the night-time pacing.** Together they account
  for 8 % of the response in the dark, and holding them leaves the night's
  average warming almost unchanged (+0.19 K against +0.21 K). The idea that
  they implement the pacing is not supported.
- **Not every readable unit matters.** Block 4's land-only unit 663 looks just
  like block 5's unit 267 in its response curve and does nothing measurable.
- **The 18 followed units carry about 60 % of the sunlit response** and about
  30 % of the response in the dark. The rest runs through units we have not
  followed. The response in the dark in particular is spread over many units.

Cautions: 16 forecasts and one size of Sun move. Shares above 1 or below 0
mean the swap produced a larger or opposite change, which signals units that
normally act together being pulled apart.

### Ranking units by what they write

Choosing units by how much their activity changes had misled us, so we ranked
them a second way. What a block writes is a fixed linear map of its units'
activity, so the change in a block's write splits exactly into one piece per
unit. A unit's share is its piece of that change: shares sum to 1, a unit that
writes nothing gets none, and units whose pieces cancel show up with shares of
opposite sign.

We then swapped each block's leading 1, 2, 4, ... units, up to all 1,354, in
both directions, from 16 starts, to see how many are needed to carry the
block's effect on the forecast.

Leading units by share of the block's write:

| Block | Leading units (share) |
|---|---|
| 0 | 748 (+0.50), 98 (−0.15), then 1308, 805, 152, 228, 60 at +0.06 each |
| 4 | 1180 (+0.09), 330 (+0.05), 21 (+0.05), 718 (+0.04) |
| 5 | 495 (+0.02), 267 (+0.01), then many at +0.01 |

Share of the forecast's response carried as more leading units are swapped.
Each cell gives the share produced alone, then the share lost when held:

| Units swapped | Block 0, sunlit | Block 0, dark | Block 4, sunlit | Block 4, dark | Block 5, sunlit | Block 5, dark |
|---|---|---|---|---|---|---|
| 1 | 0.90, 0.56 | 7.23, −1.43 | 0.27, 0.27 | 0.29, 0.17 | 0.00, 0.00 | 0.00, 0.00 |
| 2 | 0.28, 0.06 | −0.04, 0.10 | 0.27, 0.25 | 0.27, 0.18 | 0.14, 0.15 | 0.00, 0.00 |
| 4 | 0.30, 0.11 | −0.09, 0.09 | 0.25, 0.29 | 0.22, 0.24 | 0.12, 0.12 | 0.00, 0.00 |
| 8 | 0.12, 0.20 | 0.21, 0.00 | 0.27, 0.30 | 0.26, 0.27 | 0.12, 0.12 | 0.00, 0.00 |
| 16 | 0.14, 0.22 | 0.41, 0.23 | 0.29, 0.33 | 0.25, 0.26 | 0.25, 0.26 | 0.07, 0.07 |
| 32 | 0.15, 0.24 | 0.48, 0.30 | 0.29, 0.33 | 0.29, 0.30 | 0.46, 0.48 | 0.23, 0.23 |
| 64 | 0.15, 0.24 | 0.50, 0.33 | 0.30, 0.33 | 0.33, 0.34 | 0.57, 0.61 | 0.08, 0.07 |
| 128 | 0.15, 0.22 | 0.52, 0.35 | 0.32, 0.35 | 0.40, 0.40 | 0.67, 0.69 | 0.26, 0.24 |
| 256 | 0.15, 0.22 | 0.53, 0.36 | 0.32, 0.36 | 0.43, 0.43 | 0.75, 0.78 | 0.55, 0.50 |
| 512 | 0.14, 0.22 | 0.54, 0.38 | 0.33, 0.37 | 0.42, 0.42 | 0.74, 0.75 | 0.85, 0.81 |
| 1,354 (all) | 0.14, 0.22 | 0.55, 0.39 | 0.33, 0.37 | 0.41, 0.40 | 0.74, 0.74 | 0.91, 0.87 |

- **Block 4 is a single switch.** Unit 1180 alone gives 0.27 of the sunlit
  response, against 0.33 for all 1,354 of the block's units. It is first in the
  ranking, although its share of the block's whole write is only 9 %.
- **Block 0 is a balanced code over a few dozen units.** Its first few units
  swing wildly in both directions; the result settles to the block's own value
  only after 8 units on sunlit land and about 32 in the dark. No single unit in
  block 0 stands for anything by itself.
- **Block 5 is spread thin.** No unit has more than 2 % of its write. Sunlit
  land needs over a hundred units to reach most of the block's effect, and the
  response in the dark needs about five hundred.
- **The response in the dark is a distributed pattern.** It appears in no small
  set of units in any block. That is why following a handful of units found so
  little of it.
- **The ranking agrees with the swap test where they overlap.** Unit 1180 is
  first in block 4 and unit 267 second in block 5. Block 5's first unit, 495,
  does nothing to 2 m temperature: a share of the write counts every output
  channel, not only those that matter for this variable.

Cautions:

- **A block's "all units" value is not its own contribution alone.** The
  activity swapped comes from forecasts where the whole model saw each Sun, so
  a later block's units also carry what earlier blocks did. That is why block
  5 reaches 0.74 and 0.91, and why the three blocks' values do not add to 1.
- **The shares rank what a block writes, not what the forecast does with it.**
  The swap ladder is what ties the ranking to the forecast.
- **The check that the shares sum to 1 on the real model was not recorded** in
  this run; the code now records it for the next one.

### The persistence fit, place by place

The "part stays, part moves" fit was made at every grid point and combined by
surface, each place counting by area and by the size of its daily cycle.

| Variable | Share that stays, land | Lag (h) | Share that stays, ocean |
|---|---|---|---|
| 2 m temperature | 0.40 | 5.5 | 0.85 |
| 1000 hPa temperature | 0.57 | 3.8 | 0.91 |
| 925 hPa temperature | 0.61 | 2.9 | 0.98 |
| 850 hPa temperature | 0.72 | 1.7 | 0.97 |
| 700 hPa temperature | 0.87 | 0.5 | 0.98 |
| 500 hPa temperature | 0.95 | 0.2 | 0.98 |
| Sea-level pressure | 0.80 | 0.8 | 0.99 |
| 500 hPa height | 0.97 | 0.2 | 0.99 |
| Column water vapour | 0.96 | 0.2 | 1.00 |

The Sun moves most of the daily cycle at the land surface, less at every level
upward, and almost none over ocean. A clock would move every variable's cycle
fully, giving shares near zero everywhere. The land value for 2 m temperature
agrees with the land-average fit above (0.43, lagging 5.7 h).

Aloft and over ocean the true daily cycle is small, so the fitted cycle is
largely that day's weather drifting, which would stay put in any case. The
high shares there are partly true by construction.

### Do the single-step results hold?

We repeated the single-step experiment twice, 864 forecasts each: once with
another draw of the model's random noise on the same days, and once on four
other days (15 February, May, August and November 2021) with the original
draw.

| Finding | Original | Another draw of noise | Four other days |
|---|---|---|---|
| Daily cycle size against ERA5 | 1.00 | 0.98 | 1.00 |
| Daily cycle timing against ERA5 (h early) | −0.08 | −0.10 | −0.11 |
| Hours the cycle moves per hour the Sun is moved | 1.05 | 1.06 | 1.04 |
| Share of the daily cycle that stays put | 0.43 | 0.44 | 0.42 |
| Lag of the part that stays (h) | 5.73 | 5.72 | 5.63 |
| Land response, Sun moved 6 h (K RMS) | 5.63 | 5.59 | 5.72 |
| Land response as a multiple of ocean | 11.4 | 11.6 | 11.4 |
| Match with daylight summed over the step | 0.74 | 0.74 | 0.74 |
| Match with the Sun at the start | 0.25 | 0.25 | 0.26 |
| Response at 500 hPa as a share of 2 m | 0.08 | 0.08 | 0.08 |
| Whole-day move as a share of the 6 h response | 0.01 | 0.01 | 0.01 |
| Dark response as a share of sunlit, Sun moved 1 h | 0.16 | 0.17 | 0.16 |
| Dark response as a share of sunlit, Sun moved 3 h | 0.11 | 0.11 | 0.11 |
| Dark response as a share of sunlit, Sun moved 6 h | 0.07 | 0.07 | 0.08 |

The findings of appreciable size agree across the three to within 6 % of
their value. The small ones, which sit near zero, agree to within 0.03 in
absolute terms. The single-step results do not depend on the draw of noise or
on the days chosen.

This check covers the single-step findings only. The night-less Sun, the block
swap and the measurements inside the blocks were each run once and have not
been repeated. Nor has anything been checked at full resolution; all fields
are thinned to 1°.

## What this does and does not show

**Supported:**

- The Sun channel is causal. The response scales with the dose, flips with
  the sign, and vanishes for a whole-day shift.
- The response has the structure of solar heating: land surface first,
  decaying upward, following daylight summed over the step.
- The input state's own daily cycle survives the intervention, for every
  variable. Relabeling the state is ruled out by day and by night.
- The model does not ignore the Sun in favour of the state.

**Not shown:**

- What most of the response in the dark is. Pacing of the night-time cooling
  by the Sun explains a small part.
- Whether local blocks contribute to the response in the dark. The block
  experiment and the night-less experiment disagree on this.
- A unit-level account of the response in the dark. It is spread across
  hundreds of units, so there may not be one.
- How block 0's few dozen balanced units work as a group.
- Why block 4 is the main local route, and what the unexplained part of each
  block's write depends on.
- That the later results hold beyond one run each. The single-step findings
  were repeated and held; the night-less Sun, the block swap and the work
  inside the blocks were not repeated.
- Anything at full resolution; all fields are thinned to 1°.

**Caveats:**

- The persistence fit and both clock comparisons were conceived after seeing
  earlier results, not planned in advance.
- A night-time state under a noon Sun never occurs in training. The
  dose-response and the 1 hour shifts argue against an artifact; they do not
  exclude one.

## Follow-up paths

In the order we recommend. Paths 1 to 4 are done; their results are above.

| # | Path | Question it answers | Needs | Cost |
|---|---|---|---|---|
| 1 | Dark response by distance from the day/night boundary | Done: not leakage, not a reset, partly pacing | | |
| 2 | Persistence fit at each grid point and for each variable | Done: the heat-source picture holds for every variable | | |
| 3 | Night-time values removed | Done: the model reads the Sun from the whole globe; the dark response is not from local night-time values | | |
| 4 | Swap the Sun block by block | Done: blocks 0, 4 and 5 carry almost all of it; the whole-globe blocks carry most of the dark response | | |
| 5 | Look inside blocks 0, 4 and 5 | Done: the nonlinear step turns the dipole into daylight in blocks 0 and 4, through about three units each | | |
| 5a | Follow the few Sun-carrying units | Done: daylight, land-only and night units, reading the Sun at the start, middle and end of the step | | |
| 5b | Swap single units' activity | Done: two units confirmed as causes; night units do not carry the pacing; block 0's leading units are a cancelling pair | | |
| 5c | Rank units by what they write | Done: block 4 is a single switch, block 0 a balanced code over a few dozen units, block 5 and the dark response spread over hundreds | | |
| 6 | Robustness of the single-step results | Done: they hold for another draw of noise and for four other days | | |
| 6a | Repeat the later experiments | Do the night-less, block and unit results hold for another draw of noise and other days? | Reruns of those experiments | About 1.5 GPU-hours for all of them once |
| 7 | Five-day rollouts | Which signal wins when state and Sun disagree for days? | `daily_cycle`, already built | About 1 GPU-hour |

**The unit-level work has reached a natural stop.** The parts of the Sun's
effect that live in a few units are found and confirmed. The rest, including
the response in the dark, is spread across hundreds of units, where chasing
single units will not pay. The single-step results have been repeated and
hold. What remains optional here is path 6a, repeating the later experiments,
before the harness is pointed at the programme's next target. A further cheap check is to repeat the
block experiment with the night-less Sun, to see whether the whole-globe
blocks also carry the far-side effect.

The full set of 1,024 block subsets is not needed: the screen showed the
blocks act nearly independently on sunlit land.

**Path 7** has dropped in priority. Single steps answered what the rollouts
were meant to, without chaotic divergence.

**Season shifts stay deferred**, for the reasons in the plan: the Sun's tilt
cannot tell spring from autumn, and it doubles as a latitude cue.

Beyond this experiment, the harness is ready to point at the programme's
weather target, how models predict rapid intensification of cyclones.

## Reproduce

```bash
uv run modal run modal_app.py::check
```

```bash
uv run modal run modal_app.py::main --experiment one_step
```

```bash
uv run modal volume get --force fcn3-sun-intervention-results one_step results/
```

```bash
uv run python -m fcn3_interp.report one_step --results results
```

The two repeats and the side-by-side comparison:

```bash
uv run modal run modal_app.py::main --experiment one_step_other_noise
```

```bash
uv run modal run modal_app.py::main --experiment one_step_other_days
```

```bash
uv run python -m fcn3_interp.report --compare one_step one_step_other_noise one_step_other_days --results results
```

The night-less experiment, which is compared against `one_step`:

```bash
uv run modal run modal_app.py::main --experiment nightless
```

```bash
uv run modal volume get --force fcn3-sun-intervention-results nightless results/
```

```bash
uv run python -m fcn3_interp.report nightless --results results
```

The block experiment, also compared against `one_step`:

```bash
uv run modal run modal_app.py::check_blocks
```

```bash
uv run modal run modal_app.py::main --experiment block_swap
```

```bash
uv run modal volume get --force fcn3-sun-intervention-results block_swap results/
```

```bash
uv run python -m fcn3_interp.report block_swap --results results
```

The measurement inside blocks 0, 4 and 5, which saves `results/inside_blocks.json`:

```bash
uv run modal run modal_app.py::inside
```

The units that carry the Sun, which saves `results/sun_units.json`:

```bash
uv run modal run modal_app.py::units
```

The swap test on those units, which saves `results/unit_switches.json`:

```bash
uv run modal run modal_app.py::switches
```

The ranking by what units write, which saves `results/unit_ranking.json`:

```bash
uv run modal run modal_app.py::ranking
```
