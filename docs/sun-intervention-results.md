# Sun intervention: first results and follow-up paths

Written 2026-11-23, from the `one_step` experiment run the same day, and
extended over the next day with two follow-up analyses of the same forecasts
and two further experiments, `nightless` and `block_swap`. The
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
  response in the dark is unchanged when the Sun input there is made identical.

- Inside the model, three of the ten processing blocks carry almost all of the
  Sun's effect: two that work on whole-globe patterns and one local block. The
  whole-globe blocks carry most of the response in the dark.

These are results from single forecast steps. They say which blocks use the
Sun, not yet what those blocks compute with it.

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
values it would vanish. It is as large or larger, and its pacing signature is
unchanged. The model must be working out the time of night from where daylight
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
- What blocks 0, 4 and 5 compute with the Sun, and why block 4 is the main
  local route.
- That the result holds beyond one member, four dates and a 1° view.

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
| 5 | Look inside blocks 0, 4 and 5 | Where is "daylight" built from the raw dipole, and what does each block write? | Activations from those three blocks | Small |
| 6 | Robustness | Does the result hold for more members, more dates and at full resolution? | Reruns of `one_step` | About 15 GPU-minutes per repeat |
| 7 | Five-day rollouts | Which signal wins when state and Sun disagree for days? | `daily_cycle`, already built | About 1 GPU-hour |

**Path 5** is now a small job: three blocks, not ten. A further cheap check
is to repeat the block experiment with the night-less Sun, to see whether the
whole-globe blocks also carry the far-side effect.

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
