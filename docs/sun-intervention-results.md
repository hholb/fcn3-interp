# Sun intervention: first results and follow-up paths

Written 2026-11-23, from the `one_step` experiment run the same day. The
design and the proposed thresholds are in
[sun-intervention.md](sun-intervention.md).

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
- One result is unexplained: where it is dark under both clocks, the response
  is small but not zero, at 3 to 16 % of the sunlit response.

This is a behavioural result from single forecast steps. It does not yet say
where in the network the Sun is used.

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

## What this does and does not show

**Supported:**

- The Sun channel is causal. The response scales with the dose, flips with
  the sign, and vanishes for a whole-day shift.
- The response has the structure of solar heating: land surface first,
  decaying upward, following daylight summed over the step.
- The input state's own daily cycle survives the intervention. Pure
  relabeling is ruled out.
- The model does not ignore the Sun in favour of the state.

**Not shown:**

- That there is no clock component at all. The dark response could be one.
- Where in the network any of this happens.
- That the result holds beyond one member, four dates and a 1° view.

**Caveats:**

- The persistence fit was conceived after seeing the phase table, and it uses
  land-mean phase and amplitude, not a fit at each grid point.
- The dark-land share is largest for the smallest shifts, which is where the
  dark region lies closest to the day/night boundary. That favours leakage
  from sunlit neighbours, but it has not been tested.
- A night-time state under a noon Sun never occurs in training. The
  dose-response and the 1 hour shifts argue against an artifact; they do not
  exclude one.

## Follow-up paths

In the order we recommend. The first two use data we already have.

| # | Path | Question it answers | Needs | Cost |
|---|---|---|---|---|
| 1 | Dark response by distance from the day/night boundary | Is the dark response leakage from sunlit neighbours, or a clock? | Analysis of stored forecasts | No GPU |
| 2 | Persistence fit at each grid point and for each variable | Does the "state persists plus heating" picture hold everywhere, and how does memory vary with surface and height? | Analysis of stored forecasts | No GPU |
| 3 | Night-time values removed | Does the model use the Sun's position below the horizon? | A Sun field clipped at twilight, which needs a field-level intervention | About 15 GPU-minutes |
| 4 | Swap the Sun block by block | Which of the 10 blocks use the Sun? | A hook giving chosen blocks the shifted Sun; 20 runs per state | About 1 GPU-hour for 96 states at one shift |
| 5 | Daylight units | Where is "daylight" built from the raw dipole? | Activations from the blocks found in path 4 | Small |
| 6 | Robustness | Does the result hold for more members, more dates and at full resolution? | Reruns of `one_step` | About 15 GPU-minutes per repeat |
| 7 | Five-day rollouts | Which signal wins when state and Sun disagree for days? | `daily_cycle`, already built | About 1 GPU-hour |

**Path 1** decides how to read the one open result. If the dark response
falls off with distance from the boundary, it is leakage and the heat-source
reading stands. If it persists far into the night, the model has a clock
component and path 3 becomes the direct test.

**Path 3** carries a caveat: a clipped Sun field is never seen in training, so
a response could reflect the unfamiliar input as much as lost information.

**Paths 4 and 5** are the mechanistic step and the part most reusable for
other models. The full set of 1,024 block subsets is worth running only if
the 20-run screen shows that blocks interact.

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
