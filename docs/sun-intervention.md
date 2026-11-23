# Sun intervention: does FourCastNet3 use the Sun as a heat source or as a clock?

Status: pipeline built and tested on toy models; no FourCastNet3 forecasts run
yet. First written 2026-11-23, revised the same day after a colleague's brief.

## 1. Question

FourCastNet3 (FCN3) receives the Sun as one input channel. There are three
ways it could use it:

- **Heat source.** The weather state persists and sunlight warms it, as in the
  real atmosphere.
- **Clock read from the Sun.** The model uses the Sun's position to tell the
  time, then moves the state toward what is usual for that time ("relabeling").
- **Clock read from the state.** The model infers the time from the weather
  itself and ignores the Sun channel.

We can separate these because the Sun channel is an input we control. If we
tell the model the Sun is somewhere it is not, the state and the Sun disagree,
and the forecast shows what the model does with each.

### Why this experiment

We already know how the Sun heats the Earth, so this test cannot extract new
knowledge. Its purpose is to be a positive control: showing that our causal
tests recover a known mechanism in a weather model before we use them on
something unknown. That sets its budget at about a week. The reusable pieces
are the paired-noise rollout, the hourly-start single-step design and the
block-level Sun swap (section 10).

## 2. What the model is given

Read from source on 2026-11-23, at the Earth2Studio commit the cloud image
pins (`0083dc7`) and the Makani revision that commit pins (`b38fcb2`).

- **The Sun is the cosine of the solar zenith angle**, one channel on the
  0.25° grid:
  `cos z = sin(lat) sin(dec) + cos(lat) cos(dec) cos(hour angle)`.
  The declination `dec` carries the season; the hour angle carries the time of
  day.
- **It is raw and unclipped.** The wrapper normalises the weather state but
  passes `cos z` as computed, from -1 to 1. Night-time values are negative and
  still encode where the Sun is.
- **It is an exact dipole.** `cos z` is the dot product of position and Sun
  direction. Anything shaped like daylight (zero at night) must be built by
  the network's nonlinearities.
- **It is evaluated at the valid time of the input state**, not the target
  time. The model predicts 6 hours ahead, so it must account for where the Sun
  goes during the step on its own.
- **It is the model's only clock.** The config has `pos_embed: False` and
  `add_grid: False`, and no time-of-day or day-of-year input.
- **It is computed from a timestamp inside the model wrapper.** Passing a
  different timestamp is all a time-shift intervention needs.
- **It reaches every processor block.** The auxiliary encoder embeds the
  static fields, the Sun and the noise into 36 latent channels, concatenated
  to the input of each of the 10 blocks (spectral at blocks 0 and 5, local
  otherwise). The encoder is grouped, so the Sun should have latent channels
  of its own: 3, if there are 12 auxiliary inputs. The model check confirms
  the count.
- **No surface or ocean state exists** beyond 2 m temperature, 10 m and 100 m
  winds, mean sea level pressure and total column water vapour.

## 3. What each hypothesis predicts

| Measurement | Heat source | Clock from the Sun | Clock from the state |
|---|---|---|---|
| Daily-cycle phase against applied shift (slope) | 1 | 1 | 0 |
| Response where it is dark under both clocks | none | present | none |
| Land pattern of the one-step response | follows the change in daylight summed over the step | follows the usual daily cycle at the fake time | none |
| Where the response is | land surface | wherever a variable has a daily cycle, which is also mostly the land surface | nowhere |

**The dark test is the main discriminator between the two Sun-driven
hypotheses.** Take points where the Sun stays below twilight for the whole
step under both the true and the fake clock. No sunlight falls there either
way, so a heat source changes nothing. A clock still responds, because the
unclipped night-time values tell it what time of night it is.

**Two discriminators we considered and set aside:**

- *Ocean and upper air.* Relabeling moves each variable by its own daily-cycle
  amplitude, which is small over ocean and aloft. Both Sun-driven hypotheses
  therefore predict a response concentrated at the land surface.
- *Physical heating rates.* For a state with memory `a` and heating `w`,
  `T' = aT + wS`, the relabeling response minus the heat-source response is
  `a` times the shift in the input state's own cycle. The two differ by a
  memory term, not by size: a forced one-step response is not smaller than a
  relabeling jump. Land 2 m temperature has little memory over 6 hours, so it
  barely separates them; variables with long memory separate them but have
  small signals.

## 4. Interventions

A "Sun clock" maps the true valid time to the time the Sun is computed for.
The weather state, static fields and noise are untouched.

| Name | Sun clock | Notes |
|---|---|---|
| Control | true time | |
| Hour shift | true time ±1, ±3, ±6 h and +12 h | Opposite shifts should give opposite responses. Every Sun field is one seen in training; only its pairing with the state is new. |
| Placebo | true time + 24 h | The Sun is nearly identical, so the response should be near zero. |

The shifts form a dose-response series. A response that scales with the dose
is much harder to explain as an artifact than a single contrast.

**Season shifts are deferred.** They are a harder experiment for two reasons.
The Sun's tilt is the same in spring and autumn, so the channel cannot say
which it is, and shifts should be set by declination, not by days. And the
Sun's daily-mean pattern is a strong latitude cue for a model with no
positional input, so tilting it may disturb more than the season.

## 5. Design

**Single steps from every hour (primary).** The model was trained on starts at
every hour. Starting one 6-hour step from each hour of a day traces the full
daily cycle with no rollout, so nothing diverges chaotically and each
response is one step old.

**Rollouts (secondary).** Five-day forecasts show which signal wins when the
state and the Sun disagree for days. Starts at 00 and 03 UTC interleave to
sample the cycle every 3 hours.

**Initial conditions.** ERA5 from 2020, outside the training period under both
the paper's and the model card's stated splits, on 15 January, April, July and
October.

**Paired noise.** FCN3 is stochastic. Control and intervention runs share the
initial state and the noise seed, so their one-step difference is exactly the
effect of the Sun. Rollouts use ensemble means and are compared with a noise
floor from control runs with different seeds.

| Experiment | Starts × clocks × members | Length | Model steps |
|---|---|---|---|
| `one_step` | 96 × 9 × 1 | 6 h | 864 |
| `daily_cycle` | 8 × 6 × 4 | 5 days | 3,840 |

## 6. Measurements

1. **Daily-cycle phase.** At each land point, fit
   `T(t) = a + A cos(2π (t − φ) / 24 h)` to 2 m temperature: across start
   hours for single steps, across days 2 to 5 for rollouts. Report how far the
   cycle advances against how far the Sun was moved ahead, over land points
   where the control amplitude exceeds 2 K.
2. **Dark test.** RMS of the paired one-step 2 m temperature change over land
   that is dark under both clocks, against land where either clock has the Sun
   up.
3. **Daylight-integration test.** Over land, the pattern correlation of the
   one-step change with (a) the change in
   `mean over [t, t+6h] of max(cos z, 0)` and (b) the change in `cos z` at
   time `t`.
4. **Land/ocean and height.** RMS of the paired one-step change over land and
   ocean at 2 m and at 1000, 925, 850, 700 and 500 hPa.
5. **Agreement with ERA5.** Amplitude and phase of the control run's daily
   cycle against ERA5 for the same times.

## 7. What success looks like

Thresholds are proposals to agree on before running.

| Check | Heat source | Clock from the Sun | Clock from the state |
|---|---|---|---|
| Phase slope | 0.8 to 1.2 | 0.8 to 1.2 | below 0.2 |
| Dark-land response, as a share of lit-land response | under 10 % | over 30 % | n/a |
| Summed daylight correlates better than the instantaneous Sun | yes | not required | n/a |

Supporting checks that apply to every outcome:

- **Prerequisite:** the control daily cycle matches ERA5 to within 30 % in
  amplitude and 1.5 h in phase. If not, there is nothing to intervene on.
- **Placebo:** the 24 h shift response is under 5 % of the 6 h response.
- **Symmetry:** opposite shifts give phase changes of opposite sign.

Anything between the bands is a mixture, reported with the measured shares.

A clock result is a finding about a shortcut, not a defect in ordinary use:
in training the Sun's position and the time of day are perfectly correlated,
so a clock costs nothing in-distribution. It matters when the model is used
outside the training climate.

The headline figure is phase advance against applied shift with a slope-1
line, beside the dark-land and lit-land response for each shift.

## 8. What we need

- **Model:** `nvidia/fourcastnet3` through Earth2Studio's `fcn3` extra, pinned
  to the commit above, with torch-harmonics built against the installed
  PyTorch on a CUDA 13 image so the fast convolutions are available.
- **GPU:** one 80 GB card per day of starts. At the paper's reported speed of
  about 1 s per step, `one_step` is minutes of model time per card plus
  fetching 24 initial states each; `daily_cycle` is about an hour in total.
- **Data:** ERA5 initial conditions and 2 m temperature from the ARCO ERA5
  source in Earth2Studio.
- **Storage:** nine diagnostic fields thinned to 1°, about 2 MB per step.

## 9. How the intervention is implemented

Earth2Studio's FCN3 wrapper computes the Sun from the time label on its input.
The rollout relabels that time before each step and changes nothing else, so
it runs against anything with Earth2Studio's `initialize`/`step` interface.

```python
def told_time(clock, start, lead):
    """The time label that puts the model's Sun where the clock says it is."""
    return sun_time(clock, start, start + lead) - lead

def with_sun(state, clock, start):
    lead = state.lead_time.values[-1]
    return state.assign_coords(time=[told_time(clock, start, lead)])
```

The tests run the whole pipeline on three toy models, one per hypothesis, and
check that the measurements in section 6 tell them apart.

## 10. Where the Sun is used

These steps turn the behavioural result into a mechanistic one. All are
single-step, because over a rollout Sun information also arrives through the
evolving state.

1. **Read the weights.** Push the Sun dipole through the auxiliary encoder,
   take its spherical-harmonic transform, and read each block's weights on the
   Sun's latent channels. This runs alongside the forecasts, not before them:
   weight size is a weak proxy for causal importance.
2. **Swap the Sun per block.** Give some blocks the shifted Sun and the rest
   the true Sun. Start with 20 runs per state: each block alone, and all but
   one. Blocks whose swap reproduces the full response are the ones that use
   the Sun.
3. **All 1,024 subsets, if the screen shows interactions.** This gives exact
   credit per block. Subsets that share a prefix of blocks share computation,
   which should cut the cost several-fold.
4. **Find daylight inside the blocks.** Since the input is a dipole, units
   shaped like daylight must appear in the block MLPs. A heat source should
   write surface-concentrated, daylight-shaped updates; a clock should write
   everywhere at once.

## 11. Threats to validity

- **Unseen pairing.** A night-time state under a noon Sun never occurs in
  training, so the response could be an artifact of an unfamiliar input. The
  dose-response series, the 1 h shifts and the placebo address this; they do
  not eliminate it.
- **Twilight and neighbours.** The dark test relies on darkness being local.
  The network's spectral blocks are global, so a response in the dark could in
  principle be carried from sunlit regions within one step. A response that
  appears far from the terminator is the stronger evidence for a clock.
- **The state carries its own clock.** One-step results mix the two
  information sources; rollouts show which one wins.
- **Chaotic divergence in rollouts.** By day 5 a raw difference is mostly
  butterfly effect. Phase-locked composites, ensemble means and the noise
  floor separate forced response from divergence.
- **No ocean state.** Sea surface temperature is not modelled, so weak ocean
  response may reflect a missing variable as much as learned heat capacity.

## 12. Confirmed and still to confirm

Confirmed from source at the pinned revisions: the Sun channel is unnormalised
and unclipped, it is evaluated at the input time, there is no positional or
grid input, and the processor has 10 blocks with spectral ones at 0 and 5.

Measured by the model check on the real model (`modal_app.py::check`):

- Number of auxiliary inputs and auxiliary latent channels.
- That the packaged config matches the source config.
- Whether the fast convolutions are active, seconds per step and GPU memory.
- That two runs with the same seed are identical, which paired differences
  depend on.
- That our solar geometry matches the model's.

## 13. After this experiment

The next target should serve the programme's weather goal, how models predict
rapid intensification of cyclones, using the same harness.
