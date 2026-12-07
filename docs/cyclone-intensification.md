# Rapid intensification: how does WeatherNext Cyclones anticipate a storm's rapid strengthening?

Status: **parked on 2026-11-25.** This repo's work is on FourCastNet3, and this
plan studies a different model. It is kept as a reference for a possible
separate study; it is not the plan being followed. Nothing in it has been run.

Written 2026-11-24. The choices marked **(agreed)** were made that day, before
the model question was reopened; every other threshold is a proposal.

## 1. Question

A tropical cyclone intensifies rapidly when its maximum sustained wind rises by
30 kt or more in 24 hours (Kaplan and DeMaria 2003; roughly the top 5 % of
24-hour changes over water). These events are the hardest part of hurricane
forecasting. Forecasters' own tools for them are statistical: they combine a
list of favourable conditions into a probability.

Google DeepMind's WeatherNext Cyclones is a machine-learning weather model
whose paper reports better rapid-intensification forecasts than the operational
hurricane model. We ask three things of it:

1. **What in the starting weather does its forecast strengthening depend on?**
2. **Where in the network is that worked out?**
3. **Is it the conditions forecasters already use, or something else?**

### Why this experiment

The Sun study was a positive control: the physics was known and our causal
tests recovered it. Here the answer is not in hand. That is the programme's
purpose, and it changes how results must be read. A finding of "the model uses
wind shear" is a successful recovery of known knowledge. A finding that
survives our checks and is not on the forecasters' list is the interesting
case, and also the one most likely to be an artefact.

### What "anticipate" means in this model

Storm intensity is an output the model reads off at each step. It is not fed
back in. A forecast of strengthening 24 hours ahead therefore has two parts,
and knowledge could sit in either:

- **The reading.** At every step the model turns coarse weather fields into
  a best-track-like intensity. The fields cannot resolve a hurricane's core,
  so this is already an inference.
- **The evolution.** Over four steps the weather fields must change so that
  the reading rises.

Separating these is the first structural measurement (section 6), and it
needs no access to the network's internals.

## 2. Which model, and why

**(agreed)** The study is on WeatherNext Cyclones. FourCastNet3 runs through
the prerequisite check only, as a contrast.

| | WeatherNext Cyclones | FourCastNet3 |
|---|---|---|
| Can we run it | Yes. Weights public since 2026-08-06; wrapped by the Earth2Studio commit this repo pins, with the same `initialize`/`step`/`set_rng` interface | Yes, already running |
| Trained on storm intensity | Yes: best-track wind, pressure and size are output channels | No: ERA5 fields only |
| Published rapid-intensification skill | Yes (below) | None found for any ERA5-only model |
| Sees the sea surface | Yes | No |
| Framework | JAX and Haiku | PyTorch |
| Our block and unit hooks | Must be rewritten | Work today |

Reported skill, from the model's paper (Nature, 2026) as read by a literature
pass and not re-derived by us: mean intensity error below the operational
hurricane model at all lead times; detection of rapid intensification in the
first 24 hours improved from just under 0.3 to 0.5 (critical success index,
Atlantic and East Pacific). An independent evaluation of 385 storms reports it
ahead at 1 to 5 days, with a low bias that grows with lead time and too little
spread.

Why FourCastNet3 is a poor stand-in: a model trained only on ERA5 cannot beat
ERA5, and ERA5's storms are far too weak (median central pressure of category 3
storms is 987 hPa; winds are low by about 33 kt on average). Evaluations of
such models find intensity forecasts worse than persistence. There would be
little for the programme to extract. As a contrast it is cheap and tells us
what best-track training adds.

## 3. What the model is given

Read from source on 2026-11-24, at the Earth2Studio commit the cloud image
pins (`0083dc7`) and the WeatherNext revision that commit pins (`9c034db`).

**WeatherNext Cyclones**

- **Two snapshots of the weather, 6 hours apart.** Temperature, geopotential,
  both horizontal winds, vertical velocity and humidity on 13 pressure levels
  (50 to 1000 hPa); 2 m temperature, sea level pressure, 10 m winds and **sea
  surface temperature**. The second snapshot gives it a 6-hour trend.
- **The time, directly.** Sine and cosine of time of day and time of year.
  It has no Sun field.
- **Its position.** Latitude and longitude features, terrain height and a land
  mask.
- **Noise.** One vector of 32 numbers per step for the whole globe. It enters
  through the network's normalisation layers, not as a field.
- **It predicts** the same fields 6 hours on, 6-hour rainfall, and storm
  channels on the grid: whether a storm centre is here, maximum wind, minimum
  pressure, radius of maximum wind and the 34, 50 and 64 kt wind radii by
  quadrant. These were trained on IBTrACS best track drawn onto the grid.
- **The network.** The 0.25° grid is gathered onto about 41,000 points spread
  evenly over the globe, roughly 100 km apart. Twenty-four attention layers
  work on those points (768 numbers per point, 6 heads, 3,072 hidden units per
  layer's nonlinear step, each point attending within 32 neighbour-steps). One
  step spreads the result back to the grid.
- **Four independently trained copies** exist for each release.
- **(agreed)** We use the `<2024` release, trained on data through 2023, so
  the 2024 season is unseen.

Two consequences. A hurricane's core, with its strongest winds 20 to 50 km from
the centre, falls between the network's points: anything the model knows about
it is carried in a few points' 768 numbers. And position plus time of year are
inputs, so the model could learn "storms here in October strengthen" without
reading the weather at all.

**FourCastNet3**, for contrast: one snapshot, no sea surface temperature, no
vertical velocity, no storm channels; it has total column water vapour, 100 m
winds and the Sun.

### What forecasters use, and which of it each model can see

The first column is the predictor set of the SHIPS rapid intensification index
and the inner-core literature.

| Precursor | Favourable when | WeatherNext Cyclones | FourCastNet3 |
|---|---|---|---|
| Wind shear between 850 and 200 hPa | Low (below about 10 kt; rare above 20) | Sees it | Sees it |
| Upper-level outflow and divergence, passing troughs | Strong outflow without added shear | Sees it, plus vertical velocity | Sees it |
| Moisture at 850 to 700 hPa, dry air upwind | Moist (humidity above about 70 %) | Sees it | Sees it, plus column water vapour |
| Sea surface temperature | Warm (above about 28.5 °C) | Sees it | Only its imprint on 2 m temperature and low-level humidity |
| Ocean heat content below the surface, cold wakes | Deep warm layer | **Cannot see.** Could learn a typical map from position and season | **Cannot see** |
| Room to strengthen (potential intensity minus current) | Large | Can work it out from sea temperature and the air above | Partly |
| Recent trend (the previous 12 hours' change) | Already strengthening | A 6-hour trend, in coarse fields | **Cannot see**: one snapshot |
| Inner-core convection (cold cloud tops, bursts, symmetry) | Deep and symmetric | **Cannot see** satellite data; only a coarse imprint in vertical velocity and humidity | **Cannot see** |
| Vortex tilt and alignment | Upright | Only tilts wider than the grid | Same |
| Land nearby | Far | Sees it | Sees it |

Thresholds marked "about" are the commonly quoted ones and were not re-checked
against the original papers.

## 4. Hypotheses

Each is a claim about what sets the forecast's 24-hour gain in intensity. They
are not exclusive; the likely result is a mixture with measured shares.

- **Trend only (the null).** The model continues the strengthening already
  visible between its two input snapshots and reads the surroundings for
  nothing.
- **Surroundings.** The gain is set by the storm's environment out to several
  hundred kilometres: shear, moisture, sea temperature, outflow. This is what
  the forecasters' index assumes.
- **The storm itself.** The gain is set by the storm's own structure within a
  few hundred kilometres: how compact, warm-cored and upright it is.
- **Place and season.** The gain follows where and when the storm is, not the
  weather.

| Measurement | Trend only | Surroundings | The storm itself | Place and season |
|---|---|---|---|---|
| Remove the trend (both snapshots show the same storm) | Gain collapses | Little change | Little change | Little change |
| Cool the sea, dry the air or add shear around the storm | No change | Gain falls with the dose | Small change | No change |
| Give the storm another storm's surroundings | No change | Gain follows the surroundings | Gain stays with the storm | No change |
| Give the surroundings another storm's core | No change | Gain stays with the surroundings | Gain follows the core | No change |
| Tell the model it is another time of year | No change | No change | No change | Gain changes |
| Same edit far from the storm | No change | No change | No change | No change |

## 5. The prerequisite: does the model strengthen storms rapidly at all?

Nothing else runs until this passes. It is also the first real use of the
JAX model on our infrastructure.

**Cases, drawn by rule and not by fame.** From IBTrACS v04r01, 2024 season,
North Atlantic, East Pacific and West Pacific, US-agency 6-hourly fixes:

- A *window* is 24 hours in which the storm stays tropical and at least 100 km
  from land.
- *Intensifying case:* a storm's window with the largest gain, if that gain is
  30 kt or more. One per storm. Twenty-one storms qualify; we take the twelve
  largest.
- *Comparison case:* a window whose change is within ±10 kt, starting between
  35 and 100 kt, from a storm that never had a 30 kt window, matched to an
  intensifying case by basin and starting wind. One per storm.
- The forecast starts 24 hours before the window, so the window is forecast
  hours 24 to 48 and the model must anticipate it. The storm must already
  exist in best track at the start.

The rule applied to best track today gives these intensifying cases:

| Storm | Basin | Window opens (UTC) | Wind then | 24 h gain | Wind at forecast start |
|---|---|---|---|---|---|
| Beryl | Atlantic | 06-29 18Z | 60 kt | +55 | 30 kt |
| Maria | W Pacific | 08-07 12Z | 30 kt | +40 | 20 kt |
| Gilma | E Pacific | 08-21 00Z | 60 kt | +40 | 45 kt |
| Yagi | W Pacific | 09-03 18Z | 60 kt | +65 | 25 kt |
| Helene | Atlantic | 09-26 00Z | 70 kt | +50 | 50 kt |
| Krathon | W Pacific | 09-28 18Z | 60 kt | +55 | 30 kt |
| Kirk | Atlantic | 10-02 00Z | 65 kt | +35 | 50 kt |
| Milton | Atlantic | 10-06 18Z | 70 kt | +80 | 35 kt |
| Kristy | E Pacific | 10-23 00Z | 70 kt | +65 | 40 kt |
| Kong-rey | W Pacific | 10-29 00Z | 80 kt | +60 | 55 kt |
| Usagi | W Pacific | 11-12 18Z | 65 kt | +65 | 45 kt |
| Man-yi | W Pacific | 11-15 00Z | 75 kt | +65 | 40 kt |

The first draw of comparison cases was Ewiniar, Carlotta, Son-Tinh, Ernesto,
Hone, Leepi, Bebinca, Joyce, Leslie, Barijat, Trami and Rafael. Two of them
(Son-Tinh, Leepi) sat at 32 to 35° N over cooler water, which makes them easy
to tell apart for the wrong reason. The rule will also match on latitude and
keep both groups within 30° of the equator; the final list comes from the
code.

**Forecasts.** Each case: 8 members, 12 steps (72 hours), true inputs, on each
of the two models.

**What is measured** is in section 7. **The bar (agreed):**

| Check | WeatherNext Cyclones | FourCastNet3 |
|---|---|---|
| The forecast gain separates the two groups | AUC of 0.75 or more, on each case's median member | Same, on the deepening of sea level pressure |
| Size of the gain in intensifying cases | Median of 20 kt or more | Median deepening at least half of ERA5's own |
| Reaching the forecasters' definition | In at least half the intensifying cases, a quarter of members gain 30 kt | Not asked |

FourCastNet3 is scored against ERA5's storm, not best track, because 0.25°
fields cannot hold a 30 kt gain. If ERA5 itself barely deepens in these
windows, FourCastNet3 has nothing to match, and that is reported as the
contrast.

Supporting checks, reported with the verdict:

- **The storm is where it should be.** Cases whose forecast centre is more
  than 200 km from best track when the window opens are set aside and counted.
- **The starting intensity is right.** The operational releases were built for
  ECMWF's high-resolution analyses; Earth2Studio feeds ERA5. If the intensity
  read at the first step is off by more than about 15 kt in the median, the
  inputs are the problem, and we stop to fix that before judging the model.
- **Is the strengthening in the fields or only in the reading?** The gain in
  the storm channels beside the deepening of the gridded pressure field.

**Outcomes.** Pass: go on. Separates but too small: the signal may be too
faint to trace; discuss before going on. Fails: the study as framed stops
here.

## 6. Interventions

The Sun study's principle carries over: run the same forecast twice with one
thing changed and identical noise, so the difference is caused by the change.
Here the change is an edit to the two starting snapshots. Edits are listed
cleanest first; the order is also the order of work.

| Name | Edit | Notes |
|---|---|---|
| Control | none | |
| Time of year | Tell the model it is 1, 3 or 6 months later | An input it was given in training; only the pairing with the weather is new. Placebo: 12 months, which must do nothing |
| Trend removed | Within 500 km of the storm, both snapshots show the later one | Tests the null |
| Cooler or warmer sea | Shift sea surface temperature by −2, −1, −0.5, +0.5, +1 K within 800 km, tapering to zero | Run twice: sea alone, and with the air just above shifted to match |
| Drier or moister air | Scale humidity at 850 to 500 hPa by 0.6 to 1.2 between 200 and 800 km | |
| More shear | Add a wind that grows with height, 0 at 850 hPa to 5, 10, 20 kt at 200 hPa | Unbalanced with the temperature field; treat with caution |
| Swapped surroundings | Outside 400 km, the fields of another case | Seam at the join; donor matched by latitude |
| Swapped core | Inside 400 km, the fields of another case | Same |
| Far-away edit | The sea or moisture edit, centred 2,000 km away | Must do nothing in 48 hours |

Dose series matter more than any single contrast: a response that grows with
the dose and reverses with its sign is hard to explain as an artefact.

## 7. Measurements

1. **Where the storm is.** WeatherNext Cyclones: the centre its own tracker
   reports, matched to the best-track storm at the first step. FourCastNet3:
   the lowest sea level pressure within 300 km of the previous position,
   starting from best track.
2. **How strong it is.** WeatherNext Cyclones: the maximum-wind and
   minimum-pressure storm channels at the centre. Both models: lowest gridded
   pressure and highest gridded 10 m wind within 300 km.
3. **The 24-hour gain.** Intensity at the end of the window minus at its
   opening, for each member. Never the gain of the ensemble mean, which
   smooths peaks.
4. **Separation.** The chance that a randomly chosen intensifying case has a
   larger forecast gain than a randomly chosen comparison case (AUC).
5. **Response to an edit.** The paired change in gain, per member with the
   same noise, against the dose; and against the spread between members under
   no edit, which is the noise floor.
6. **Share carried.** When part of one forecast is replaced by the same part
   of its pair, the share of the whole response that reproduces, as in the
   Sun study's block and unit work.

## 8. What success looks like

Proposals, to agree before the intervention runs.

| Check | Reading |
|---|---|
| Trend removed cuts separation to an AUC under 0.6 | Trend only |
| Swapped surroundings carry over 0.6 of the difference in gain between the paired cases | Surroundings |
| Swapped core carries over 0.6 | The storm itself |
| Shares between 0.4 and 0.6, or summing far from 1 | Mixture or interaction, reported as measured |
| A 3-month time shift moves the gain by more than the noise floor | Place and season matter |
| Sea, moisture and shear edits each give a response monotone in dose with the physical sign | The model uses that condition |

Applying to every outcome:

- **Placebos.** The 12-month shift and the far-away edit each give under 10 %
  of the response to the matching real edit.
- **Symmetry.** Warming and cooling the sea move the gain in opposite
  directions.
- **Repeat.** The headline result holds on a second trained copy of the
  model and on a second draw of noise.

## 9. Where in the network

Only after section 8 gives a behavioural answer, and only for edits with a
clear response.

1. **Follow it through the weather first.** Between steps the model's whole
   memory is the weather fields. So for a multi-step response we can hand the
   control forecast one variable, or one region, from the edited forecast at
   one step and see how much of the response it carries. This needs no hooks
   and names the carrier in physical terms.
2. **Layer by layer.** Give one of the 24 layers, near the storm, the activity
   it had in the paired forecast. Layers whose swap reproduces the response
   are where the edit is used. Each alone and all but each, as in the block
   swap.
3. **Attention or the nonlinear step.** Within those layers, swap each half
   separately.
4. **Units.** A layer's write is linear in its 3,072 hidden units, so each
   unit has an exact share of the write. Rank by that share, then swap the
   leading 1, 2, 4, … units. The Sun study showed that ranking by how much a
   unit's activity changes misleads; we will not use it.
5. **Across the four copies.** A mechanism present in all four independently
   trained copies is a property of the problem. One present in a single copy
   is a property of that training run.

The network is jit-compiled JAX, so recorded activity has to be passed in as
an argument and the swap written as a Haiku interceptor. That code does not
exist yet. Gradient methods stay out of scope until memory is measured.

## 10. What we need

- **Image.** A second cloud image with JAX for CUDA 13 and the WeatherNext
  package, pinned to the revisions above. Untested; the FourCastNet3 image
  took several attempts.
- **GPU.** One H100 per worker. The model's authors say the full model needs
  one; memory and speed on our setup are unmeasured.
- **Data.** ERA5 from Earth2Studio's ARCO source (documented through 2025);
  IBTrACS v04r01 from NOAA.
- **Storage.** A box of full-resolution fields around each storm and the
  tracker's table, per forecast.

| Stage | Model steps | Estimate |
|---|---|---|
| Model check on the real model | a handful | under half a GPU-hour |
| Smoke: one storm, two members, both models | 16 | minutes |
| Prerequisite check | 2,304 per model | about 3 GPU-hours |
| Interventions (section 6) | about 25,000 | 8 to 12 GPU-hours |
| Inside the network (section 9) | 5,000 to 10,000 | 3 to 6 GPU-hours |

FourCastNet3 measured 1.03 s per step. The WeatherNext figure assumes about
the same, from its paper's claim of a 15-day forecast in under a minute; the
model check replaces the assumption with a measurement. At roughly $4 to $5
per H100-hour (Modal's price should be confirmed), the whole study is on the
order of $100. The larger cost is engineering time for the JAX hooks.

## 11. Threats to validity

- **Edits the model never saw.** A sea 2 K colder than the air above it, or
  shear without the matching temperature gradient, does not occur in training.
  Small doses, dose series, the matched-air variant and swaps between real
  cases reduce this; they do not remove it.
- **Best track is an estimate.** Outside aircraft range, intensity comes from
  satellite pattern rules that limit how fast an analyst may raise it. A model
  trained on best track may have learned the analysts' habits as well as the
  atmosphere. Atlantic storms with aircraft data are the cleaner subset and
  are reported separately.
- **Twelve against twelve is a go/no-go, not a skill score.** An AUC of 0.75
  from this sample is uncertain by roughly ±0.2. Cases from one season share
  that season's ocean and circulation.
- **Memorisation.** The release has seen best track through 2023. Only 2024
  is used. Later releases have seen 2024.
- **The wrong inputs.** ERA5 in place of the analyses the operational model
  was built for (section 5).
- **A wrong track looks like a wrong intensity.** A forecast storm that makes
  landfall early weakens for reasons unrelated to the question. Hence the
  position check.
- **Chaos over several steps.** By 48 hours paired forecasts differ for
  reasons other than the edit. Paired noise, several members and the noise
  floor separate the two.
- **The core is below the network's resolution.** A finding about "the storm
  itself" is a finding about its coarse imprint.
- **Our numbers and the paper's are not like for like.** The paper scores the
  first 24 hours in two basins from operational inputs; we score hours 24 to
  48 in three basins from ERA5.
- **Analyses conceived after seeing results** will be labelled as such.

## 12. Confirmed and still to confirm

Confirmed by reading source or listing storage on 2026-11-24: the weights are
public; the pinned Earth2Studio commit wraps the model with the interface our
rollout uses; the inputs, outputs and network sizes in section 3; storm
channels are outputs only.

To measure on the real model before the prerequisite check:

- That the image builds, and whether JAX and PyTorch can share it.
- That the `<2024` release loads through the wrapper, which defaults to
  `<2025`.
- Seconds per step, GPU memory, and compile time.
- That two runs with the same seed are identical.
- That ERA5 supplies every input for 2024, including sea surface temperature
  and vertical velocity.
- How the storm channels and tracker output reach us step by step, and their
  units.
- Whether the `<2024` release expects ERA5 or operational analyses.

## 13. Order of work

1. Locally, with tests on a toy model: case selection from best track, storm
   following, the gain and the verdict.
2. Model check on the real model.
3. Smoke run.
4. Prerequisite check on both models. **Decision point.**
5. Interventions that need no hooks, cleanest first.
6. Following the response through the weather between steps.
7. Hooks, then layers, then units.

GPU runs start only with the user's go-ahead.

## Sources

Read directly: Earth2Studio and WeatherNext source at the pinned revisions;
the public weights listing; IBTrACS v04r01. Read by a literature pass and not
independently re-checked: the WeatherNext Cyclones paper
(doi 10.1038/s41586-026-10953-2); DeMaria et al. 2024 (arXiv 2409.06735);
Bourdin et al. 2022, Xu et al. 2024 and Sun et al. 2025 on ERA5 storm
intensity; ECMWF's 2026 note on AIFS cyclone forecasts; the NHC review of
rapid-intensification guidance (doi 10.3390/atmos12060683).
