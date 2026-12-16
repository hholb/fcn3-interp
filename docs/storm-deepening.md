# Storm deepening: what makes FourCastNet3 deepen a cyclone?

Status: plan, for review. Nothing built or run. Written 2026-11-25. Every
threshold is a proposal to agree before the run it applies to.

## 1. Question

A storm *deepens* when the pressure at its centre falls. We ask what, in the
weather FourCastNet3 (FCN3) starts from, makes its forecast deepen a storm,
and where in the network that is worked out. We ask it of two kinds of storm:

- **Tropical storms**, in the 24 hours when the real storm intensified
  rapidly.
- **Winter storms outside the tropics**, in the 24 hours when they deepened
  explosively.

### Why two kinds, and why "deepening"

The programme's target is rapid intensification of tropical cyclones: a rise
of 30 kt or more in maximum wind in 24 hours, measured against best track.
FCN3 cannot show that. It is trained on ERA5 at 0.25°, and the strongest winds
of a hurricane sit 20 to 50 km from the centre, below what such a grid holds.
ERA5's storms are correspondingly weak (median central pressure of category 3
storms is 987 hPa).

So for tropical storms we pose the question at the scale the model works at:
does its coarse storm deepen when the real one intensified, and what drives
that? This is **tropical storm deepening at ERA5 scale**. It is not rapid
intensification and no write-up should call it that.

Winter storms are the same question where the model has no such handicap.
They are a thousand kilometres across, ERA5 holds them well, and their rapid
strengthening is defined in pressure, the model's own variable: a fall of
24 hPa in 24 hours at 60° N, scaled by latitude (Sanders and Gyakum 1980).

Running both through one check tells us, by measurement, which is worth a
study.

### An illustration of the handicap

An idealised hurricane (a standard pressure profile with the wind in balance
with it) that intensifies from 67 to 143 kt while its ring of strongest wind
contracts from 40 to 18 km, seen at full detail and through progressively
coarser views:

| View | Pressure before → after | Wind before → after |
|---|---|---|
| Full detail | 980 → 915 hPa | 67 → 143 kt |
| Averaged over about one 0.25° cell | 983 → 949 hPa | 60 → 92 kt |
| Blurred to 40 km | 992 → 986 hPa | 43 → 46 kt |
| Blurred to 60 km | 997 → 995 hPa | 34 → 32 kt |

A model needs several grid cells to hold a feature, so the lower rows are the
realistic ones. Strengthening by contraction is almost invisible at that
scale. What a coarse model can see is a storm becoming deeper and broader over
hundreds of kilometres. This is an illustration of what a grid can hold, not a
simulation of ERA5.

## 2. What the model is given

From the Sun study's reading of the source and its model check.

- **One snapshot of the weather**: wind, temperature, humidity and
  geopotential on 13 pressure levels (50 to 1000 hPa); 10 m and 100 m winds,
  2 m temperature, sea level pressure and total column water vapour.
- **Fixed inputs to every block**: land mask, sea mask, terrain height, the
  Sun, and noise.
- **No sea surface temperature, no rainfall, no cloud, no earlier snapshot,
  no position or date.** The Sun is its only clock and calendar.

What forecasters and theory point to, and whether FCN3 can see it:

| Storm | Precursor | Favourable when | Can FCN3 see it |
|---|---|---|---|
| Tropical | Wind shear between 850 and 200 hPa | Low | Yes |
| Tropical | Moisture at 850 to 700 hPa; dry air upwind | Moist | Yes |
| Tropical | Upper-level outflow, passing troughs | Outflow without shear | Yes |
| Tropical | Sea surface temperature | Warm | Only its imprint on 2 m temperature and low-level humidity |
| Tropical | Ocean heat below the surface | Deep warm layer | No |
| Tropical | Recent trend | Already strengthening | No: one snapshot |
| Tropical | Inner-core convection, tilt | Deep, symmetric, upright | No, beyond a coarse imprint |
| Winter | Upper-level trough and jet approaching the low | Strong, upstream | Yes |
| Winter | Temperature contrast near the surface | Sharp | Yes |
| Winter | Moisture feeding the storm, and the heat it releases | Moist inflow | Humidity yes; heating and rain no |
| Winter | Heat and moisture from a warm sea | Warm current beneath | Only the imprint, as above |

## 3. The prerequisite check

Nothing else runs until this is read. Stages are ordered cheapest first.

### Cases, drawn by rule

**Tropical**, from IBTrACS v04r01, 2023 and 2024 seasons, North Atlantic,
East Pacific and West Pacific, US-agency 6-hourly fixes, within 30° of the
equator:

- A *window* is 24 hours in which the storm stays tropical and at least 100 km
  from land.
- *Deepening case:* a storm's window with the largest wind gain, if 30 kt or
  more. One per storm.
- *Steady case:* a window whose wind change is within ±10 kt, starting between
  35 and 100 kt, from a storm with no 30 kt window, matched to a deepening
  case by basin, latitude and starting wind. One per storm.

A first draw on 2024 alone found 21 storms with a qualifying window, among
them Beryl, Helene, Kirk, Milton, Yagi, Krathon and Kong-rey.

**Winter**, from ERA5 sea level pressure, December to February of 2021–22,
2022–23 and 2023–24 (three winters; see "Changes since the plan was agreed"),
North Atlantic and North Pacific, over sea between 30° and 65° N:

- Lows are followed from one 6-hourly field to the next by their pressure
  minimum.
- *Deepening case:* a low's 24 hours of fastest fall, if it meets the
  explosive definition. One per low.
- *Steady case:* a low that falls by less than 40 % of that rate in its
  fastest 24 hours, matched by ocean, latitude and starting pressure.

Twenty-four cases of each kind in each population: 96 in all. Each forecast
starts 24 hours before its window, so the window is forecast hours 24 to 48.

### Stage 0: does ERA5 itself separate the tropical cases? (no GPU)

FCN3's target is ERA5. If ERA5's own storms do not deepen more in the
deepening windows than in the steady ones, FCN3 has nothing to learn here and
the tropical half stops before any GPU is used. The winter cases are defined
from ERA5, so they pass this stage by construction.

### Stage 1: forecasts

Each case: 8 members, 12 steps (72 hours), true inputs.

### Stage 2: single steps

The Sun study's cleanest results came from single steps, where nothing has
time to diverge. For 12 cases of each kind in each population, one step from
each of the four 6-hourly ERA5 states inside the window, 2 members. If the
model's 6-hour fall follows ERA5's, the study can be single-step.

### Measurements

1. **Where the storm is.** The pressure minimum nearest to the previous
   position, within 300 km (tropical) or 700 km (winter), starting from the
   reference position. A pressure minimum is a point lower than everything
   within 1° each way. With none in reach the storm counts as lost for that
   case. The same follower is run on ERA5. (Changed from "the lowest pressure
   in reach"; see "Changes since the plan was agreed".)
2. **Deepening.** Pressure at the window's end minus at its opening, for each
   member. Never the deepening of the ensemble mean, which smooths.
3. **Separation.** The chance that a random deepening case has a larger
   forecast fall than a random steady case (AUC), on each case's median
   member.
4. **Reported, not scored:** highest 10 m wind within the same radius, and
   best-track wind and pressure for the tropical cases.

### The bar, per population

| Check | Pass |
|---|---|
| Stage 0 (tropical): ERA5 separates the cases | AUC of 0.75 or more |
| Stage 1: FCN3 separates the cases | AUC of 0.75 or more |
| Stage 1: size | Median fall in deepening cases at least half of ERA5's |
| Stage 1: position | Forecast centre within 200 km (tropical) or 300 km (winter) of ERA5's when the window opens; others set aside and counted |
| Stage 2: single steps | Correlation of 0.5 or more between the model's and ERA5's 6-hour change |

**Outcomes.** A population that passes stage 1 goes forward. If both pass,
the choice between them is the user's; winter storms are the safer study and
tropical storms the one nearer the programme's target. One that separates but
falls short on size is discussed before going on. Stage 2 decides the design,
not whether to proceed.

## 4. Hypotheses

For the study that follows, stated now so the check is not read with
hindsight. Each is a claim about what sets the forecast's fall in pressure.
Shares are expected, not a single winner.

**Tropical storms**

- **Surroundings.** Shear, moisture and outflow within several hundred
  kilometres.
- **The warm sea, by its imprint.** Warm, moist air near the surface.
- **The storm itself.** Its own breadth, warm core and upright structure, as
  far as the grid holds them.
- **Place.** Being over sea and far from land, read from the masks.

**Winter storms**

- **The upper trough.** The approaching trough and jet do the work.
- **The temperature contrast** near the surface does.
- **Moisture.** The humid inflow does, standing in for the heat it would
  release. Model experiments that switch that heating off find its share
  varies widely from storm to storm, so there is a literature to compare
  with. (Recalled, not re-checked.)

| Measurement | Surroundings / upper trough | Warm sea / moisture | The storm itself / temperature contrast | Place |
|---|---|---|---|---|
| Dry the air around the storm | Small change | Fall shrinks with the dose | Small change | None |
| Weaken shear or the upper trough | Fall changes with the dose | Small change | Small change | None |
| Cool the lowest levels beneath the storm | Small change | Fall shrinks with the dose | Small change | None |
| Give the storm another case's surroundings | Fall follows the surroundings | Depends on what is swapped | Fall stays with the storm | None |
| Tell the model the sea beneath is land | None | None | None | Fall shrinks |
| The same edit 2,000 km away | None | None | None | None |

## 5. Interventions

Same principle as the Sun study: one thing changed, identical noise, so the
difference is caused by the change. Cleanest first.

| Name | Edit | Notes |
|---|---|---|
| Control | none | |
| Sea called land | Under the storm, within 500 km, swap the land and sea masks | A fixed input like the Sun, so the existing block swap works unchanged. Tropical storms weaken over land; the model should know it |
| Drier or moister | Scale humidity at 850 to 500 hPa by 0.6 to 1.2 between 200 and 800 km | Also total column water vapour, kept consistent |
| Cooler or warmer below | Shift 2 m and 1000 hPa temperature and humidity within 800 km, as a warmer or cooler sea would | The stand-in for sea temperature |
| Weaker upper trough | Above 400 hPa in a box upstream, blend toward the mean of the surrounding days | Winter storms |
| More shear | A wind growing with height, 0 at 850 hPa to 5, 10, 20 kt at 200 hPa | Tropical storms. Out of balance with temperature; treat with caution |
| Swapped surroundings or core | Outside or inside 400 km, another case's fields | Seam at the join |
| Far-away edit | The humidity or temperature edit centred 2,000 km away | Must do nothing in 48 hours |

Every edit to the weather itself takes the model off the states it was
trained on, which the Sun shifts did not. Dose series, sign reversal, the
far-away placebo and swaps between real cases are the defence.

## 6. What success looks like

Proposals for the intervention stage.

- **A condition is used** if the response grows with the dose, reverses with
  its sign, and exceeds the spread between members with no edit.
- **Placebo:** the far-away edit gives under 10 % of the local response.
- **Shares:** in swaps, the part that carries over 0.6 of the difference
  between paired cases is the main driver; 0.4 to 0.6 is a mixture.
- **Repeat:** the headline holds for a second draw of noise and a second set
  of cases.

## 7. Where in the network

Only for edits with a clear response, and in single steps if stage 2 allows.

1. **Blocks.** For the mask edit, hand chosen blocks the edited mask
   (`_blocks_shown`, as built). For edits to the weather, give one block's
   output near the storm the values it had in the paired forecast. That hook
   is new but small.
2. **Units.** Rank a block's units by their exact share of what it writes,
   then swap the leading 1, 2, 4, … (`_units_taking`, `inside.py`). Not by
   how much their activity changes, which misled in the Sun study.
3. **Compare with the Sun.** Blocks 0, 4 and 5 carried the Sun, with
   land-only units in blocks 4 and 5. Whether the same blocks and units carry
   "over sea" for a storm is a direct test of what those units mean.

Gradients stay out of scope: they do not fit on one 80 GB GPU.

## 8. What we need

Everything runs on the existing cloud image.

| Stage | Model steps | Estimate |
|---|---|---|
| Stage 0 | none | CPU only: sea level pressure around 48 storms, and three months of it over two oceans |
| Smoke: one case of each population, two members | 48 | minutes |
| Stage 1 | 9,216 | about 2.6 hours of model time at the measured 1.03 s per step |
| Stage 2 | 384 | minutes of model time, but 192 starting states to fetch |
| Interventions | 15,000 to 25,000 | 5 to 8 GPU-hours |

The check is about 4 GPU-hours if fetching starting states is quick. How long
a fetch takes was not recorded in the Sun study; the smoke run measures it. At
roughly $4 to $5 per H100-hour (Modal's price to be confirmed) the check is
about $15 to $20.

Storage: a full-resolution box of sea level pressure and 10 m wind around
each storm, per forecast.

## 9. Threats to validity

- **The tropical question may be empty.** If ERA5 barely deepens in these
  windows, there is nothing to study. Stage 0 exists to find that out for
  free.
- **Tropical results say nothing about the inner core** or about forecasting
  rapid intensification. They are about the broad storm and its surroundings.
- **Edits the model never saw**, as in section 5.
- **Small samples.** Twenty-four against twenty-four leaves an AUC uncertain
  by about ±0.15. Cases from one or two seasons share their background state.
- **A wrong track looks like a wrong depth.** Hence the position check.
- **Chaos over several steps.** Paired noise, several members and the spread
  with no edit separate the edit from divergence. Single steps avoid it.
- **Following a pressure minimum can jump** to a neighbouring low, more so in
  winter. Jumps are detected by speed and the case set aside.
- **Winter cases are chosen from ERA5 and scored against ERA5.** That is
  fair for asking what FCN3 learned; it says nothing about the real
  atmosphere beyond ERA5.
- **Analyses conceived after seeing results** will be labelled as such.

## 10. Still to confirm

- That ERA5 for 2023 and 2024 is in the source the image uses.
- FCN3's training years. The paper and model card differ; 2023 and 2024 are
  outside both.
- Fetch time for a starting state.
- That the swapped masks reach the blocks the way the Sun did.

## 11. Order of work

1. Locally, with tests on a toy model: case selection, storm following,
   deepening, separation and the verdict.
2. Stage 0 on CPU.
3. Smoke run.
4. Stage 1 and stage 2. **Decision point.**
5. Interventions, cleanest first.
6. Blocks, then units.

GPU runs start only with the user's go-ahead.

## Changes since the plan was agreed

Made while building the check, before any forecast was scored.

- **Three winters, not one.** December 2023 to February 2024 held only 9
  explosive lows by the rule above, short of the 24 the plan calls for. The
  cases are now drawn from the winters of 2021–22, 2022–23 and 2023–24
  together. The rule is unchanged.
- **The follower takes the nearest pressure minimum, not the lowest pressure
  in reach.** A young low often sits on the flank of a deeper one, and the
  lowest pressure in reach is then on the slope toward its neighbour. The
  first follower lost 32 of the 48 winter lows in ERA5 this way, in the very
  fields the cases were drawn from. The new one finds 43. It uses the same
  definition of a pressure minimum as the case finder.
- **Winter reach is 700 km, not 500 km**, the distance the case finder allows
  a low to travel between 6-hourly fields.
- **The check runs on ALCF**, not Modal: forecasts on Sophia's 40 GB A100s,
  everything without the model on Crux, results on Eagle. The model decodes
  its pressure levels four at a time there, as it now does everywhere, to fit
  in 40 GB. A step takes 2.06 s on an A100 against 1.03 s on an H100, so
  stage 1 is about 5.3 GPU-hours of model time rather than 2.6. Each job also
  spends about 6 minutes building the model and about 15 seconds fetching
  each starting state, so stage 1 is about 6.5 GPU-hours and stage 2 about
  1.5. The storms are forecast eight to a call, because the Sophia endpoint
  ends any call that has not returned in 50 minutes. Forecasts are not bit-comparable between the two kinds of GPU,
  so a study stays on one.
- **Earth2Studio's memory pooling is off on Sophia.** With it on, building
  the model took 48 minutes in the one job that tried it; with it off, between
  2 and 6 minutes in most jobs, but one call stalled the same way. So
  pooling was not the cause, and the cause is not known.

## Sources

Read directly: IBTrACS v04r01; the repo's own Sun-study results. From a
literature pass, not re-checked: ERA5 storm intensity (Bourdin et al. 2022,
Xu et al. 2024, Sun et al. 2025); intensity forecasts of ERA5-trained models
(DeMaria et al. 2024, arXiv 2409.06735); FCN3's cyclones against ERA5
(Chalumeau et al. 2026, arXiv 2610.22077). Recalled, not re-checked: Kaplan
and DeMaria 2003; Sanders and Gyakum 1980; Holland 1980 for the profile in
section 1.
