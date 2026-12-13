# Transfer across collective dynamics

Run `python -m pas transfer` from the project root. The CPU study writes to
`outputs/transfer`. Use `--quick` for a smoke test. For an independent replication,
choose a new seed range and output directory.

```powershell
python -m pas transfer --seed 30 --repeats 5 --output-dir outputs/transfer_30
```

## Findings from the default run

Seeds 0–2 yielded 3,456 held-out paths across both sizes. The values below are
mean absolute errors in global order, averaged across leads, regimes and seeds.

| Family | Size | Persistence | Frozen | Adapted | Local |
|---|---|---:|---:|---:|---:|
| Cyclic | Original | 0.1505 | 0.2032 | 0.1318 | 0.1201 |
| Flock | Original | 0.0741 | 0.1051 | 0.0617 | 0.0461 |
| Life | Original | 0.1068 | 0.1264 | 0.1008 | 0.0857 |
| Oscillators | Original | 0.0597 | 0.1791 | 0.0407 | 0.0339 |
| Cyclic | Larger | 0.0920 | 0.1474 | 0.1069 | 0.0968 |
| Flock | Larger | 0.1510 | 0.1662 | 0.0986 | 0.0783 |
| Life | Larger | 0.0864 | 0.1082 | 0.0702 | 0.0619 |
| Oscillators | Larger | 0.0398 | 0.1922 | 0.0336 | 0.0258 |

Across all 24 family × size × seed comparisons, persistence beat frozen,
adapted beat frozen, and local beat adapted. The simple drift correction also
beat adapted in 17 of 24 comparisons. The transferred forest added no consistent
advantage over inexpensive target-only learning. Retain persistence as a control,
especially on larger cyclic lattices where it beat every other method on average.

For frozen forecasts on original-size systems, pooled source bands covered 35.4%
to 77.3% of paths across families. Target calibration raised this to 88.2%–92.6%
by widening bands. For example, the cyclic mean radius increased from 0.213 to
0.560 on a unit scale. On larger flocks the same target calibration covered just
74.1% of paths. These measurements favor checking calibration on the intended
system size. They do not establish that all representations fail to transfer.

## What is held out?

Each of four folds excludes **all three regimes** of one family from the source
model and its calibration set. The same model architecture, observables and budgets
apply across folds. Each path supplies exactly one input and one future. The input
contains no simulator name, rule bits, parameter, grid size or target identity.
Regime identity is used when collecting local examples and applying local corrections.

The default study uses three seeds (0–2). Each seed and regime has independent
streams for training (96), adaptation (16), calibration (48), test (48) and larger
test (48). One source model sees 864 paths. For each held-out regime the frozen
forecast uses zero target examples. Adapted point forecasts use 16 labeled trajectories.
**Matched uncertainty intervals require a further 48 paths** per target regime.
The study does not fit anything to the larger test size. Streams are keyed by seed,
regime index and split. Within a stream paths are generated in chunks of 16.
The folds reuse training families and are not independent statistical replicates.

## Common measurements

Represent each site or agent by a unit complex number z. Observe eight frames of
three statistics and forecast the next 16 values of R = |mean(z)|.

- Global order R measures concentration of phases. A uniform spread can give zero.
- Local alignment is the mean cosine of neighbor phase differences. Lattices use
  four axial neighbors for measurement, even if the update uses eight. Moving agents
  exclude self from this statistic and contribute zero if isolated.
- Temporal alignment averages the cosine of the phase change since the last frame.
  The first frame is compared with itself.

Global order is deliberately incomplete. A binary grid uses z = 2x − 1, so R is
absolute density imbalance. Extinction and full occupancy both score one. A spatial
wave can have low global order despite strong local alignment. For flocks R measures
heading polarization. Only this normalized observable is compared across families.
The benchmark makes no claim about predicting a particular spiral, glider, cluster,
or agent trajectory.

## Systems and conventions

Lattices are periodic, initially 16 × 16 and enlarged to 24 × 24. All updates are
synchronous. Parameters are study choices.

| Family | Dynamics | Regimes |
|---|---|---|
| Life-like | Eight neighbors, independent initial occupancy 0.35 | B3/S23, B36/S23, B2/S |
| Cyclic | Uniform random states. Advance one state modulo k when at least m of eight neighbors have the successor state. Map state j to angle 2πj/k. | (k,m) = (4,2), (8,1), (12,1) |
| Phase oscillators | Random uniform phases, fixed independent normal frequencies with SD 0.25. Euler step 0.2 times frequency plus coupling times the mean sine of neighbor minus own phase, with the step applied to both terms. | Coupling 0.4, 1.5, 4 |
| Moving flock | Uniform positions and headings, periodic square of side 4 or 6 with 64 or 144 agents. Average headings within unit radius including self, add uniform noise in [−η/2,η/2], then move 0.25 along the new heading. Keep prior heading before noise if the mean vanishes. | η = 0.3, 2, 4.5 radians |

The cyclic model follows the successor threshold construction in
[Fisch, Gravner and Griffeath](https://www.stat.cmu.edu/~cshalizi/462/readings/fgg.pdf).
The oscillator model uses local sinusoidal coupling as in
[locally coupled Kuramoto systems](https://arxiv.org/abs/1009.6004).
The flock is a variant of [Vicsek et al.](https://doi.org/10.1103/PhysRevLett.75.1226).
These are controlled numerical experiments. For oscillators the reference is the
specified discrete integrator. For flocks future noise is unobserved, so even known
dynamics do not determine the realized future from the prefix.

## Comparisons

Each method uses the same paths. All predictions are clipped to [0,1].

| Method | Information and prediction |
|---|---|
| Persistence | Repeat the last R |
| Cycle 2 | Repeat the last two observations |
| Frozen | An extremely randomized tree ensemble learns the vector of changes from the last R on other families only |
| Drift | Add the mean per-lead change from local adaptation paths to the last R |
| Local | Fit the same forest from scratch on local adaptation paths |
| Adapted | Add the average signed residual of the frozen model on local adaptation paths to its predictions |

Both forests use 64 trees and at least two examples per leaf by default. The
point metric is mean absolute error over future steps. For a transfer benefit,
compare frozen with both zero-example baselines and adapted with both local
alternatives. A correction can improve a poor source model and still lose to
learning from scratch. Per-seed differences are paired on identical paths.
Negative values favor the first method. Three seeds and handpicked regimes are
insufficient to claim a universal ranking.

The [calibration protocol](FORECAST.md) uses maximum error over the whole future.
For frozen predictions compare one radius pooled across nine source regimes against
a separate radius per target regime. The pooled source radius is a diagnostic.
Only target calibration with exchangeable same-regime test paths has the usual
finite-sample marginal interpretation. Check radius alongside coverage because a
full-range interval always covers. Intervals are evaluated offline. There is no
assumption that replay can reveal the actual future noise of a moving flock.

## Artifacts

- `report.html` contains comparisons, expandable paired seed differences, regime
  breakdowns, horizon errors and the calibration audit.
- `paths.csv` contains path-level errors, radii and coverage. Source columns apply
  to the frozen model only.
- `paired.csv` holds paired seed means and differences. `summary.csv` averages
  over seeds, paths and regimes at each size.
- `horizons.csv` holds predicted and true means and mean absolute errors by lead.
- `config.json` records the configuration and regime definitions. Rerunning fits
  the models again. This study does not save trained forests.
