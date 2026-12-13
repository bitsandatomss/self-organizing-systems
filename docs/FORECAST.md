# Forecasting density with an exact fallback

The question is whether a forecast can replace **all future updates for one density query**.
The caller knows the ECA rule and has the last six exact grids, including the current
state. A periodic grid has 96 cells. The standard query asks for the fraction of live
cells at each of the next 24 steps. A tolerance of 0.10 means ten percentage points
at every step. The returned curve cannot seed a later microscopic simulation.

## Reproduce

```powershell
python -m pas forecast --device cpu --output-dir outputs/forecast
python -m pas forecast --seed 1 --rules 30,90,110,184 --device cpu --output-dir outputs/replicate
```

Use a different directory for each run. The default command replaces existing files with
the same names. The quick configuration reduces sample counts and training epochs, so
calibration groups can be small. Use `--help` to customize the split sizes.

## Protocol

1. **Train** on 256 independent Bernoulli(0.5) initial grids per rule. Each grid yields a
   single prefix and future. The shared GRU reads six coarse features per frame and the
   eight rule bits, then predicts all leads directly. Train with squared error for 60 epochs.
   The features include redundant transition and run rates inherited from the macro model.
2. **Tune** on 128 new grids per rule. Select the method with smallest average
   maximum absolute path error. In tie order the candidates repeat the latest density,
   repeat the last two densities, use training means per rule and lead, or use the GRU.
   Freeze a second choice here, the median fraction of unlike adjacent cells in the
   last frame. This partitions each rule into two groups at or below the median and above.
3. **Calibrate** on 256 more grids per rule. Each path contributes one score, its maximum
   absolute error across leads. Within each rule and group, take the one-indexed order
   statistic at `ceil((n+1)(1-alpha))`. Use radius 1 when that exceeds n, including empty
   groups. A band is the selected prediction plus or minus this radius clipped to [0,1].
4. **Serve** the selected curve if its group radius fits the tolerance. Otherwise evolve
   the last exact state for the full requested horizon. No future observations enter the
   decision. The evaluator separately simulates every reference path and scores every
   candidate. A second exact rollout with the central bit flipped measures sensitivity.
   This is a damage diagnostic, not a learned microscopic error.
5. **Test** on 256 new grids per rule in each domain. The matched domain uses the
   training distribution. The stress test starts at Bernoulli(0.15) with all gates frozen.
   Each split has a separate random stream keyed by seed, rule and split. Repeated states
   are possible by chance or convergence. This measures new starts for known rules.

## Reading the evidence

[Israeli and Goldenfeld](https://arxiv.org/abs/nlin/0309047) motivate testing coarse
observables separately. Predicting density alone establishes neither an exact coarse
evolution law nor reproduction of structures. A trivial constant predictor can be
competitive on a highly disordered rule.

The simultaneous band follows the split-conformal principle described by
[Diquigiovanni, Fontana and Vantini](https://arxiv.org/abs/2106.01792).
Under exchangeability within each fixed group, a new path's score rank among calibration
scores and itself is uniform up to ties. The rounded rank gives at least 1 − alpha
marginal coverage over calibration and a new path. This does not guarantee coverage for
a particular fitted band, a given prefix, a shifted population or the accepted subset.
The last distinction matters because acceptance depends on calibration. As in
[selective prediction](https://arxiv.org/abs/1705.08500), inspect acceptance and errors
together. Choosing tolerance after exploring the test set needs independent validation.

The report counts avoided **future exact steps**. Each rejected query costs the full
horizon. Training, tuning, calibration, prefix acquisition, auditing and inference are
outside this count. There is no timing advantage implied. For closed simulation, obtaining
a later exact grid would require replaying skipped steps.

## Reuse a trained run

```python
from pas.ca.elementary import random_states, rollout
from pas.experiments.forecast import Forecaster

engine = Forecaster.load("outputs/forecast")
c = engine.config
rule = c.rules[0]
prefix = rollout(random_states(8, c.width), rule, c.window - 1).swapaxes(0, 1)
density, raw_radius, used_exact = engine.predict(rule, prefix, tolerance=0.10)
```

Pass binary grids in chronological order with shape (batch, window, width).
The caller is responsible for valid histories. The loader runs on CPU. Small numerical
differences are possible across devices.

| Artifact | Contents |
|---|---|
| report.html | Offline tolerance and domain explorer |
| forecast.json, gru.pt | Configuration, training history, versions, gates, weights |
| trajectories.csv | One row per test path with candidate MAEs, peak error and decision |
| summary.csv | Per-rule averages, including fraction exact and raw coverage |
| horizons.csv | Mean errors and microscopic damage at each lead |
| frontier.csv | Tolerance sweep, exact cost, misses overall and among accepted paths. Empty conditional rates mean zero acceptance |
