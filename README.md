# Predictability-Aware Surrogates

A research framework for learning **when a cheap surrogate can be trusted**, and when an
exact simulator, a resynchronisation, or a sensor observation is worth paying for.

The test beds are elementary cellular automata (ECA) and Life-like 2D automata, where
ground truth is exact and cheap enough to run controlled experiments. The framework is
built around a distinction that is easy to blur:

| Oracle action | What it buys | What it costs | Does it repair drift? |
|---|---|---|---|
| `step` | one exact local update from the *current* state | 1 step | no |
| `resync` | replay from the last known-true state | the skipped interval | yes |
| `observe` | true current state from a sensor/external system | 1 observation | yes |
| exact | run the whole trajectory | every step | yes |

A surrogate can be accurate one step ahead and useless after a few dozen steps. A cheap
exact step does not fix that if the state has already drifted. This project measures those
failure modes, trains local and rule-conditioned surrogates, builds a predictability atlas,
and evaluates adaptive-fidelity policies on a cost-accuracy frontier.

## Quick start

```powershell
python -m pip install -e ".[dev]"
python -m pas transfer --quick
Start-Process outputs/transfer/report.html
python -m pas forecast --quick --device cpu
Start-Process outputs/forecast/report.html
```

The **transfer study** withholds entire families of dynamics. Compare Life-like grids,
cyclic automata, coupled oscillators and moving flocks. Measure how a frozen model
compares with simple forecasts and how much a few labeled target paths help.
Run `python -m pas transfer` for all three seeds and both system sizes.
See the [transfer protocol](docs/TRANSFER.md) for assumptions and interpretation.

The **forecast lab** tests whether a short observation history can replace a full
rollout for density prediction. Compare a GRU with three cheap baselines, change the
tolerance in the offline report, and check what happens when initial density shifts.
Drop `--quick` for the full ten-rule study. See the [protocol and inference API](docs/FORECAST.md).

To try the original simulation demo on a CUDA machine, run

```powershell
python -m pas demo --device cuda --output-dir outputs/demo
```

`demo` checks the Life glider, trains a rule-30 surrogate, runs a small hybrid experiment,
and writes an HTML report.

Run all quick experiments:

```powershell
python -m pas all --output-dir outputs
```

Or run one family:

```powershell
python -m pas atlas --quick --output-dir outputs/atlas
python -m pas hybrid --quick --output-dir outputs/hybrid
python -m pas cross-rule --quick --output-dir outputs/cross_rule
python -m pas discovery --quick --output-dir outputs/discovery
```

Use `--help` on any subcommand. `--device cpu` forces CPU. The seed is global:
`python -m pas --seed 3 atlas --quick`. Output directories can be given before or after the
subcommand.

If the `pas` console script is not on `PATH` after installation, use `python -m pas`.

## What is implemented

- **Exact engines**
  - ECA: all 256 rules, periodic/fixed boundaries, reflection/complement equivalence,
    88 orbit classes, Wolfram classes.
  - Life-like CA: `B/S` notation, 18-bit rule encoding, periodic/fixed boundaries,
    random soups, glider regression.
- **Collective dynamics**
  - Cyclic threshold updates, locally coupled phase oscillators and noisy flocking.
  - Shared order and alignment features, held-out-family forecasts, paired local
    baselines, scale shifts and whole-path calibration.
- **Local surrogates**
  - `LocalMLP`: per-cell MLP over a 3-neighbourhood (ECA) or 3x3 neighbourhood (Life).
  - `FactorizedRuleModel`: bilinear rule-bits x one-hot-neighbourhood model, an exact
    inductive bias for ECA rule tables.
  - Ensembles for disagreement and predictive entropy.
  - `SupportMonitor`: novelty from unseen local patterns.
- **Predictability atlas**
  - One-step accuracy, microscopic horizon at 1/5/10% error, final error, density error,
    entropy error, damage-front slope, compressibility, periodicity, and Wolfram class.
  - Figures and a self-contained HTML report.
- **Adaptive fidelity**
  - Exact, open-loop surrogate, periodic step/observe, uncertainty-triggered,
    budget-paced, random, and support/novelty-triggered policies.
  - Honest resynchronisation cost and unit-cost observation.
- **Cross-rule learning**
  - Orbit-safe train/test split, generic conditioned MLP vs factorized model,
    per-rule baselines.
- **Surrogate-guided discovery**
  - Random forest acquisition over the 2^18 Life-like rule space, with random search
    under the same exact-evaluation budget.
- **Tests and reports**
  - Pytest suite for engines, models, support monitoring, and scheduler semantics.
  - Every experiment writes CSV/JSON artifacts and an HTML report.

## Example results

These are illustrative quick-run numbers on a laptop, not a benchmark. Re-run with the
commands above for your machine and seed.

**Local surrogates.** A rule-30 `LocalMLP` trained on full pattern coverage reaches 100%
one-step accuracy. With held-out neighbourhood patterns, one-step accuracy drops and
rollout error grows; the factorized model recovers the rule table exactly when its
training data covers the observed rule/neighbourhood combinations.

**Hybrid scheduling.** In a quick 3-rule run with four held-out neighbourhood patterns:

```
surrogate                 error ~0.47   exact-cost 0.00
periodic_step_4           error ~0.47   exact-cost 0.25
periodic_observe_4        error ~0.25   exact-cost 0.25
budget_observe_8          error ~0.25   exact-cost 0.25
support_budget_observe_8  error ~0.25   exact-cost 0.25
exact                     error  0.00   exact-cost 1.00
```

The important comparison is `periodic_step` versus `periodic_observe`: both spend 25% of
the exact budget, but only observation repairs accumulated drift. This is the central
scientific point of the scheduler experiment.

**Cross-rule learning.** In the quick run, the generic rule-conditioned MLP reaches
~0.98 one-step accuracy on 120 held-out rules, while the factorized model reaches 1.00.
The factorized advantage is an inductive-bias result for this finite rule family, not a
universal claim.

**Discovery.** The quick guided run gives top-10 mean ~0.97 versus ~0.96 for random
search under the same evaluation budget. Gains are modest because the fitness proxy is
noisy and 2^18 is small. Negative or weak results are reported, not hidden.

## Outputs

After a run, look for:

```
outputs/
  atlas/
    atlas.csv, atlas.json, config.json
    report.html
    *.png
    models/rule_XXX.pt        # when model saving is enabled
  hybrid/
    rollouts.csv, policy_summary.csv, rule_summary.csv
    hybrid.json, report.html, *.png
  cross_rule/
    cross_rule.csv, cross_rule.json, report.html, cross_rule.png
  discovery/
    evaluations.csv, top_rules.csv, known_rules.csv
    discovery.json, report.html, *.png
```

Reports are self-contained (embedded CSS, relative image links) and can be opened directly
in a browser.

## Defaults and reproducibility

- Default ECA atlas: 96 cells, 16 training ICs, 12 training steps, 64-step horizon,
  120 epochs, holdout patterns `(0, 7)`.
- Default hybrid: rules `(30, 45, 90, 110, 150, 184)`, 96 cells, 64 steps, 24 training ICs,
  three ensemble members, holdout patterns `(0, 1, 6, 7)`.
- The hybrid holdout is intentionally aggressive: it creates a surrogate with a real
  distribution-shift failure mode, which is the point of the scheduler comparison.
- All scripts set Python/NumPy/Torch seeds. Exact CA updates are deterministic; PyTorch
  training on GPU can still have small nondeterminism.
- `--quick` is a smoke/demo configuration, not the full study.

The ECA is exact and extremely fast. **This project does not claim a wall-clock speedup on
ECA.** It uses ECA to isolate the decision logic and measurement protocol that matter when
the exact model is expensive.

## Project layout

```
pas/
  ca/            exact ECA and Life-like engines, metrics
  models/        local MLPs, factorized rule model, ensembles, macro GRU
  hybrid/        oracle policies and support/novelty monitor
  atlas/         atlas experiment, figures, HTML report
  experiments/   hybrid and cross-rule drivers
  discovery/     surrogate-guided Life-like search
  report.py      shared HTML helpers
  utils.py       seeding, device, JSON, timing
  cli.py         command line entry point
tests/           pytest suite
docs/RESEARCH.md research framing, protocol, findings, and limitations
```

## Testing

```powershell
python -m pytest -q
python -m ruff check pas tests
```

The tests cover ECA rule semantics and symmetries, Life glider motion, rule encoding,
model output shapes and exact learnability, support novelty, and scheduler cost/drift
semantics.

## Limitations

- ECA and Life-like rules are small, discrete, and exactly simulable; they are controlled
  test beds, not evidence about a specific real-world system.
- The discovery fitness is a heuristic proxy for structured dynamics. It is not a
  self-replication or open-ended-evolution objective.
- `observe` assumes a sensor that can report the true state at unit cost. For a closed
  deterministic simulator, `resync` is the honest correction mechanism.
- Ensemble disagreement can be confidently wrong when all members share a blind spot;
  support/novelty is included for that reason, not as a complete solution.
- The atlas uses a single local architecture family. Conclusions are about that family and
  this data regime.
- Quick results are small-sample demonstrations. Use the full configurations and multiple
  seeds before making comparative claims.

See `docs/RESEARCH.md` for the formal setup, experimental protocol, and a longer
threats-to-validity discussion.

## License

MIT.
