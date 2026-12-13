# Predictability-Aware Surrogates: Research Notes

## 1. Question

Given a self-organizing system with an exact but expensive update rule, when is a learned
surrogate useful? The naive answer is "when its one-step accuracy is high." That answer is
incomplete. A local surrogate can be almost perfect on the next state and still diverge
quickly because errors are amplified by the dynamics. The useful question is:

> Given a fixed budget of exact work, which allocation of that work minimizes trajectory
> error over a horizon?

This framing separates three quantities that are often conflated:

1. **Local fidelity**: probability of predicting the next cell correctly.
2. **Rollout fidelity**: how long an autonomous surrogate trajectory stays close to exact.
3. **Macro fidelity**: whether coarse observables (density, entropy, damage) remain useful
   after microscopic error has saturated.

The framework measures all three and evaluates policies on a **cost-accuracy frontier**,
not on accuracy alone.

## 2. Formal setup

Let the exact system be a deterministic map

```
x_{t+1} = F(x_t),    x_t in X,    F = local rule applied synchronously.
```

For ECA, `X = {0,1}^L` and the local rule is a Boolean function of three bits. For
Life-like CA, `X = {0,1}^{HxW}` and the local rule is a Boolean function of the nine-cell
neighbourhood, specified by birth/survival counts.

A surrogate is a parameterized map

```
x_{t+1} = S_theta(x_t; c),
```

where `c` is optional context (rule bits, parameters, boundary conditions). A rollout of
length `T` produces `S_theta^T(x_0)`; the microscopic error at time `t` is the fraction of
cells that differ from `F^t(x_0)`.

The exact update is a **local function of a finite neighbourhood**. This is a strong
inductive bias. A model that represents `rule_bits x neighbourhood_onehot` bilinearly can
represent an ECA rule table exactly; a generic MLP must discover the same composition from
data. The cross-rule experiment tests whether that matters when the rule is held out.

## 3. Why partial support matters

If training data covers every local neighbourhood that occurs at test time, a sufficiently
expressive local model can fit the rule table and the rollout can be exact (up to
optimization error). That is a useful sanity check, but it is not the interesting regime.

The atlas and hybrid experiments therefore withhold selected neighbourhood patterns during
training (`holdout_patterns`). The surrogate sees a **partial local law**. At test time it
encounters unseen patterns, and its errors are amplified by the dynamics. This creates a
controlled distribution shift without hiding the exact rule from the experimenter.

`SupportMonitor` records which local patterns were observed in training. At rollout time,
the novelty fraction is the fraction of cells whose neighbourhood was never observed. This
is a cheap, interpretable uncertainty signal that is complementary to ensemble
disagreement: an ensemble can agree confidently on an unseen pattern if all members share
the same blind spot.

## 4. Predictability atlas

For each ECA rule the atlas records:

- **one-step accuracy** on held-out states;
- **microscopic horizon** at 1%, 5%, and 10% error;
- **final and mean error**, **error AUC**;
- **density MAE** and density correlation;
- **entropy MAE**;
- **damage-front slope** from perturbation experiments;
- **compressibility** and **periodicity** of the exact trajectory;
- **Wolfram class** (I-IV) and the rule's equivalence orbit.

The atlas is a map of *learnability and predictability*, not a leaderboard. Two rules can
have the same one-step accuracy and very different horizons; two rules can have poor
microscopic horizons but predictable densities. The report shows those distinctions
directly.

Damage spreading is included because it is an independent, model-free measure of
sensitivity. A local perturbation that grows linearly or exponentially predicts a short
surrogate horizon better than one-step accuracy alone. Compressibility is included because
regular trajectories are easier to predict in a coarse sense, but high compressibility can
also mean the trajectory is frozen or periodic and therefore trivially predictable.

## 5. Cross-rule learnability

The cross-rule experiment asks: *can one model condition on a rule description and predict
a rule it has never seen?*

Protocol:

1. Enumerate ECA rules and group them into reflection/complement equivalence orbits.
2. Split **orbits**, not individual rules, into train and test sets. This prevents mirror
   and complement variants from leaking across the boundary.
3. Train a generic rule-conditioned MLP on `(neighbourhood, rule_bits) -> next_bit`.
4. Train a factorized model on the same data. Its score is a bilinear interaction between
   rule bits and a one-hot neighbourhood, matching the algebraic form of an ECA rule table.
5. Evaluate one-step accuracy and autonomous rollout horizon on held-out rules.
6. Train per-rule baselines on a subset of held-out rules as an upper reference.

The scientific claim is deliberately narrow. A factorized advantage is evidence that the
right inductive bias transfers compositionally within this finite rule family. It is not a
claim that generic neural surrogates cannot learn rule-conditioned dynamics, and it is not
a claim about larger radii, non-Boolean states, or asynchronous systems. A negative result
would be equally useful: it would show that exposing a rule description is not sufficient.

## 6. Adaptive fidelity and oracle semantics

The scheduler makes a decision at every step: use the surrogate or call the exact oracle.
The cost model distinguishes three oracle actions because they have different semantics:

### `step`

```
x_{t+1} = F(x_t)
```

where `x_t` is the *current* state, which may already be wrong. Cost: one exact update.
This is cheap but it does not repair accumulated drift. It is the right model for a
hardware accelerator or a local exact kernel that can advance one step, not for re-running
a closed simulator from the beginning.

### `resync`

```
x_{t+1} = F^{t+1 - tau}(x_tau)
```

where `x_tau` is the last known-true state. Cost: the skipped interval. This is the honest
cost of correcting a closed deterministic simulator. The experiment shows that periodic
resynchronisation can recover the exact trajectory at resync points while paying for the
gap.

### `observe`

```
x_{t+1} = observed true state at t+1
```

Cost: one observation (unit cost by default). This models a sensor-rich system or an
external experiment where the true state can be measured. It is the regime in which
adaptive observation scheduling can genuinely save exact work. It is *not* a model of
re-running a closed simulator.

The scheduler policies are:

- `exact`: oracle every step.
- `surrogate`: no oracle.
- `periodic_step`: exact step every `k` steps.
- `periodic_observe`: observe every `k` steps.
- `uncertainty_*`: observe/step/resync when ensemble entropy, disagreement, or support
  novelty exceeds a threshold.
- `budget_observe_*`: uncertainty-triggered observation with a paced budget.
- `random_observe_*`: random observation under a budget.
- `support_*`: novelty-triggered oracle use.

The budget is paced across the horizon by default: at step `t` of `T`, the cap is
`budget * (t+1) / T`. This prevents a policy from spending the entire budget early and
then running open-loop for the rest of the trajectory. Pacing is a design choice, not a
universal optimum; it is exposed in the `Policy` dataclass.

## 7. Macro dynamics

Microscopic error often saturates near the difference between two independent states, while
coarse observables remain informative. The macro model is a GRU over a short history of
macro features (density, change rate, entropy, and related summaries) plus rule bits. It
predicts future macro features.

This is not intended to compete with the local surrogate on microscopic accuracy. It tests
a different question: *after the exact microscopic trajectory is lost, is there still
predictable coarse structure?* A positive answer motivates hybrid policies that switch
from microscopic correction to macro-level monitoring.

## 8. Surrogate-guided discovery

The discovery experiment searches the 2^18 Life-like rule space. The exact evaluator runs a
short rollout from random soups and computes a heuristic score:

```
score = complexity * persistence * balance * activity_factor
```

where:

- `complexity = clip(1 - compressibility, 0, 1)`;
- `persistence` is the fraction of steps with density away from 0 and 1;
- `balance = mean(4 * density * (1 - density))`;
- `activity_factor = 4 * a * (1 - a)`, with `a` the mean fraction of cells changing.

A random forest is trained online on evaluated rule bits and scores. New candidates are
proposed by mutating top rules and by random/crossover proposals; acquisition is
`mean + beta * std`. Every proposed rule is then evaluated exactly. Random search with the
same exact-evaluation budget is the baseline.

This is a surrogate-guided **search** experiment, not a surrogate-only evaluator. The
random forest never supplies the reported score. The fitness is a proxy for structured,
non-absorbing dynamics; it is not a test for self-replication, open-ended evolution, or
biological plausibility. The natural next step is to replace the proxy with a target such
as glider persistence, growth from a seed, or a reproduction-like invariant.

## 9. Experimental protocol

Recommended protocol for a serious run:

1. Fix a seed set (at least 3-5 seeds).
2. Use full atlas rules or a pre-registered subset spanning all Wolfram classes.
3. Use a held-out set of initial conditions that is disjoint from training ICs.
4. Report both microscopic and macro metrics, plus exact cost.
5. Report the cost-accuracy frontier, not a single policy.
6. For cross-rule, split equivalence orbits and report per-class results.
7. For discovery, compare against random search under the same exact-evaluation budget and
   report top-k means, not only the single best rule.
8. Save configs and artifacts; do not compare runs with different holdout patterns or
   horizons.

The CLI writes `config.json`/`*.json` for this reason.

## 10. Findings and interpretation

The quick experiments in this repository illustrate the intended logic:

- **One-step accuracy is not rollout accuracy.** A local model can fit most transitions
  and still diverge once an unseen pattern is amplified.
- **Cheap exact steps do not repair drift.** `periodic_step` spends oracle budget but its
  mean error stays close to the open-loop surrogate.
- **Observation is different from stepping.** `periodic_observe` and budgeted observation
  reduce error substantially at the same nominal exact-cost fraction, because they replace
  the drifted state with the true state.
- **Resynchronisation is honest but expensive.** It recovers the exact trajectory at resync
  points, but the cost is the skipped interval. For a closed simulator this is the correct
  accounting.
- **Support and disagreement are complementary.** Ensemble disagreement is cheap but can be
  confidently wrong; novelty directly flags unseen local patterns.
- **Rule structure matters for transfer.** The factorized model is exact on rule 30 in the
  full-coverage regime and transfers better to held-out rules in the quick cross-rule run.
- **Discovery gains are modest.** Random search is a strong baseline in a 2^18 space; the
  learned acquisition helps mainly by concentrating evaluations near high-scoring regions.

These are demonstrations, not definitive empirical claims. The full configurations and
multiple seeds are required before comparative conclusions.

## 11. Threats to validity

- **Finite rule family.** ECA has 256 rules and radius 1. Results may not transfer to
  larger radii, non-Boolean alphabets, asynchronous updates, or continuous state.
- **Exact simulator is cheap.** ECA is not a wall-clock surrogate speedup benchmark. The
  contribution is the measurement and decision framework.
- **Observation model.** Unit-cost observation is an assumption. If observation is as
  expensive as simulation, `observe` is not available and `resync` is the relevant repair.
- **Partial-support design.** Holdout patterns create a specific kind of distribution
  shift. Other shifts (new boundaries, parameter drift, noise) may behave differently.
- **Ensemble calibration.** Disagreement is not a calibrated error probability. Support
  novelty is binary and local; it does not capture global novelty.
- **Fitness proxy.** The discovery score rewards incompressibility, persistence, balance,
  and activity. It can favor chaotic or visually busy rules that are not self-organizing in
  a meaningful sense.
- **Single architecture family.** The atlas uses local MLPs. A transformer or a
  physics-informed architecture could change the horizon map.
- **Small-sample quick runs.** The quick configurations are for smoke testing; they are not
  powered for statistical claims.

## 12. Extension roadmap

1. **Larger neighbourhoods and alphabets.** Radius-2 ECA, Greenberg-Hastings, cyclic CA,
   and continuous coupled-map lattices.
2. **Better uncertainty.** Deep ensembles with calibration, Bayesian last layers, conformal
   prediction, and OOD detectors trained on local pattern statistics.
3. **Learned latent dynamics.** Compare local surrogates with latent state-space models
   (e.g., Koopman-style or recurrent encoders) on macro predictability.
4. **Optimal scheduling.** Treat oracle allocation as a finite-horizon Markov decision
   process; compare learned policies with the heuristic policies here.
5. **Closed-loop experimental design.** Allow the policy to choose *where* to observe, not
   just when; connect to active learning and Bayesian experimental design.
6. **Self-organization objectives.** Replace the discovery proxy with glider/oscillator
   persistence, seed growth, damage resilience, and reproduction-like invariants.
7. **Real systems.** Agent-based models, PDE solvers, compiler/runtime experiments, and
   live systems where the exact oracle is genuinely expensive.
8. **Statistical protocol.** Multi-seed confidence intervals, paired tests across rules,
   and pre-registered holdout sets.
9. **Hardware.** Batch exact oracles and surrogates efficiently; measure wall-clock and
   energy, not only cell-step cost.

## 13. Background reading

- S. Wolfram, *A New Kind of Science* (2002), and the classification of elementary CA.
- C. G. Langton, "Computation at the edge of chaos" (1990).
- J. P. Crutchfield, "Between order and chaos" (2012).
- J. Pathak et al., "Model-free prediction of large spatiotemporally chaotic systems from
  data" (2018).
- Z. Lu et al., "Reservoir observers: Model-free inference of unmeasured variables in
  chaotic systems" (2017).
- W. Gilpin, "Cellular automata as convolutional neural networks" (2019).
- M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks" (2019).
- B. Shahriari et al., "Taking the human out of the loop: A review of Bayesian
  optimization" (2016).
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning* (2009),
  for the bias-variance and model-selection framing.

These references motivate the framing; the repository's claims are limited to the
experiments actually implemented here.
