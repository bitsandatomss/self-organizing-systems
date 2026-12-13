"""Uncertainty-aware oracle schedulers.

The scheduler is the practical heart of the project.  It decides, at every
step, whether to trust the surrogate or spend an exact oracle call.  A policy
is judged on two axes simultaneously:

* how much error it accumulates, and
* how many exact cell-steps it consumed.

Three oracle modes are deliberately distinguished, because they have very
different implications:

``step``
    Compute one exact transition from the *current* (possibly already wrong)
    state.  Cheap, but it does not repair accumulated drift.

``resync``
    Re-run the exact simulator from the last known-true state to the current
    time.  This repairs drift, but it costs the whole skipped interval.  It is
    the honest cost of correcting a closed deterministic simulator.

``observe``
    Obtain the true current state from a sensor or external system at unit
    cost, then continue.  This is the regime in which adaptive observation
    scheduling can actually save work.

The ECA is a controlled test bed for this scheduling logic.  The same logic
applies when the oracle is an agent-based model, a PDE solver, a compiler, or a
live operating-system experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ca.elementary import step as eca_step
from ..ca.life import LifeRule, life_step
from ..ca.metrics import trajectory_metrics
from ..models.ensemble import ensemble_probs_1d, ensemble_probs_2d
from ..models.local import LocalMLP
from ..utils import get_device
from .novelty import SupportMonitor


@dataclass(frozen=True)
class Policy:
    """A decision rule for when to invoke the exact oracle."""

    name: str
    mode: str
    period: int = 0
    entropy_threshold: float = 0.25
    disagreement_threshold: float = 0.25
    oracle_budget: int | None = None
    budget_pacing: bool = True
    random_probability: float = 0.0
    oracle_mode: str = "step"
    observe_cost: int = 1
    novelty_threshold: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        allowed = {"exact", "surrogate", "periodic", "uncertainty", "budgeted", "random"}
        if self.mode not in allowed:
            raise ValueError(f"unknown policy mode: {self.mode}")
        if self.oracle_mode not in {"step", "resync", "observe"}:
            raise ValueError(f"unknown oracle mode: {self.oracle_mode}")
        if self.mode == "periodic" and self.period < 1:
            raise ValueError("periodic policies need period >= 1")


@dataclass
class HybridResult:
    states: np.ndarray
    decisions: list[dict[str, object]] = field(default_factory=list)
    oracle_calls: int = 0
    oracle_cost_steps: int = 0
    surrogate_calls: int = 0
    oracle_cell_updates: int = 0
    n_cells: int = 0
    uncertainty_curve: np.ndarray = field(default_factory=lambda: np.zeros(0))
    disagreement_curve: np.ndarray = field(default_factory=lambda: np.zeros(0))
    novelty_curve: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def policy_name(self) -> str:
        return str(self.decisions[0]["policy"]) if self.decisions else "unknown"

    @property
    def exact_equivalent_calls(self) -> int:
        """Number of full-grid exact updates the policy effectively paid for."""
        return self.oracle_cost_steps


def make_policies() -> list[Policy]:
    """The standard comparison set used by the hybrid experiment."""
    return [
        Policy("exact", "exact", oracle_mode="step"),
        Policy("surrogate", "surrogate"),
        Policy("periodic_step_4", "periodic", period=4, oracle_mode="step"),
        Policy("periodic_step_8", "periodic", period=8, oracle_mode="step"),
        Policy("periodic_observe_4", "periodic", period=4, oracle_mode="observe"),
        Policy("periodic_observe_8", "periodic", period=8, oracle_mode="observe"),
        Policy("uncertainty_step_0.25", "uncertainty", entropy_threshold=0.25, oracle_mode="step"),
        Policy(
            "uncertainty_observe_0.10",
            "uncertainty",
            entropy_threshold=0.10,
            disagreement_threshold=0.10,
            oracle_mode="observe",
        ),
        Policy(
            "uncertainty_observe_0.25",
            "uncertainty",
            entropy_threshold=0.25,
            disagreement_threshold=0.25,
            oracle_mode="observe",
        ),
        Policy(
            "uncertainty_observe_0.40",
            "uncertainty",
            entropy_threshold=0.40,
            disagreement_threshold=0.40,
            oracle_mode="observe",
        ),
        Policy(
            "uncertainty_resync_0.25",
            "uncertainty",
            entropy_threshold=0.25,
            disagreement_threshold=0.25,
            oracle_mode="resync",
        ),
        Policy(
            "budget_observe_8",
            "budgeted",
            entropy_threshold=0.25,
            disagreement_threshold=0.25,
            oracle_budget=8,
            oracle_mode="observe",
        ),
        Policy(
            "budget_observe_16",
            "budgeted",
            entropy_threshold=0.25,
            disagreement_threshold=0.25,
            oracle_budget=16,
            oracle_mode="observe",
        ),
        Policy(
            "random_observe_8",
            "random",
            oracle_budget=8,
            random_probability=0.25,
            oracle_mode="observe",
            seed=123,
        ),
        Policy(
            "support_step",
            "uncertainty",
            entropy_threshold=2.0,
            disagreement_threshold=2.0,
            novelty_threshold=0.0,
            oracle_mode="step",
        ),
        Policy(
            "support_observe",
            "uncertainty",
            entropy_threshold=2.0,
            disagreement_threshold=2.0,
            novelty_threshold=0.0,
            oracle_mode="observe",
        ),
        Policy(
            "support_resync",
            "uncertainty",
            entropy_threshold=2.0,
            disagreement_threshold=2.0,
            novelty_threshold=0.0,
            oracle_mode="resync",
        ),
        Policy(
            "support_budget_observe_8",
            "budgeted",
            entropy_threshold=2.0,
            disagreement_threshold=2.0,
            novelty_threshold=0.0,
            oracle_budget=8,
            oracle_mode="observe",
        ),
    ]


def _decide(
    policy: Policy,
    step_index: int,
    oracle_cost_steps: int,
    estimated_cost: int,
    oracle_budget_cap: int | None,
    mean_entropy: float,
    disagreement_fraction: float,
    novelty_fraction: float,
    rng: np.random.Generator,
) -> bool:
    if policy.mode == "exact":
        return True
    if policy.mode == "surrogate":
        return False
    if policy.mode == "periodic":
        return (step_index + 1) % policy.period == 0
    if policy.mode == "random":
        if oracle_budget_cap is not None and oracle_cost_steps + estimated_cost > oracle_budget_cap:
            return False
        return bool(rng.random() < policy.random_probability)
    uncertain = (
        mean_entropy > policy.entropy_threshold
        or disagreement_fraction > policy.disagreement_threshold
        or novelty_fraction > policy.novelty_threshold
    )
    if policy.mode == "uncertainty":
        return uncertain
    if policy.mode == "budgeted":
        if oracle_budget_cap is not None and oracle_cost_steps + estimated_cost > oracle_budget_cap:
            return False
        return uncertain
    return False


def _estimated_cost(policy: Policy, step_index: int, trusted_time: int) -> int:
    if policy.mode == "exact":
        return 1
    if policy.oracle_mode == "resync":
        return max(1, step_index + 1 - trusted_time)
    if policy.oracle_mode == "observe":
        return policy.observe_cost
    return 1


def _budget_cap(policy: Policy, step_index: int, total_steps: int) -> int | None:
    if policy.oracle_budget is None:
        return None
    if not policy.budget_pacing:
        return policy.oracle_budget
    return max(0, int(policy.oracle_budget * (step_index + 1) / max(1, total_steps)))


def run_policy_eca(
    models: list[LocalMLP] | None,
    initial: np.ndarray,
    rule: int,
    steps: int,
    policy: Policy,
    boundary: str = "wrap",
    device=None,
    exact_trajectory: np.ndarray | None = None,
    support_monitor: SupportMonitor | None = None,
) -> HybridResult:
    """Run one ECA rollout under a scheduler policy.

    ``exact_trajectory`` is required for ``oracle_mode='observe'``.  It is the
    reference trajectory from the same initial state; using it models a sensor
    that can report the true current state at unit cost.
    """
    if not 0 <= int(rule) <= 255:
        raise ValueError("rule must be in [0, 255]")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    state = np.asarray(initial, dtype=np.uint8).copy()
    if state.ndim != 1:
        raise ValueError("run_policy_eca expects a single 1-D state")
    if policy.mode != "exact" and not models:
        raise ValueError("surrogate policies require at least one model")
    if policy.oracle_mode == "observe" and exact_trajectory is None:
        raise ValueError("observe mode requires exact_trajectory")

    device = device or (next(models[0].parameters()).device if models else get_device())
    rng = np.random.default_rng(policy.seed)
    frames = [state.copy()]
    decisions: list[dict[str, object]] = []
    entropy_values: list[float] = []
    disagreement_values: list[float] = []
    novelty_values: list[float] = []
    oracle_calls = 0
    oracle_cost_steps = 0
    surrogate_calls = 0
    trusted_state = state.copy()
    trusted_time = 0
    current_is_trusted = True
    n_cells = int(state.size)

    for t in range(steps):
        mean_entropy = 0.0
        disagreement_fraction = 0.0
        novelty_fraction = 0.0
        pred_next: np.ndarray | None = None
        if policy.mode not in ("exact",) and models:
            mean_probs, std_probs, entropy = ensemble_probs_1d(
                models, state, rule_bits=None, boundary=boundary, device=device
            )
            mean_entropy = float(np.mean(entropy))
            disagreement_fraction = float(np.mean(std_probs > 0.15))
            pred_next = (mean_probs > 0.5).astype(np.uint8).reshape(state.shape)
        if support_monitor is not None:
            novelty_fraction = support_monitor.novelty_fraction_1d(state)

        estimated = _estimated_cost(policy, t, trusted_time)
        budget_cap = _budget_cap(policy, t, steps)
        use_oracle = _decide(
            policy,
            t,
            oracle_cost_steps,
            estimated,
            budget_cap,
            mean_entropy,
            disagreement_fraction,
            novelty_fraction,
            rng,
        )

        if use_oracle:
            if policy.mode == "exact" or policy.oracle_mode == "step":
                next_state = eca_step(state, rule, boundary=boundary)
                cost = 1
                if current_is_trusted:
                    trusted_state = next_state.copy()
                    trusted_time = t + 1
            elif policy.oracle_mode == "resync":
                gap = t + 1 - trusted_time
                replay = trusted_state.copy()
                for _ in range(gap):
                    replay = eca_step(replay, rule, boundary=boundary)
                next_state = replay
                cost = gap
                trusted_state = replay.copy()
                trusted_time = t + 1
            elif policy.oracle_mode == "observe":
                next_state = np.asarray(exact_trajectory[t + 1], dtype=np.uint8).copy()
                cost = policy.observe_cost
                trusted_state = next_state.copy()
                trusted_time = t + 1
            else:
                raise RuntimeError("unreachable oracle mode")
            oracle_calls += 1
            oracle_cost_steps += cost
            current_is_trusted = True
        else:
            if pred_next is None:
                raise RuntimeError("surrogate policy produced no prediction")
            next_state = pred_next
            cost = 0
            surrogate_calls += 1
            current_is_trusted = False

        state = np.asarray(next_state, dtype=np.uint8)
        frames.append(state.copy())
        entropy_values.append(mean_entropy)
        disagreement_values.append(disagreement_fraction)
        novelty_values.append(novelty_fraction)
        decisions.append(
            {
                "step": t + 1,
                "policy": policy.name,
                "used_oracle": bool(use_oracle),
                "oracle_mode": policy.oracle_mode,
                "oracle_cost_steps": int(cost),
                "mean_entropy": mean_entropy,
                "disagreement_fraction": disagreement_fraction,
                "novelty_fraction": novelty_fraction,
                "trusted": bool(current_is_trusted),
            }
        )

    return HybridResult(
        states=np.stack(frames, axis=0),
        decisions=decisions,
        oracle_calls=oracle_calls,
        oracle_cost_steps=oracle_cost_steps,
        surrogate_calls=surrogate_calls,
        oracle_cell_updates=oracle_cost_steps * n_cells,
        n_cells=n_cells,
        uncertainty_curve=np.asarray(entropy_values, dtype=np.float32),
        disagreement_curve=np.asarray(disagreement_values, dtype=np.float32),
        novelty_curve=np.asarray(novelty_values, dtype=np.float32),
    )


def run_policy_life(
    models: list[LocalMLP] | None,
    initial: np.ndarray,
    rule: LifeRule | str,
    steps: int,
    policy: Policy,
    boundary: str = "wrap",
    device=None,
    exact_trajectory: np.ndarray | None = None,
    support_monitor: SupportMonitor | None = None,
) -> HybridResult:
    """Run one Life-like rollout under a scheduler policy."""
    if isinstance(rule, str):
        rule = LifeRule.from_notation(rule)
    if steps < 0:
        raise ValueError("steps must be >= 0")
    state = np.asarray(initial, dtype=np.uint8).copy()
    if state.ndim != 2:
        raise ValueError("run_policy_life expects a single 2-D state")
    if policy.mode != "exact" and not models:
        raise ValueError("surrogate policies require at least one model")
    if policy.oracle_mode == "observe" and exact_trajectory is None:
        raise ValueError("observe mode requires exact_trajectory")

    device = device or (next(models[0].parameters()).device if models else get_device())
    rng = np.random.default_rng(policy.seed)
    frames = [state.copy()]
    decisions: list[dict[str, object]] = []
    entropy_values: list[float] = []
    disagreement_values: list[float] = []
    novelty_values: list[float] = []
    oracle_calls = 0
    oracle_cost_steps = 0
    surrogate_calls = 0
    trusted_state = state.copy()
    trusted_time = 0
    current_is_trusted = True
    n_cells = int(state.size)

    for t in range(steps):
        mean_entropy = 0.0
        disagreement_fraction = 0.0
        novelty_fraction = 0.0
        pred_next: np.ndarray | None = None
        if policy.mode not in ("exact",) and models:
            mean_probs, std_probs, entropy = ensemble_probs_2d(
                models, state, rule_bits=None, boundary=boundary, device=device
            )
            mean_entropy = float(np.mean(entropy))
            disagreement_fraction = float(np.mean(std_probs > 0.15))
            pred_next = (mean_probs > 0.5).astype(np.uint8).reshape(state.shape)
        if support_monitor is not None:
            novelty_fraction = support_monitor.novelty_fraction_2d(state)

        estimated = _estimated_cost(policy, t, trusted_time)
        budget_cap = _budget_cap(policy, t, steps)
        use_oracle = _decide(
            policy,
            t,
            oracle_cost_steps,
            estimated,
            budget_cap,
            mean_entropy,
            disagreement_fraction,
            novelty_fraction,
            rng,
        )

        if use_oracle:
            if policy.mode == "exact" or policy.oracle_mode == "step":
                next_state = life_step(state, rule, boundary=boundary)
                cost = 1
                if current_is_trusted:
                    trusted_state = next_state.copy()
                    trusted_time = t + 1
            elif policy.oracle_mode == "resync":
                gap = t + 1 - trusted_time
                replay = trusted_state.copy()
                for _ in range(gap):
                    replay = life_step(replay, rule, boundary=boundary)
                next_state = replay
                cost = gap
                trusted_state = replay.copy()
                trusted_time = t + 1
            elif policy.oracle_mode == "observe":
                next_state = np.asarray(exact_trajectory[t + 1], dtype=np.uint8).copy()
                cost = policy.observe_cost
                trusted_state = next_state.copy()
                trusted_time = t + 1
            else:
                raise RuntimeError("unreachable oracle mode")
            oracle_calls += 1
            oracle_cost_steps += cost
            current_is_trusted = True
        else:
            if pred_next is None:
                raise RuntimeError("surrogate policy produced no prediction")
            next_state = pred_next
            cost = 0
            surrogate_calls += 1
            current_is_trusted = False

        state = np.asarray(next_state, dtype=np.uint8)
        frames.append(state.copy())
        entropy_values.append(mean_entropy)
        disagreement_values.append(disagreement_fraction)
        novelty_values.append(novelty_fraction)
        decisions.append(
            {
                "step": t + 1,
                "policy": policy.name,
                "used_oracle": bool(use_oracle),
                "oracle_mode": policy.oracle_mode,
                "oracle_cost_steps": int(cost),
                "mean_entropy": mean_entropy,
                "disagreement_fraction": disagreement_fraction,
                "novelty_fraction": novelty_fraction,
                "trusted": bool(current_is_trusted),
            }
        )

    return HybridResult(
        states=np.stack(frames, axis=0),
        decisions=decisions,
        oracle_calls=oracle_calls,
        oracle_cost_steps=oracle_cost_steps,
        surrogate_calls=surrogate_calls,
        oracle_cell_updates=oracle_cost_steps * n_cells,
        n_cells=n_cells,
        uncertainty_curve=np.asarray(entropy_values, dtype=np.float32),
        disagreement_curve=np.asarray(disagreement_values, dtype=np.float32),
        novelty_curve=np.asarray(novelty_values, dtype=np.float32),
    )


def evaluate_policy_result(
    result: HybridResult,
    exact_trajectory: np.ndarray,
    thresholds: tuple[float, ...] = (0.01, 0.05, 0.1),
) -> dict[str, object]:
    """Combine trajectory error metrics with oracle cost for one rollout."""
    metrics = trajectory_metrics(result.states, exact_trajectory, thresholds=thresholds)
    total_cell_steps = max(1, (len(exact_trajectory) - 1) * result.n_cells)
    metrics.update(
        {
            "policy": result.policy_name,
            "oracle_calls": int(result.oracle_calls),
            "oracle_cost_steps": int(result.oracle_cost_steps),
            "surrogate_calls": int(result.surrogate_calls),
            "oracle_cell_updates": int(result.oracle_cell_updates),
            "cost_fraction": float(result.oracle_cell_updates / total_cell_steps),
            "uncertainty_mean": float(np.mean(result.uncertainty_curve))
            if result.uncertainty_curve.size
            else 0.0,
            "disagreement_mean": float(np.mean(result.disagreement_curve))
            if result.disagreement_curve.size
            else 0.0,
            "novelty_mean": float(np.mean(result.novelty_curve))
            if result.novelty_curve.size
            else 0.0,
        }
    )
    return metrics


__all__ = [
    "HybridResult",
    "Policy",
    "evaluate_policy_result",
    "make_policies",
    "run_policy_eca",
    "run_policy_life",
]
