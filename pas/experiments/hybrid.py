"""Adaptive-fidelity experiment: exact vs surrogate vs scheduled hybrids.

The experiment trains an ensemble of local surrogates for each selected rule,
then runs every scheduler policy on the same unseen initial conditions.  It
reports the cost-accuracy frontier and makes the distinction between cheap
oracle steps, drift-repairing resynchronisation, and unit-cost observation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ..ca.elementary import random_states, rollout, wolfram_class
from ..hybrid.novelty import SupportMonitor
from ..hybrid.scheduler import (
    evaluate_policy_result,
    make_policies,
    run_policy_eca,
)
from ..models.ensemble import train_ensemble_eca
from ..models.local import eca_transition_data
from ..report import dataframe_table, figure_block, metric_card, page
from ..utils import ensure_dir, get_device, save_json, set_seed


@dataclass
class HybridConfig:
    rules: Sequence[int] = (30, 45, 90, 110, 150, 184)
    width: int = 96
    steps: int = 64
    n_test_ics: int = 4
    ensemble_size: int = 3
    n_train_ics: int = 24
    train_steps: int = 20
    epochs: int = 120
    hidden: int = 64
    depth: int = 2
    holdout_patterns: tuple[int, ...] = (0, 1, 6, 7)
    seed: int = 0
    device: str | None = None
    output_dir: str = "outputs/hybrid"


def _aggregate(rows: list[dict], group: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    numeric = [
        c
        for c in frame.columns
        if c
        not in {
            group,
            "rule",
            "policy",
            "ic",
            "error_curve",
            "density_error_curve",
            "density_pred",
            "density_exact",
            "density_error_curve",
            "entropy_error_curve",
        }
        and pd.api.types.is_numeric_dtype(frame[c])
    ]
    return frame.groupby(group)[numeric].mean(numeric_only=True).reset_index()


def run_hybrid_experiment(config: HybridConfig | None = None) -> dict[str, object]:
    config = config or HybridConfig()
    set_seed(config.seed)
    output_dir = ensure_dir(config.output_dir)
    device = torch.device(config.device) if config.device else get_device()
    policies = make_policies()
    rows: list[dict] = []
    rule_summaries: list[dict[str, object]] = []
    curves: dict[str, dict[str, list[float]]] = {}

    for rule in tqdm(config.rules, desc="hybrid rules", unit="rule"):
        models, ensemble_meta = train_ensemble_eca(
            rule,
            n_models=config.ensemble_size,
            n_train_ics=config.n_train_ics,
            width=config.width,
            train_steps=config.train_steps,
            hidden=config.hidden,
            depth=config.depth,
            epochs=config.epochs,
            seed=config.seed + rule,
            device=device,
            holdout_patterns=set(config.holdout_patterns),
        )
        X_train, _ = eca_transition_data(
            rule,
            n_ics=config.n_train_ics,
            width=config.width,
            steps=config.train_steps,
            seed=config.seed + rule,
            holdout_patterns=set(config.holdout_patterns),
        )
        support = SupportMonitor.from_eca_data(X_train)
        rng = np.random.default_rng(config.seed + rule * 997)
        initial_states = random_states(config.n_test_ics, config.width, density=0.5, rng=rng)

        rule_summaries.append(
            {
                "rule": rule,
                "wolfram_class": wolfram_class(rule),
                "ensemble_train_accuracy": float(
                    np.mean([m["train_accuracy"] for m in ensemble_meta])
                ),
                "ensemble_train_seconds": float(
                    np.sum([m["train_seconds"] for m in ensemble_meta])
                ),
            }
        )

        for ic_index, initial in enumerate(initial_states):
            exact = rollout(initial, rule, config.steps, keep_initial=True)
            for policy in policies:
                result = run_policy_eca(
                    None if policy.mode == "exact" else models,
                    initial,
                    rule,
                    config.steps,
                    policy,
                    exact_trajectory=exact,
                    support_monitor=support,
                    device=device,
                )
                metrics = evaluate_policy_result(result, exact)
                row = {
                    "rule": int(rule),
                    "wolfram_class": wolfram_class(rule),
                    "ic": int(ic_index),
                    **metrics,
                }
                rows.append(row)
                key = f"rule_{rule}"
                curves.setdefault(key, {})[policy.name] = list(metrics["error_curve"])

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "rollouts.csv", index=False)
    by_policy = _aggregate(rows, "policy").sort_values("mean_error")
    by_rule = _aggregate(rows, "rule").sort_values("rule")
    by_policy.to_csv(output_dir / "policy_summary.csv", index=False)
    by_rule.to_csv(output_dir / "rule_summary.csv", index=False)
    summary = {
        "config": asdict(config),
        "policies": by_policy.to_dict(orient="records"),
        "rules": by_rule.to_dict(orient="records"),
        "rule_training": rule_summaries,
    }
    save_json(output_dir / "hybrid.json", summary)
    _plot_pareto(by_policy, output_dir)
    _plot_policy_by_class(frame, output_dir)
    _plot_example_curves(curves, output_dir, rules=list(config.rules)[:3])
    report = _report(output_dir, config, by_policy, by_rule, rule_summaries)
    summary["report"] = report
    return summary


def _plot_pareto(by_policy: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    colors = {
        "exact": "#111827",
        "surrogate": "#dc2626",
    }
    for _, row in by_policy.iterrows():
        name = str(row["policy"])
        color = colors.get(name)
        if color is None:
            if "support" in name:
                color = "#16a34a"
            elif "observe" in name:
                color = "#2563eb"
            elif "resync" in name:
                color = "#7c3aed"
            elif "step" in name:
                color = "#d97706"
            else:
                color = "#6b7280"
        ax.scatter(
            row["cost_fraction"],
            row["mean_error"],
            s=70,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax.annotate(
            name,
            (row["cost_fraction"], row["mean_error"]),
            fontsize=7.2,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("fraction of exact cell-steps used")
    ax.set_ylabel("mean microscopic error")
    ax.set_title("Cost-accuracy frontier: paying for exactness")
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, max(0.6, float(by_policy["mean_error"].max()) + 0.05))
    fig.tight_layout()
    fig.savefig(output_dir / "cost_accuracy.png", dpi=170)
    plt.close(fig)


def _plot_policy_by_class(frame: pd.DataFrame, output_dir: Path) -> None:
    selected = [
        "surrogate",
        "periodic_step_4",
        "periodic_observe_4",
        "support_budget_observe_8",
        "uncertainty_observe_0.25",
        "support_resync",
        "exact",
    ]
    sub = frame[frame["policy"].isin(selected)]
    if sub.empty:
        return
    pivot = sub.groupby(["wolfram_class", "policy"])["mean_error"].mean().unstack()
    pivot = pivot.reindex(columns=[p for p in selected if p in pivot.columns])
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    pivot.plot(kind="bar", ax=ax, width=0.82)
    ax.set_ylabel("mean microscopic error")
    ax.set_title("Policies by Wolfram class")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "policy_by_class.png", dpi=170)
    plt.close(fig)


def _plot_example_curves(
    curves: dict[str, dict[str, list[float]]], output_dir: Path, rules: Sequence[int]
) -> None:
    selected = ["surrogate", "periodic_step_4", "periodic_observe_4", "support_budget_observe_8", "exact"]
    n = len(rules)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 3.8), squeeze=False)
    for ax, rule in zip(axes[0], rules):
        data = curves.get(f"rule_{rule}", {})
        for policy in selected:
            if policy not in data:
                continue
            ax.plot(data[policy], label=policy)
        ax.set_title(f"rule {rule}")
        ax.set_xlabel("step")
        ax.set_ylabel("fraction wrong")
        ax.grid(alpha=0.25)
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "example_error_curves.png", dpi=170)
    plt.close(fig)


def _report(
    output_dir: Path,
    config: HybridConfig,
    by_policy: pd.DataFrame,
    by_rule: pd.DataFrame,
    rule_summaries: list[dict],
) -> str:
    exact_row = by_policy[by_policy["policy"] == "exact"]
    surrogate_row = by_policy[by_policy["policy"] == "surrogate"]
    cheap = by_policy[by_policy["cost_fraction"] <= 0.25]
    best = (cheap if not cheap.empty else by_policy).sort_values("mean_error").iloc[0]
    cards = "".join(
        [
            metric_card(f"{best['policy']}", "best under 25% cost"),
            metric_card(f"{best['mean_error']:.3f}", "its mean error"),
            metric_card(f"{best['cost_fraction']:.2f}", "its exact-cost fraction"),
            metric_card(f"{surrogate_row['mean_error'].iloc[0]:.3f}", "open-loop surrogate error")
            if not surrogate_row.empty
            else metric_card("n/a", "open-loop surrogate error"),
            metric_card(f"{exact_row['mean_error'].iloc[0]:.3f}", "exact baseline error")
            if not exact_row.empty
            else metric_card("n/a", "exact baseline error"),
        ]
    )
    columns = [
        "policy",
        "mean_error",
        "final_error",
        "density_mae",
        "horizon_0p05",
        "cost_fraction",
        "oracle_calls",
        "oracle_cost_steps",
        "novelty_mean",
    ]
    body = f"""
<div class="grid">{cards}</div>
<div class="note">
<strong>The central distinction.</strong> A cheap <code>step</code> oracle applies one exact
update to the <em>current</em> state. If the surrogate has already drifted, this does not
recover the true trajectory. <code>resync</code> re-runs the exact simulator from the last
known-true state and pays for the skipped interval. <code>observe</code> obtains the true
state at unit cost, which is the regime where adaptive observation scheduling can win.
</div>
<h2>Cost-accuracy frontier</h2>
{figure_block("Exact cost versus mean error", output_dir / "cost_accuracy.png")}
<h2>Policy totals</h2>
{dataframe_table(by_policy, columns=columns, max_rows=40)}
<h2>Policy by class</h2>
{figure_block("Policies by Wolfram class", output_dir / "policy_by_class.png")}
<h2>Example error curves</h2>
{figure_block("Error accumulation", output_dir / "example_error_curves.png")}
<h2>Ensemble training</h2>
{dataframe_table(pd.DataFrame(rule_summaries), max_rows=30)}
<h2>Interpretation</h2>
<div class="card">
<p>The open-loop surrogate is cheap but its error saturates near the difference between
two independent states once the microscopic trajectory is lost. Cheap exact steps do not
repair that drift. Periodic observation does repair it, and support-aware or budget-paced
observation reallocates a small number of observations to the states where they matter
most.</p>
<p>Do not read this as a speedup demonstration for ECA. On a 96-cell elementary automaton
the exact step is already tiny. The result is about the <em>logic</em> of adaptive fidelity:
what an oracle call buys, and when it must be a full resynchronisation rather than a single
local update.</p>
</div>
<h2>Limitations</h2>
<div class="warn">
<ul>
<li>Unit-cost observation is a model of a sensor-rich real system, not of re-running a
closed simulator.</li>
<li>Ensemble disagreement often underestimates error when all members share the same
training blind spot; that is why the support monitor is included.</li>
<li>The held-out local patterns deliberately create distribution shift.</li>
<li>Cost is measured in exact cell-steps, not wall-clock. Exact ECA is very fast.</li>
<li>Policy performance depends on the rule, horizon, and observation model.</li>
</ul>
</div>
<p class="small">Artifacts: <a href="rollouts.csv">rollouts.csv</a> ·
<a href="policy_summary.csv">policy_summary.csv</a> ·
<a href="rule_summary.csv">rule_summary.csv</a> ·
<a href="hybrid.json">hybrid.json</a></p>
"""
    html = page(
        "Adaptive Fidelity: When to Call the Oracle",
        "Exact steps, drift-repairing resynchronisation, and unit-cost observation are different things.",
        body,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


__all__ = ["HybridConfig", "run_hybrid_experiment"]
