"""Cross-rule generalization experiment.

Question: if one model sees many ECA rules, can it predict a rule it has never
seen?  We compare a generic rule-conditioned MLP against a bilinear
rule-factorized model whose inductive bias matches the structure of an ECA rule
table.  Equivalence classes are split as wholes, so mirror/complement variants
do not leak between train and test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..ca.elementary import orbit_split, random_states, rollout, rule_bits, wolfram_class
from ..ca.metrics import trajectory_metrics
from ..models.local import (
    eca_transition_data,
    predict_accuracy,
    rollout_surrogate_1d,
    train_factorized_eca,
    train_local_surrogate,
)
from ..report import dataframe_table, figure_block, metric_card, page
from ..utils import ensure_dir, get_device, save_json, set_seed


@dataclass
class CrossRuleConfig:
    width: int = 64
    train_ics: int = 8
    train_steps: int = 8
    test_ics: int = 6
    test_steps: int = 10
    horizon: int = 48
    test_fraction: float = 0.5
    epochs: int = 60
    hidden: int = 96
    batch_size: int = 8192
    lr: float = 5e-3
    seed: int = 0
    per_rule_baseline_rules: int = 10
    device: str | None = None
    output_dir: str = "outputs/cross_rule"


def _assemble(rules: list[int], n_ics: int, width: int, steps: int, seed: int):
    xs, rs, ys = [], [], []
    for i, rule in enumerate(rules):
        X, y = eca_transition_data(
            rule, n_ics=n_ics, width=width, steps=steps, seed=seed + i * 131, include_rule=False
        )
        rb = np.repeat(rule_bits(rule)[None, :], len(X), axis=0)
        xs.append(X)
        rs.append(rb)
        ys.append(y)
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(rs, axis=0),
        np.concatenate(ys, axis=0),
    )


def _rollout_metrics(model, rule: int, config: CrossRuleConfig, seed: int, device):
    rng = np.random.default_rng(seed)
    initial = random_states(config.test_ics, config.width, density=0.5, rng=rng)
    exact = rollout(initial, rule, config.horizon, keep_initial=True)
    conditioned = getattr(model, "factorized", False) or getattr(model, "in_dim", 0) > 3
    predicted = rollout_surrogate_1d(
        model,
        initial,
        config.horizon,
        rule_bits=rule_bits(rule) if conditioned else None,
        device=device,
    ).states
    return trajectory_metrics(predicted, exact, thresholds=(0.01, 0.05, 0.1))


def run_cross_rule(config: CrossRuleConfig | None = None) -> dict[str, object]:
    config = config or CrossRuleConfig()
    set_seed(config.seed)
    output_dir = ensure_dir(config.output_dir)
    device = torch.device(config.device) if config.device else get_device()
    train_rules, test_rules = orbit_split(config.test_fraction, config.seed)

    X_train, R_train, y_train = _assemble(
        train_rules, config.train_ics, config.width, config.train_steps, config.seed
    )
    X_test, R_test, y_test = _assemble(
        test_rules, config.test_ics, config.width, config.test_steps, config.seed + 50_000
    )

    generic, generic_hist = train_local_surrogate(
        np.concatenate([X_train, R_train], axis=1),
        y_train,
        hidden=config.hidden,
        depth=2,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        seed=config.seed,
        device=device,
    )
    generic_acc = predict_accuracy(
        generic, np.concatenate([X_test, R_test], axis=1), y_test, device=device
    )

    factorized, factor_hist = train_factorized_eca(
        X_train,
        R_train,
        y_train,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=5e-2,
        seed=config.seed,
        device=device,
    )
    factor_acc = predict_accuracy(factorized, X_test, y_test, rule_bits=R_test, device=device)

    rows: list[dict[str, object]] = []
    for rule in test_rules:
        generic_metrics = _rollout_metrics(generic, rule, config, config.seed + 10_000 + rule, device)
        factor_metrics = _rollout_metrics(factorized, rule, config, config.seed + 20_000 + rule, device)
        rows.append(
            {
                "rule": rule,
                "wolfram_class": wolfram_class(rule),
                "generic_one_step": float("nan"),
                "generic_horizon_1pct": generic_metrics["horizon_0p01"],
                "generic_horizon_5pct": generic_metrics["horizon_0p05"],
                "generic_final_error": generic_metrics["final_error"],
                "generic_density_mae": generic_metrics["density_mae"],
                "factorized_one_step": float("nan"),
                "factorized_horizon_1pct": factor_metrics["horizon_0p01"],
                "factorized_horizon_5pct": factor_metrics["horizon_0p05"],
                "factorized_final_error": factor_metrics["final_error"],
                "factorized_density_mae": factor_metrics["density_mae"],
            }
        )

    per_rule_rows: list[dict[str, object]] = []
    baseline_rules = test_rules[: config.per_rule_baseline_rules]
    for rule in baseline_rules:
        Xr, yr = eca_transition_data(
            rule,
            n_ics=max(12, config.train_ics),
            width=config.width,
            steps=max(10, config.train_steps),
            seed=config.seed + rule,
        )
        Xr_test, yr_test = eca_transition_data(
            rule,
            n_ics=max(4, config.test_ics // 2),
            width=config.width,
            steps=config.test_steps,
            seed=config.seed + 30_000 + rule,
        )
        model, _ = train_local_surrogate(
            Xr,
            yr,
            hidden=config.hidden,
            epochs=config.epochs,
            batch_size=config.batch_size,
            lr=config.lr,
            seed=config.seed + rule,
            device=device,
        )
        acc = predict_accuracy(model, Xr_test, yr_test, device=device)
        metrics = _rollout_metrics(model, rule, config, config.seed + 40_000 + rule, device)
        per_rule_rows.append(
            {
                "rule": rule,
                "per_rule_one_step": acc,
                "per_rule_horizon_1pct": metrics["horizon_0p01"],
                "per_rule_horizon_5pct": metrics["horizon_0p05"],
                "per_rule_final_error": metrics["final_error"],
            }
        )

    frame = pd.DataFrame(rows)
    baseline = pd.DataFrame(per_rule_rows)
    if not baseline.empty:
        frame = frame.merge(baseline, on="rule", how="left")
    frame.to_csv(output_dir / "cross_rule.csv", index=False)

    summary = {
        "n_train_rules": len(train_rules),
        "n_test_rules": len(test_rules),
        "generic_one_step_accuracy": float(generic_acc),
        "factorized_one_step_accuracy": float(factor_acc),
        "generic_mean_horizon_1pct": float(frame["generic_horizon_1pct"].mean()),
        "factorized_mean_horizon_1pct": float(frame["factorized_horizon_1pct"].mean()),
        "generic_mean_horizon_5pct": float(frame["generic_horizon_5pct"].mean()),
        "factorized_mean_horizon_5pct": float(frame["factorized_horizon_5pct"].mean()),
        "generic_final_error": float(frame["generic_final_error"].mean()),
        "factorized_final_error": float(frame["factorized_final_error"].mean()),
        "per_rule_mean_horizon_1pct": float(frame["per_rule_horizon_1pct"].mean())
        if "per_rule_horizon_1pct" in frame
        else None,
    }
    payload = {
        "config": asdict(config),
        "summary": summary,
        "history": {
            "generic_loss": generic_hist["loss"],
            "generic_accuracy": generic_hist["accuracy"],
            "factorized_loss": factor_hist["loss"],
            "factorized_accuracy": factor_hist["accuracy"],
            "generic_seconds": generic_hist["seconds"],
            "factorized_seconds": factor_hist["seconds"],
        },
        "rules": rows,
        "per_rule_baseline": per_rule_rows,
    }
    save_json(output_dir / "cross_rule.json", payload)
    _plot(frame, output_dir)
    report_path = _report(output_dir, summary, frame, config)
    payload["report"] = report_path
    return payload


def _plot(frame: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    metrics = [
        ("generic_horizon_1pct", "generic MLP", "#dc2626"),
        ("factorized_horizon_1pct", "rule-factorized", "#2563eb"),
    ]
    for column, label, color in metrics:
        axes[0].hist(frame[column], bins=20, alpha=0.55, label=label, color=color)
    axes[0].set_title("Held-out-rule horizon (1% error)")
    axes[0].set_xlabel("steps")
    axes[0].set_ylabel("rules")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].scatter(
        frame["generic_horizon_1pct"], frame["factorized_horizon_1pct"], alpha=0.7, s=28
    )
    limit = max(
        1, int(max(frame["generic_horizon_1pct"].max(), frame["factorized_horizon_1pct"].max()))
    )
    axes[1].plot([0, limit], [0, limit], color="#9ca3af", linestyle="--", linewidth=1)
    axes[1].set_xlabel("generic MLP horizon")
    axes[1].set_ylabel("rule-factorized horizon")
    axes[1].set_title("Per-rule comparison")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "cross_rule.png", dpi=170)
    plt.close(fig)


def _report(output_dir: Path, summary: dict, frame: pd.DataFrame, config: CrossRuleConfig) -> str:
    cards = "".join(
        [
            metric_card(f"{summary['n_train_rules']}", "training rules"),
            metric_card(f"{summary['n_test_rules']}", "held-out rules"),
            metric_card(f"{summary['generic_one_step_accuracy']:.3f}", "generic 1-step accuracy"),
            metric_card(f"{summary['factorized_one_step_accuracy']:.3f}", "factorized 1-step accuracy"),
            metric_card(f"{summary['generic_mean_horizon_1pct']:.1f}", "generic horizon @1%"),
            metric_card(f"{summary['factorized_mean_horizon_1pct']:.1f}", "factorized horizon @1%"),
        ]
    )
    columns = [
        "rule",
        "wolfram_class",
        "generic_horizon_1pct",
        "generic_horizon_5pct",
        "generic_final_error",
        "factorized_horizon_1pct",
        "factorized_horizon_5pct",
        "factorized_final_error",
        "per_rule_horizon_1pct",
    ]
    body = f"""
<div class="grid">{cards}</div>
<div class="note">
<strong>Question.</strong> Can a single model condition on a rule description and predict a
rule it has never seen? Equivalence classes are split as wholes, so mirror and
complement variants cannot leak across the train/test boundary.
</div>
<h2>Figures</h2>
{figure_block("Cross-rule generalization", output_dir / "cross_rule.png")}
<h2>Per-rule results</h2>
{dataframe_table(frame, columns=columns, max_rows=60)}
<h2>Interpretation</h2>
<div class="card">
<p>The generic MLP has to learn a lookup-like Boolean function from rule bits to
neighbourhood outputs. The factorized model instead represents the rule as a bilinear
interaction between rule bits and a one-hot neighbourhood. That is the exact algebraic
form of an ECA rule table, so it has a much better chance of transferring compositionally.</p>
<p>A positive result for the factorized model is a statement about this finite rule family,
not a universal claim that structure always generalizes. A negative result for the generic
model is equally informative: it shows that simply exposing a rule description is not enough.</p>
</div>
<h2>Limitations</h2>
<div class="warn">
<ul>
<li>Only 256 rules and one neighbourhood radius; do not over-generalize.</li>
<li>Held-out rules can be compositionally close to training rules; equivalence-class
splitting removes only the most obvious leakage.</li>
<li>Per-rule baselines are run on a subset of held-out rules.</li>
<li>Exact ECA updates are cheap; this experiment is about learnability, not speed.</li>
</ul>
</div>
<p class="small">Artifacts: <a href="cross_rule.csv">cross_rule.csv</a> · <a href="cross_rule.json">cross_rule.json</a></p>
"""
    html = page(
        "Cross-Rule Generalization",
        "One model, many local laws: can rule-conditioned surrogates transfer?",
        body,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


__all__ = ["CrossRuleConfig", "run_cross_rule"]
