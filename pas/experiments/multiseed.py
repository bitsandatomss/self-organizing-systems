"""Aggregate atlas and hybrid runs across seeds.

The single-seed reports answer "what happened in this run?"  This module answers
"which conclusions survive a change of seed?" by treating the seed as the unit
of replication: metrics are averaged within a rule and seed, then summarized
across seeds.  It can aggregate existing run directories or launch missing ones.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..report import dataframe_table, figure_block, metric_card, page
from ..utils import ensure_dir, save_json


@dataclass
class MultiSeedAtlasConfig:
    seeds: Sequence[int] = (0, 1, 2)
    source_root: str = "outputs/full_atlas"
    output_dir: str = "outputs/multiseed_atlas"
    run_missing: bool = False
    device: str | None = None
    width: int = 96
    train_ics: int = 16
    test_ics: int = 8
    train_steps: int = 12
    horizon: int = 64
    epochs: int = 120


@dataclass
class MultiSeedHybridConfig:
    seeds: Sequence[int] = (0, 1, 2)
    source_root: str = "outputs/full_hybrid"
    output_dir: str = "outputs/multiseed_hybrid"
    run_missing: bool = False
    device: str | None = None


ATLAS_METRICS = [
    "one_step_accuracy",
    "train_accuracy",
    "mean_error",
    "final_error",
    "horizon_0p01",
    "horizon_0p05",
    "horizon_0p1",
    "density_mae",
    "density_final_error",
    "entropy_mae",
    "damage_slope",
    "compressibility",
    "entropy_mean",
    "periodic_fraction",
    "pattern_coverage",
]

HYBRID_METRICS = [
    "mean_error",
    "final_error",
    "max_error",
    "density_mae",
    "density_final_error",
    "entropy_mae",
    "horizon_0p05",
    "cost_fraction",
    "oracle_calls",
    "oracle_cost_steps",
    "uncertainty_mean",
    "disagreement_mean",
    "novelty_mean",
]


def _seed_dir(root: str | Path, seed: int) -> Path:
    return Path(root) / f"seed_{seed}"


def _ensure_atlas_seed(config: MultiSeedAtlasConfig, seed: int) -> Path:
    seed_dir = _seed_dir(config.source_root, seed)
    if (seed_dir / "atlas.csv").exists() or not config.run_missing:
        return seed_dir
    from ..atlas.build import AtlasConfig, build_eca_atlas

    build_eca_atlas(
        AtlasConfig(
            seed=seed,
            width=config.width,
            train_ics=config.train_ics,
            test_ics=config.test_ics,
            train_steps=config.train_steps,
            horizon=config.horizon,
            epochs=config.epochs,
            save_models=False,
            device=config.device,
            output_dir=str(seed_dir),
        )
    )
    return seed_dir


def _ensure_hybrid_seed(config: MultiSeedHybridConfig, seed: int) -> Path:
    seed_dir = _seed_dir(config.source_root, seed)
    if (seed_dir / "policy_summary.csv").exists() or not config.run_missing:
        return seed_dir
    from .hybrid import HybridConfig, run_hybrid_experiment

    run_hybrid_experiment(
        HybridConfig(
            seed=seed,
            device=config.device,
            output_dir=str(seed_dir),
        )
    )
    return seed_dir


def _aggregate(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    present = [m for m in metrics if m in frame.columns]
    grouped = frame.groupby(keys)
    out = grouped.size().reset_index(name="n_seeds")
    for metric in present:
        stats = grouped[metric].agg(["mean", "std"]).reset_index()
        stats = stats.rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std"})
        out = out.merge(stats, on=keys, how="left")
    return out


def run_multiseed_atlas(config: MultiSeedAtlasConfig | None = None) -> dict[str, object]:
    config = config or MultiSeedAtlasConfig()
    output_dir = ensure_dir(config.output_dir)
    frames = []
    for seed in config.seeds:
        seed_dir = _ensure_atlas_seed(config, int(seed))
        path = seed_dir / "atlas.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run with --run-missing or build that seed first"
            )
        part = pd.read_csv(path)
        part["seed"] = int(seed)
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(output_dir / "atlas_all_seeds.csv", index=False)

    by_rule = _aggregate(frame, ["rule", "wolfram_class"], ATLAS_METRICS)
    by_rule.to_csv(output_dir / "atlas_by_rule.csv", index=False)

    per_seed_class = (
        frame.groupby(["seed", "wolfram_class"])[[m for m in ATLAS_METRICS if m in frame]]
        .mean()
        .reset_index()
    )
    class_summary = _aggregate(per_seed_class, ["wolfram_class"], ATLAS_METRICS)
    class_summary.to_csv(output_dir / "atlas_class_summary.csv", index=False)

    pivot = frame.pivot_table(
        index="rule", columns="seed", values="horizon_0p01", aggfunc="mean"
    )
    corr = pivot.corr(method="spearman")
    corr.to_csv(output_dir / "seed_correlation.csv")
    seeds = list(pivot.columns)
    seed_corr = (
        float(corr.loc[seeds[0], seeds[1]])
        if len(seeds) >= 2 and pd.notna(corr.loc[seeds[0], seeds[1]])
        else float("nan")
    )

    stable = by_rule.sort_values(
        ["horizon_0p01_mean", "horizon_0p01_std"], ascending=[False, True]
    )
    volatile = by_rule.sort_values("horizon_0p01_std", ascending=False)
    stable.head(20).to_csv(output_dir / "stable_rules.csv", index=False)
    volatile.head(20).to_csv(output_dir / "volatile_rules.csv", index=False)

    summary = {
        "config": asdict(config),
        "n_rules": int(frame["rule"].nunique()),
        "n_seeds": int(frame["seed"].nunique()),
        "seed_correlation": seed_corr,
        "class_summary": class_summary.to_dict(orient="records"),
        "mean_horizon_1pct": float(by_rule["horizon_0p01_mean"].mean()),
        "mean_horizon_5pct": float(by_rule["horizon_0p05_mean"].mean()),
        "mean_one_step_accuracy": float(by_rule["one_step_accuracy_mean"].mean()),
        "top_stable_rules": stable.head(20).to_dict(orient="records"),
        "top_volatile_rules": volatile.head(20).to_dict(orient="records"),
    }
    save_json(output_dir / "multiseed_atlas.json", summary)
    _plot_atlas(by_rule, class_summary, corr, output_dir)
    report = _atlas_report(output_dir, summary, by_rule, class_summary, corr)
    summary["report"] = report
    return summary


def run_multiseed_hybrid(config: MultiSeedHybridConfig | None = None) -> dict[str, object]:
    config = config or MultiSeedHybridConfig()
    output_dir = ensure_dir(config.output_dir)
    frames = []
    for seed in config.seeds:
        seed_dir = _ensure_hybrid_seed(config, int(seed))
        path = seed_dir / "policy_summary.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run with --run-missing or build that seed first"
            )
        part = pd.read_csv(path)
        part["seed"] = int(seed)
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(output_dir / "hybrid_all_seeds.csv", index=False)

    by_policy = _aggregate(frame, ["policy"], HYBRID_METRICS)
    by_policy.to_csv(output_dir / "hybrid_by_policy.csv", index=False)

    summary = {
        "config": asdict(config),
        "n_seeds": int(frame["seed"].nunique()),
        "n_policies": int(frame["policy"].nunique()),
        "policies": by_policy.to_dict(orient="records"),
    }
    save_json(output_dir / "multiseed_hybrid.json", summary)
    _plot_hybrid(by_policy, output_dir)
    report = _hybrid_report(output_dir, summary, by_policy)
    summary["report"] = report
    return summary


def _plot_atlas(
    by_rule: pd.DataFrame, class_summary: pd.DataFrame, corr: pd.DataFrame, output_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ordered = class_summary.set_index("wolfram_class").reindex(["I", "II", "III", "IV"])
    axes[0].bar(
        ordered.index,
        ordered["horizon_0p01_mean"],
        yerr=ordered["horizon_0p01_std"],
        capsize=5,
        color=["#6b7280", "#2563eb", "#dc2626", "#16a34a"],
    )
    axes[0].set_ylabel("mean horizon at 1% error")
    axes[0].set_title("Class-level horizon across seeds")
    axes[0].grid(axis="y", alpha=0.25)

    colors = {"I": "#6b7280", "II": "#2563eb", "III": "#dc2626", "IV": "#16a34a"}
    for cls, sub in by_rule.groupby("wolfram_class"):
        axes[1].scatter(
            sub["one_step_accuracy_mean"],
            sub["horizon_0p05_mean"],
            s=18 + 2.0 * sub["horizon_0p01_std"].fillna(0),
            alpha=0.75,
            color=colors.get(cls, "#111827"),
            label=f"class {cls}",
            edgecolors="none",
        )
    axes[1].set_xlabel("mean one-step accuracy")
    axes[1].set_ylabel("mean horizon at 5% error")
    axes[1].set_title("Accuracy versus horizon (marker size = seed variance)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "multiseed_atlas.png", dpi=170)
    plt.close(fig)

    if not corr.empty:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels([f"seed {c}" for c in corr.columns])
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels([f"seed {c}" for c in corr.index])
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title("Spearman correlation of\nper-rule horizons")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(output_dir / "seed_correlation.png", dpi=170)
        plt.close(fig)


def _plot_hybrid(by_policy: pd.DataFrame, output_dir: Path) -> None:
    selected = [
        "surrogate",
        "periodic_step_4",
        "periodic_step_8",
        "periodic_observe_4",
        "periodic_observe_8",
        "budget_observe_8",
        "support_budget_observe_8",
        "uncertainty_observe_0.25",
        "random_observe_8",
    ]
    sub = by_policy[by_policy["policy"].isin(selected)]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for _, row in sub.iterrows():
        ax.errorbar(
            row["cost_fraction_mean"],
            row["mean_error_mean"],
            xerr=row["cost_fraction_std"] if pd.notna(row["cost_fraction_std"]) else 0,
            yerr=row["mean_error_std"] if pd.notna(row["mean_error_std"]) else 0,
            fmt="o",
            capsize=3,
            markersize=6,
            label=str(row["policy"]),
        )
        ax.annotate(
            str(row["policy"]),
            (row["cost_fraction_mean"], row["mean_error_mean"]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("mean fraction of exact cell-steps")
    ax.set_ylabel("mean microscopic error")
    ax.set_title("Multi-seed cost-accuracy frontier")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "multiseed_hybrid.png", dpi=170)
    plt.close(fig)


def _atlas_report(
    output_dir: Path,
    summary: dict,
    by_rule: pd.DataFrame,
    class_summary: pd.DataFrame,
    corr: pd.DataFrame,
) -> str:
    cards = "".join(
        [
            metric_card(f"{summary['n_rules']}", "rules"),
            metric_card(f"{summary['n_seeds']}", "seeds"),
            metric_card(f"{summary['mean_horizon_1pct']:.1f}", "mean horizon @1%"),
            metric_card(f"{summary['mean_one_step_accuracy']:.3f}", "mean 1-step accuracy"),
            metric_card(f"{summary['seed_correlation']:.2f}", "seed rank correlation"),
            metric_card(
                f"{class_summary.loc[class_summary['wolfram_class']=='IV','horizon_0p01_mean'].iloc[0]:.1f}"
                if (class_summary["wolfram_class"] == "IV").any()
                else "n/a",
                "class IV horizon @1%",
            ),
        ]
    )
    class_cols = [
        "wolfram_class",
        "n_seeds",
        "one_step_accuracy_mean",
        "one_step_accuracy_std",
        "horizon_0p01_mean",
        "horizon_0p01_std",
        "horizon_0p05_mean",
        "horizon_0p05_std",
        "compressibility_mean",
    ]
    rule_cols = [
        "rule",
        "wolfram_class",
        "one_step_accuracy_mean",
        "one_step_accuracy_std",
        "horizon_0p01_mean",
        "horizon_0p01_std",
        "horizon_0p05_mean",
        "horizon_0p05_std",
    ]
    body = f"""
<div class="grid">{cards}</div>
<div class="note">
<strong>Replication unit.</strong> Metrics are averaged within each rule and seed, then
summarized across seeds. The reported intervals are standard deviations across seeds, not
confidence intervals over cells or initial conditions. With three seeds they are a
stability check, not a precise estimate.
</div>
<h2>Atlas figures</h2>
{figure_block("Class-level horizon", output_dir / "multiseed_atlas.png")}
{figure_block("Seed rank correlation", output_dir / "seed_correlation.png")}
<h2>Class summary</h2>
{dataframe_table(class_summary, columns=class_cols, max_rows=10)}
<h2>Stable rules</h2>
{dataframe_table(by_rule.sort_values(['horizon_0p01_std','horizon_0p01_mean'], ascending=[True,False]), columns=rule_cols, max_rows=20)}
<h2>Top horizons</h2>
{dataframe_table(by_rule.sort_values('horizon_0p01_mean', ascending=False), columns=rule_cols, max_rows=20)}
<h2>Interpretation</h2>
<div class="card">
<p>The seed correlation is a rank-stability diagnostic: if the ordering of rules by horizon
is similar across seeds, the atlas is measuring a property of the rule/data regime rather
than an accident of initialization. A low correlation would be a warning that the local
model's horizon is seed-sensitive.</p>
<p>Class-level standard deviations are computed across seeds after averaging rules within a
class. They therefore describe seed stability, not the full spread across rules.</p>
</div>
<h2>Limitations</h2>
<div class="warn">
<ul>
<li>Three seeds are a stability check, not a power calculation.</li>
<li>All seeds use the same rule set, width, horizon, and holdout patterns.</li>
<li>PyTorch GPU training is not bitwise deterministic even with a fixed seed.</li>
<li>Horizon is capped at the configured rollout length; many rules hit the ceiling.</li>
<li>Standard deviations across seeds can be zero when a rule is trivially predictable.</li>
</ul>
</div>
<p class="small">Artifacts: <a href="atlas_all_seeds.csv">atlas_all_seeds.csv</a> ·
<a href="atlas_by_rule.csv">atlas_by_rule.csv</a> ·
<a href="atlas_class_summary.csv">atlas_class_summary.csv</a> ·
<a href="multiseed_atlas.json">multiseed_atlas.json</a></p>
"""
    html = page(
        "Multi-Seed Predictability Atlas",
        "Which atlas conclusions survive a change of initialization?",
        body,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


def _hybrid_report(output_dir: Path, summary: dict, by_policy: pd.DataFrame) -> str:
    cards = "".join(
        [
            metric_card(f"{summary['n_seeds']}", "seeds"),
            metric_card(f"{summary['n_policies']}", "policies"),
            metric_card(
                f"{by_policy.loc[by_policy['policy']=='surrogate','mean_error_mean'].iloc[0]:.3f}",
                "surrogate error",
            ),
            metric_card(
                f"{by_policy.loc[by_policy['policy']=='periodic_step_4','mean_error_mean'].iloc[0]:.3f}",
                "periodic step error",
            ),
            metric_card(
                f"{by_policy.loc[by_policy['policy']=='periodic_observe_4','mean_error_mean'].iloc[0]:.3f}",
                "periodic observe error",
            ),
            metric_card(
                f"{by_policy.loc[by_policy['policy']=='periodic_observe_4','cost_fraction_mean'].iloc[0]:.2f}",
                "observe cost fraction",
            ),
        ]
    )
    cols = [
        "policy",
        "mean_error_mean",
        "mean_error_std",
        "final_error_mean",
        "density_mae_mean",
        "horizon_0p05_mean",
        "cost_fraction_mean",
        "cost_fraction_std",
        "oracle_calls_mean",
    ]
    body = f"""
<div class="grid">{cards}</div>
<div class="note">
<strong>What is replicated?</strong> Each seed retrains every ensemble member and reruns
every policy on the same six rules and the same number of test initial conditions. The
error bars are standard deviations across seeds.
</div>
<h2>Cost-accuracy frontier</h2>
{figure_block("Multi-seed policy frontier", output_dir / "multiseed_hybrid.png")}
<h2>Policy summary</h2>
{dataframe_table(by_policy, columns=cols, max_rows=40)}
<h2>Interpretation</h2>
<div class="card">
<p>The paired comparison that matters is <code>periodic_step</code> versus
<code>periodic_observe</code> at the same nominal exact-cost fraction. A step oracle does
not repair drift; an observation does. If that gap survives across seeds, it is a property
of the oracle semantics, not a single lucky initialization.</p>
<p>Do not read the table as a wall-clock benchmark. Cost is measured in exact cell-steps on
an automaton whose exact update is already cheap.</p>
</div>
<h2>Limitations</h2>
<div class="warn">
<ul>
<li>Three seeds; standard deviations are descriptive.</li>
<li>Policies share the same held-out local patterns and test ICs within each seed.</li>
<li>Budget pacing and thresholds were not tuned per seed.</li>
<li>Ensemble disagreement is not a calibrated error probability.</li>
<li>Exact and observation-based policies can be exact by construction; their value is
their cost, not their zero error.</li>
</ul>
</div>
<p class="small">Artifacts: <a href="hybrid_all_seeds.csv">hybrid_all_seeds.csv</a> ·
<a href="hybrid_by_policy.csv">hybrid_by_policy.csv</a> ·
<a href="multiseed_hybrid.json">multiseed_hybrid.json</a></p>
"""
    html = page(
        "Multi-Seed Adaptive Fidelity",
        "Do the cost-accuracy conclusions survive retraining?",
        body,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


__all__ = [
    "MultiSeedAtlasConfig",
    "MultiSeedHybridConfig",
    "run_multiseed_atlas",
    "run_multiseed_hybrid",
]
