"""Figures for the predictability atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..ca.elementary import rollout as eca_rollout, random_states
from ..models.local import rollout_surrogate_1d
from ..utils import ensure_dir, get_device

CLASS_COLORS = {"I": "#6b7280", "II": "#2563eb", "III": "#dc2626", "IV": "#16a34a"}
CLASS_ORDER = ["I", "II", "III", "IV"]


def _save(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_horizon_vs_sensitivity(frame: pd.DataFrame, output_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for cls in CLASS_ORDER:
        sub = frame[frame["wolfram_class"] == cls]
        if sub.empty:
            continue
        ax.scatter(
            sub["damage_slope"] + 1e-7,
            sub["horizon_0p01"],
            s=28,
            alpha=0.8,
            label=f"class {cls}",
            color=CLASS_COLORS[cls],
            edgecolors="none",
        )
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlabel("damage-front growth rate (perturbation sensitivity)")
    ax.set_ylabel("microscopic horizon at 1% error (steps)")
    ax.set_title("Sensitivity vs learnable rollout horizon")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, output_dir / "horizon_vs_sensitivity.png")


def plot_accuracy_vs_horizon(frame: pd.DataFrame, output_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for cls in CLASS_ORDER:
        sub = frame[frame["wolfram_class"] == cls]
        if sub.empty:
            continue
        ax.scatter(
            sub["one_step_accuracy"],
            sub["horizon_0p05"],
            s=28,
            alpha=0.8,
            label=f"class {cls}",
            color=CLASS_COLORS[cls],
            edgecolors="none",
        )
    ax.set_xlabel("one-step accuracy on held-out states")
    ax.set_ylabel("rollout horizon at 5% error (steps)")
    ax.set_title("Local accuracy is not long-horizon accuracy")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, output_dir / "accuracy_vs_horizon.png")


def plot_class_summary(frame: pd.DataFrame, output_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    data_h = [
        frame.loc[frame["wolfram_class"] == cls, "horizon_0p01"].to_numpy()
        for cls in CLASS_ORDER
    ]
    data_a = [
        frame.loc[frame["wolfram_class"] == cls, "one_step_accuracy"].to_numpy()
        for cls in CLASS_ORDER
    ]
    axes[0].boxplot(data_h, labels=CLASS_ORDER, showfliers=False)
    axes[0].set_title("Microscopic horizon (1% error)")
    axes[0].set_xlabel("Wolfram class")
    axes[0].set_ylabel("steps")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].boxplot(data_a, labels=CLASS_ORDER, showfliers=False)
    axes[1].set_title("One-step accuracy")
    axes[1].set_xlabel("Wolfram class")
    axes[1].set_ylabel("fraction correct")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(axis="y", alpha=0.25)
    return _save(fig, output_dir / "class_summary.png")


def plot_compressibility(frame: pd.DataFrame, output_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for cls in CLASS_ORDER:
        sub = frame[frame["wolfram_class"] == cls]
        if sub.empty:
            continue
        ax.scatter(
            sub["compressibility"],
            sub["horizon_0p05"],
            s=28,
            alpha=0.8,
            label=f"class {cls}",
            color=CLASS_COLORS[cls],
            edgecolors="none",
        )
    ax.set_xlabel("spatiotemporal compressibility (1 = highly regular)")
    ax.set_ylabel("rollout horizon at 5% error (steps)")
    ax.set_title("Regularity and predictability")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, output_dir / "compressibility_vs_horizon.png")


def plot_rule_landscape(frame: pd.DataFrame, output_dir: Path) -> str:
    ordered = frame.sort_values(["wolfram_class", "horizon_0p01", "rule"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    colors = [CLASS_COLORS.get(c, "#111827") for c in ordered["wolfram_class"]]
    ax.bar(np.arange(len(ordered)), ordered["horizon_0p01"], color=colors, width=0.9)
    ax.set_xlabel("elementary rules, grouped by class and horizon")
    ax.set_ylabel("horizon at 1% error")
    ax.set_title("Predictability landscape across 256 elementary rules")
    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", color=CLASS_COLORS[c], label=f"class {c}")
        for c in CLASS_ORDER
    ]
    ax.legend(handles=handles, frameon=False, ncol=4)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, output_dir / "rule_landscape.png")


def plot_error_curves(
    records: Sequence[dict], output_dir: Path, rules: Iterable[int] = (30, 90, 110, 184)
) -> str:
    by_rule = {int(r["rule"]): r for r in records}
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for rule in rules:
        record = by_rule.get(int(rule))
        if record is None:
            continue
        curve = np.asarray(record["error_curve"], dtype=float)
        ax.plot(curve, label=f"rule {rule} ({record['wolfram_class']})")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("fraction of cells wrong")
    ax.set_title("Error accumulation on unseen initial conditions")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, output_dir / "error_curves.png")


def plot_space_time_examples(
    output_dir: Path,
    rules: Iterable[int] = (30, 90, 110, 184),
    models_dir: str | Path | None = None,
    width: int = 96,
    steps: int = 64,
    seed: int = 0,
) -> str | None:
    from .build import load_rule_model

    models_path = Path(models_dir) if models_dir is not None else output_dir / "models"
    available = [int(r) for r in rules if (models_path / f"rule_{int(r):03d}.pt").exists()]
    if not available:
        return None
    device = get_device()
    n = len(available)
    fig, axes = plt.subplots(n, 2, figsize=(9.2, 2.2 * n), squeeze=False)
    for row, rule in enumerate(available):
        rng = np.random.default_rng(seed + rule)
        initial = random_states(1, width, density=0.5, rng=rng)
        exact = eca_rollout(initial[0], rule, steps, keep_initial=True)
        model = load_rule_model(rule, output_dir=models_path.parent, device=device)
        predicted = rollout_surrogate_1d(model, initial, steps, device=device).states[:, 0, :]
        axes[row, 0].imshow(exact.T, cmap="binary", aspect="auto", interpolation="nearest")
        axes[row, 0].set_title(f"exact, rule {rule}")
        axes[row, 1].imshow(predicted.T, cmap="binary", aspect="auto", interpolation="nearest")
        axes[row, 1].set_title(f"surrogate, rule {rule}")
        for col in range(2):
            axes[row, col].set_xlabel("time")
            axes[row, col].set_ylabel("space")
    fig.suptitle("Exact and learned space-time diagrams", y=1.01)
    return _save(fig, output_dir / "space_time_examples.png")


def make_atlas_figures(
    frame: pd.DataFrame,
    records: Sequence[dict],
    output_dir: str | Path,
    example_rules: Iterable[int] = (30, 90, 110, 184),
) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    figures = {
        "horizon_vs_sensitivity": plot_horizon_vs_sensitivity(frame, output_dir),
        "accuracy_vs_horizon": plot_accuracy_vs_horizon(frame, output_dir),
        "class_summary": plot_class_summary(frame, output_dir),
        "compressibility": plot_compressibility(frame, output_dir),
        "rule_landscape": plot_rule_landscape(frame, output_dir),
        "error_curves": plot_error_curves(records, output_dir, example_rules),
    }
    example = plot_space_time_examples(output_dir, example_rules)
    if example is not None:
        figures["space_time_examples"] = example
    return figures


__all__ = [
    "make_atlas_figures",
    "plot_accuracy_vs_horizon",
    "plot_class_summary",
    "plot_compressibility",
    "plot_error_curves",
    "plot_horizon_vs_sensitivity",
    "plot_rule_landscape",
    "plot_space_time_examples",
]
