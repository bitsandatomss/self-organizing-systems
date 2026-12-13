"""HTML report for the ECA predictability atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from ..report import dataframe_table, figure_block, metric_card, page
from ..utils import ensure_dir


def _fmt(value: object, digits: int = 3) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{digits}f}"


def _class_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls, sub in frame.groupby("wolfram_class"):
        rows.append(
            {
                "class": cls,
                "rules": len(sub),
                "one_step_accuracy": sub["one_step_accuracy"].mean(),
                "horizon_1pct": sub["horizon_0p01"].mean(),
                "horizon_5pct": sub["horizon_0p05"].mean(),
                "density_mae": sub["density_mae"].mean(),
                "damage_slope": sub["damage_slope"].mean(),
                "compressibility": sub["compressibility"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("class")


def build_atlas_report(
    output_dir: str | Path,
    frame: pd.DataFrame,
    records: Sequence[dict],
    figures: dict[str, str],
    config: dict[str, object],
    extra_sections: Iterable[str] | None = None,
    title: str = "A Predictability Atlas for Elementary Cellular Automata",
) -> str:
    output_dir = ensure_dir(output_dir)
    summary = _class_summary(frame)
    mean_acc = float(frame["one_step_accuracy"].mean())
    mean_h1 = float(frame["horizon_0p01"].mean())
    mean_h5 = float(frame["horizon_0p05"].mean())
    mean_density = float(frame["density_mae"].mean())
    corr_sens = frame[["damage_slope", "horizon_0p01"]].corr().iloc[0, 1]
    corr_acc = frame[["one_step_accuracy", "horizon_0p05"]].corr().iloc[0, 1]
    n_rules = len(frame)

    cards = "".join(
        [
            metric_card(str(n_rules), "rules measured"),
            metric_card(_fmt(mean_acc), "mean 1-step accuracy"),
            metric_card(_fmt(mean_h1, 1), "mean horizon @1% error"),
            metric_card(_fmt(mean_h5, 1), "mean horizon @5% error"),
            metric_card(_fmt(mean_density, 4), "mean density MAE"),
            metric_card(_fmt(corr_sens, 2), "corr(sensitivity, horizon)"),
        ]
    )

    columns = [
        "rule",
        "wolfram_class",
        "pattern_coverage",
        "one_step_accuracy",
        "horizon_0p01",
        "horizon_0p05",
        "density_mae",
        "damage_slope",
        "compressibility",
        "train_seconds",
    ]
    notable = frame.sort_values(["wolfram_class", "rule"]).head(20)
    most_predictable = frame.sort_values(["horizon_0p01", "one_step_accuracy"], ascending=False).head(12)
    least_predictable = frame.sort_values(["horizon_0p01", "one_step_accuracy"]).head(12)

    fig_html = "".join(
        figure_block(name.replace("_", " ").title(), path, "")
        for name, path in figures.items()
    )

    body = f"""
<div class="grid">{cards}</div>

<div class="note">
<strong>What this measures.</strong> Each rule is learned from exact trajectories with a
deliberately incomplete view: {config.get('holdout_patterns')} local neighbourhood
patterns are withheld from training. The surrogate is then rolled forward autonomously
on unseen initial conditions. The atlas asks not only whether the learned local rule is
accurate, but how quickly microscopic error grows and whether coarse density survives.
</div>

<h2>Class summary</h2>
{dataframe_table(summary, max_rows=10)}

<p>Correlation between perturbation sensitivity and 1% horizon: <strong>{_fmt(corr_sens, 3)}</strong>.
Correlation between one-step accuracy and 5% horizon: <strong>{_fmt(corr_acc, 3)}</strong>.
A high one-step accuracy clearly does not guarantee a long autonomous rollout.</p>

<h2>Figures</h2>
{fig_html}

<h2>Most predictable rules in this run</h2>
{dataframe_table(most_predictable, columns=columns, max_rows=12)}

<h2>Least predictable rules in this run</h2>
{dataframe_table(least_predictable, columns=columns, max_rows=12)}

<h2>Notable rules</h2>
{dataframe_table(notable, columns=columns, max_rows=20)}

<h2>Method</h2>
<div class="card">
<p><strong>Oracle.</strong> Exact synchronous ECA update on a periodic ring. Every
prediction is compared against the exact trajectory from the same initial condition.</p>
<p><strong>Surrogate.</strong> A small MLP applied independently to every three-cell
neighbourhood. It is trained on transition pairs collected across several independent
initial conditions and time steps. No rule table is supplied.</p>
<p><strong>Partial observation.</strong> By withholding local patterns, the experiment
creates a realistic gap between the data a learner has seen and the states it will
encounter. With <code>holdout_patterns=()</code> the learner can recover the rule exactly
on this finite rule family; the interesting failures then move to sample efficiency,
cross-rule transfer, and distribution shift.</p>
<p><strong>Metrics.</strong> Microscopic error is the fraction of differing cells.
Density error is the difference in the fraction of active cells. Horizons are the first
step at which error exceeds a threshold. Damage growth is measured by perturbing one
cell and tracking the spreading front.</p>
</div>

<h2>Limitations</h2>
<div class="warn">
<ul>
<li>Elementary CA are cheap to simulate exactly. This atlas is a controlled test of
learnability and scheduling logic, not evidence of wall-clock speedups on ECA.</li>
<li>A finite local rule can be recovered exactly from enough observations. That is a
feature of the domain, not a general property of surrogates.</li>
<li>Wolfram classes are coarse labels; the continuous metrics above are the primary data.</li>
<li>Held-out local patterns are an intentional stress test. Full-coverage results answer a
different question.</li>
<li>Density is only one coarse observable. A model can preserve density while missing
structure, rare events, or causal mechanisms.</li>
</ul>
</div>

<h2>Artifacts</h2>
<p class="small">Raw table: <a href="atlas.csv">atlas.csv</a> · full records and error
curves: <a href="atlas.json">atlas.json</a> · configuration: <a href="config.json">config.json</a></p>
"""

    for section in extra_sections or []:
        body += section

    html = page(title, "When does a learned local rule become a trustworthy simulator?", body)
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


__all__ = ["build_atlas_report"]
