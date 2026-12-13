"""Surrogate-guided search over the 2**18 Life-like rule space.

The expensive evaluator is the exact Life-like simulator.  A random forest is
trained online on already-evaluated rule bits -> interestingness score, and its
mean + beta * std acquisition proposes the next batch.  Every proposed rule is
still evaluated exactly.  Random search with the same evaluation budget is the
baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from ..ca.life import (
    KNOWN_LIFE_RULES,
    LifeRule,
    life_rollout,
    life_rule_from_int,
    random_soup,
)
from ..ca.metrics import compressibility
from ..report import dataframe_table, figure_block, metric_card, page
from ..utils import ensure_dir, save_json, set_seed


@dataclass
class DiscoveryConfig:
    budget: int = 140
    initial_random: int = 28
    batch_size: int = 8
    size: int = 48
    steps: int = 24
    n_soups: int = 3
    density: float = 0.3
    beta: float = 1.0
    allow_b0: bool = False
    seed: int = 0
    output_dir: str = "outputs/discovery"


def _rule_bits(rule_int: int) -> np.ndarray:
    return np.array([(rule_int >> i) & 1 for i in range(18)], dtype=np.float32)


def evaluate_life_rule(
    rule: LifeRule | int | str,
    size: int = 48,
    steps: int = 24,
    n_soups: int = 3,
    density: float = 0.3,
    seed: int = 0,
) -> dict[str, float]:
    """Heuristic interestingness score for one rule.

    The score rewards trajectories that are neither frozen nor fully
    incompressible, remain away from empty/full absorbing states, and keep a
    moderate amount of change.  It is a proxy for "structured dynamics", not a
    test for self-replication or open-ended evolution.
    """
    if isinstance(rule, int):
        rule = life_rule_from_int(rule)
    elif isinstance(rule, str):
        rule = LifeRule.from_notation(rule)
    rng = np.random.default_rng(seed)
    soups = np.stack([random_soup(size, size, density=density, rng=rng) for _ in range(n_soups)])
    scores, complexities, persistences, balances, activities = [], [], [], [], []
    for soup in soups:
        trajectory = life_rollout(soup, rule, steps, keep_initial=True)
        frames = trajectory.astype(np.float32)
        densities = frames.mean(axis=(1, 2))
        changes = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
        complexity = float(np.clip(1.0 - compressibility(trajectory), 0.0, 1.0))
        persistence = float(np.mean((densities > 0.002) & (densities < 0.998)))
        balance = float(np.mean(4.0 * densities * (1.0 - densities)))
        activity = float(np.mean(changes))
        activity_factor = float(np.clip(4.0 * activity * (1.0 - activity), 0.0, 1.0))
        score = complexity * persistence * balance * activity_factor
        scores.append(score)
        complexities.append(complexity)
        persistences.append(persistence)
        balances.append(balance)
        activities.append(activity)
    return {
        "score": float(np.mean(scores)),
        "complexity": float(np.mean(complexities)),
        "persistence": float(np.mean(persistences)),
        "balance": float(np.mean(balances)),
        "activity": float(np.mean(activities)),
    }


def _sample_rules(
    rng: np.random.Generator, n: int, exclude: set[int] | None = None, allow_b0: bool = False
) -> list[int]:
    exclude = exclude or set()
    out: list[int] = []
    attempts = 0
    limit = max(10_000, n * 200)
    while len(out) < n and attempts < limit:
        value = int(rng.integers(0, 2**18))
        attempts += 1
        if not allow_b0 and (value & 1):
            continue
        if value not in exclude and value not in out:
            out.append(value)
    return out


def _mutate(
    parent: int, rng: np.random.Generator, n_flips: int, allow_b0: bool
) -> int:
    bits = np.array([(parent >> i) & 1 for i in range(18)], dtype=np.int8)
    positions = rng.choice(18, size=n_flips, replace=False)
    bits[positions] ^= 1
    if not allow_b0:
        bits[0] = 0
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def _propose(
    model: RandomForestRegressor,
    evaluated: dict[int, dict[str, float]],
    rng: np.random.Generator,
    config: DiscoveryConfig,
    n: int,
) -> list[int]:
    ranked = sorted(evaluated, key=lambda k: evaluated[k]["score"], reverse=True)
    top = ranked[: min(20, len(ranked))]
    proposals: set[int] = set()
    while len(proposals) < n * 6:
        if top and rng.random() < 0.75:
            parent = int(rng.choice(top))
            child = _mutate(parent, rng, int(rng.integers(1, 4)), config.allow_b0)
        elif len(top) >= 2:
            a = int(rng.choice(top))
            b = int(rng.choice(top))
            mask = int(rng.integers(0, 2**18))
            child = (a & mask) | (b & ~mask & (2**18 - 1))
            if not config.allow_b0:
                child &= ~1
        else:
            child = _sample_rules(rng, 1, allow_b0=config.allow_b0)[0]
        if child not in evaluated:
            proposals.add(child)
    raw = list(proposals)
    X = np.stack([_rule_bits(v) for v in raw])
    preds = np.stack([tree.predict(X) for tree in model.estimators_])
    mean = preds.mean(axis=0)
    std = preds.std(axis=0)
    acquisition = mean + config.beta * std
    order = np.argsort(-acquisition)
    return [raw[i] for i in order[:n]]


def _run_search(
    config: DiscoveryConfig,
    initial: list[int],
    initial_scores: dict[int, dict[str, float]],
    guided: bool,
    seed: int,
) -> tuple[list[dict], list[float]]:
    rng = np.random.default_rng(seed)
    evaluated = dict(initial_scores)
    sequence = list(initial)
    rows: list[dict] = []
    best = -np.inf
    for i, rule_int in enumerate(sequence):
        result = evaluated[rule_int]
        best = max(best, result["score"])
        rows.append(
            {
                "policy": "guided" if guided else "random",
                "evaluation": i,
                "rule_int": rule_int,
                "rule": life_rule_from_int(rule_int).notation,
                "best_so_far": best,
                **result,
            }
        )
    while len(sequence) < config.budget:
        remaining = config.budget - len(sequence)
        if guided and len(evaluated) >= 12:
            X = np.stack([_rule_bits(v) for v in evaluated])
            y = np.array([evaluated[v]["score"] for v in evaluated], dtype=np.float32)
            model = RandomForestRegressor(
                n_estimators=180,
                min_samples_leaf=2,
                max_features=0.8,
                random_state=seed + len(sequence),
                n_jobs=-1,
            )
            model.fit(X, y)
            candidates = _propose(model, evaluated, rng, config, min(config.batch_size, remaining))
        else:
            candidates = _sample_rules(
                rng,
                min(config.batch_size, remaining),
                exclude=set(evaluated),
                allow_b0=config.allow_b0,
            )
        for rule_int in candidates:
            if rule_int in evaluated:
                continue
            result = evaluate_life_rule(
                rule_int,
                size=config.size,
                steps=config.steps,
                n_soups=config.n_soups,
                density=config.density,
                seed=config.seed + 7 * len(sequence),
            )
            evaluated[rule_int] = result
            sequence.append(rule_int)
            best = max(best, result["score"])
            rows.append(
                {
                    "policy": "guided" if guided else "random",
                    "evaluation": len(sequence) - 1,
                    "rule_int": rule_int,
                    "rule": life_rule_from_int(rule_int).notation,
                    "best_so_far": best,
                    **result,
                }
            )
            if len(sequence) >= config.budget:
                break
    return rows, [row["best_so_far"] for row in rows]


def run_discovery(config: DiscoveryConfig | None = None) -> dict[str, object]:
    config = config or DiscoveryConfig()
    set_seed(config.seed)
    output_dir = ensure_dir(config.output_dir)
    rng = np.random.default_rng(config.seed)
    initial = _sample_rules(
        rng, min(config.initial_random, config.budget), allow_b0=config.allow_b0
    )
    initial_scores = {
        rule_int: evaluate_life_rule(
            rule_int,
            size=config.size,
            steps=config.steps,
            n_soups=config.n_soups,
            density=config.density,
            seed=config.seed + 13 * i,
        )
        for i, rule_int in enumerate(initial)
    }

    guided_rows, guided_curve = _run_search(
        config, initial, initial_scores, guided=True, seed=config.seed + 101
    )
    random_rows, random_curve = _run_search(
        config, initial, initial_scores, guided=False, seed=config.seed + 202
    )

    known_rows = []
    for name, notation in KNOWN_LIFE_RULES.items():
        rule = LifeRule.from_notation(notation)
        result = evaluate_life_rule(
            rule,
            size=config.size,
            steps=config.steps,
            n_soups=config.n_soups,
            density=config.density,
            seed=config.seed + 303,
        )
        known_rows.append({"name": name, "rule": notation, **result})

    frame = pd.DataFrame(guided_rows + random_rows)
    frame.to_csv(output_dir / "evaluations.csv", index=False)
    guided_frame = frame[frame["policy"] == "guided"].sort_values("score", ascending=False)
    random_frame = frame[frame["policy"] == "random"].sort_values("score", ascending=False)
    top = guided_frame.head(12)
    top.to_csv(output_dir / "top_rules.csv", index=False)
    known = pd.DataFrame(known_rows).sort_values("score", ascending=False)
    known.to_csv(output_dir / "known_rules.csv", index=False)

    guided_best = float(guided_frame["score"].max())
    random_best = float(random_frame["score"].max())
    summary = {
        "config": asdict(config),
        "guided_best": guided_best,
        "random_best": random_best,
        "guided_top10_mean": float(guided_frame.head(10)["score"].mean()),
        "random_top10_mean": float(random_frame.head(10)["score"].mean()),
        "guided_best_rule": str(guided_frame.iloc[0]["rule"]),
        "random_best_rule": str(random_frame.iloc[0]["rule"]),
        "guided_auc": float(np.mean(guided_curve)),
        "random_auc": float(np.mean(random_curve)),
        "top_rules": top.to_dict(orient="records"),
        "known_rules": known.to_dict(orient="records"),
    }
    save_json(output_dir / "discovery.json", summary)
    _plot_curves(guided_curve, random_curve, output_dir)
    _plot_patterns(top, output_dir, config)
    report = _report(output_dir, config, summary, top, known)
    summary["report"] = report
    return summary


def _plot_curves(guided: list[float], random: list[float], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(guided, label="surrogate-guided", color="#2563eb")
    ax.plot(random, label="random search", color="#9ca3af", linestyle="--")
    ax.set_xlabel("exact evaluations")
    ax.set_ylabel("best interestingness score")
    ax.set_title("Rule discovery: guided versus random")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "best_so_far.png", dpi=170)
    plt.close(fig)


def _plot_patterns(top: pd.DataFrame, output_dir: Path, config: DiscoveryConfig) -> None:
    if top.empty:
        return
    rules = list(top.head(4)["rule"].astype(str))
    rules.append("B3/S23")
    fig, axes = plt.subplots(1, len(rules), figsize=(3.0 * len(rules), 3.2), squeeze=False)
    for ax, notation in zip(axes[0], rules):
        rule = LifeRule.from_notation(notation)
        soup = random_soup(config.size, config.size, density=config.density, rng=np.random.default_rng(7))
        trajectory = life_rollout(soup, rule, min(48, config.steps * 2), keep_initial=False)
        ax.imshow(trajectory[-1], cmap="binary", interpolation="nearest")
        ax.set_title(notation, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Final states of top discovered rules (right: Conway Life)", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "top_patterns.png", dpi=170)
    plt.close(fig)


def _report(
    output_dir: Path,
    config: DiscoveryConfig,
    summary: dict,
    top: pd.DataFrame,
    known: pd.DataFrame,
) -> str:
    cards = "".join(
        [
            metric_card(f"{config.budget}", "exact evaluations"),
            metric_card(f"{summary['guided_best']:.3f}", "guided best score"),
            metric_card(f"{summary['random_best']:.3f}", "random best score"),
            metric_card(f"{summary['guided_top10_mean']:.3f}", "guided top-10 mean"),
            metric_card(f"{summary['random_top10_mean']:.3f}", "random top-10 mean"),
            metric_card(f"{summary['guided_best_rule']}", "best discovered rule"),
        ]
    )
    top_cols = ["rule", "score", "complexity", "persistence", "balance", "activity", "rule_int"]
    known_cols = ["name", "rule", "score", "complexity", "persistence", "balance", "activity"]
    body = f"""
<div class="grid">{cards}</div>
<div class="note">
<strong>What is being optimized?</strong> The fitness is a deliberately simple proxy for
structured, non-absorbing dynamics: incompressibility × persistence × density balance ×
a moderate-activity factor. It is <em>not</em> a self-replication or open-ended-evolution
objective. The scientific claim is about the search mechanism, not about the top rule.
</div>
<h2>Search curves</h2>
{figure_block("Best score versus exact evaluations", output_dir / "best_so_far.png")}
<h2>Top discovered rules</h2>
{dataframe_table(top, columns=top_cols, max_rows=12)}
<h2>Known reference rules</h2>
{dataframe_table(known, columns=known_cols, max_rows=12)}
<h2>Final patterns</h2>
{figure_block("Final states", output_dir / "top_patterns.png")}
<h2>Interpretation</h2>
<div class="card">
<p>The random forest is not trusted as a ground-truth evaluator. It is an inexpensive
acquisition model that decides <em>which</em> rules deserve an exact rollout. This is the
same logic as Bayesian optimization: a surrogate narrows the candidate set, while the
exact evaluator remains the only source of reported performance.</p>
<p>Compare the best-so-far curves and the top-10 means. A gain over random search means
that the learned acquisition is informative about this rule landscape. A flat or noisy
curve would be an equally valid negative result.</p>
</div>
<h2>Limitations</h2>
<div class="warn">
<ul>
<li>The fitness proxy can be gamed and is sensitive to grid size, steps, soup density,
and the compressibility implementation.</li>
<li>Random soups are not a systematic test for gliders, oscillators, or self-replication.</li>
<li>The 2**18 rule space is tiny; random search is already strong.</li>
<li>No claim is made that a high-scoring rule is novel or biologically meaningful.</li>
<li>Extending the evaluator to target glider persistence, growth from seeds, or
self-replication is the natural next experiment.</li>
</ul>
</div>
<p class="small">Artifacts: <a href="evaluations.csv">evaluations.csv</a> ·
<a href="top_rules.csv">top_rules.csv</a> ·
<a href="known_rules.csv">known_rules.csv</a> ·
<a href="discovery.json">discovery.json</a></p>
"""
    html = page(
        "Surrogate-Guided Rule Discovery",
        "A random forest proposes; the exact Life-like simulator disposes.",
        body,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


__all__ = ["DiscoveryConfig", "evaluate_life_rule", "run_discovery"]
