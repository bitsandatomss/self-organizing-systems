"""Build a quantitative predictability atlas for elementary cellular automata.

For every rule we record:

* exact dynamical diagnostics (Wolfram class, sensitivity, compressibility),
* how well a local neural surrogate learns the rule from partial observations,
* how long its autonomous rollout stays close to the exact trajectory,
* whether coarse density remains predictable after microscopic error dominates.

The atlas is a map of *learnability and predictability*, not a leaderboard.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ..ca.elementary import (
    ALL_RULES,
    rollout as eca_rollout,
    random_states,
    wolfram_class,
)
from ..ca.metrics import (
    binary_entropy,
    compressibility,
    damage_spreading_eca,
    estimate_period,
    trajectory_metrics,
)
from ..models.local import rollout_surrogate_1d, train_eca_surrogate
from ..utils import ensure_dir, get_device, save_json, set_seed, timer


def quick_rules() -> list[int]:
    """A compact set spanning all four Wolfram classes and their symmetries."""
    return [0, 8, 32, 40, 128, 136, 160, 168, 1, 4, 18, 22, 30, 45, 54, 60, 90, 105, 106, 110, 122, 126, 146, 150, 184, 204, 41, 51, 57, 62, 73]


@dataclass
class AtlasConfig:
    rules: Sequence[int] | None = None
    quick: bool = False
    width: int = 96
    train_ics: int = 16
    test_ics: int = 8
    train_steps: int = 12
    horizon: int = 64
    epochs: int = 120
    hidden: int = 64
    depth: int = 2
    batch_size: int = 4096
    lr: float = 5e-3
    seed: int = 0
    holdout_patterns: tuple[int, ...] = (0, 7)
    save_models: bool = False
    device: str | None = None
    output_dir: str = "outputs/atlas"

    def resolved_rules(self) -> list[int]:
        if self.rules is not None:
            rules = sorted({int(r) for r in self.rules})
        elif self.quick:
            rules = sorted(set(quick_rules()))
        else:
            rules = list(ALL_RULES)
        for rule in rules:
            if not 0 <= rule <= 255:
                raise ValueError(f"rule out of range: {rule}")
        return rules

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["rules"] = self.resolved_rules()
        return data


def _trajectory_diagnostics(
    trajectory: np.ndarray, rule: int, width: int, horizon: int, seed: int
) -> dict[str, object]:
    frames = np.asarray(trajectory, dtype=np.uint8)
    entropies = np.array([binary_entropy(frame) for frame in frames.reshape(len(frames), -1)])
    periods = [estimate_period(trajectory[:, i, :]) for i in range(trajectory.shape[1])]
    valid_periods = [p for p in periods if p is not None]
    return {
        "entropy_mean": float(entropies.mean()),
        "entropy_final": float(entropies[-1]),
        "compressibility": float(compressibility(frames)),
        "period_median": float(np.median(valid_periods)) if valid_periods else None,
        "periodic_fraction": float(len(valid_periods) / max(1, len(periods))),
    }


def build_eca_atlas(config: AtlasConfig | None = None) -> pd.DataFrame:
    """Run the atlas experiment and write CSV/JSON artifacts."""
    config = config or AtlasConfig()
    set_seed(config.seed)
    output_dir = ensure_dir(config.output_dir)
    model_dir = ensure_dir(output_dir / "models") if config.save_models else None
    device = torch.device(config.device) if config.device else get_device()
    rules = config.resolved_rules()
    records: list[dict[str, object]] = []

    for rule in tqdm(rules, desc="atlas", unit="rule"):
        exact_start = np.random.default_rng(config.seed + rule * 101)
        test_initial = random_states(
            config.test_ics, config.width, density=0.5, rng=exact_start
        )
        with timer() as exact_timer:
            exact_trajectory = eca_rollout(
                test_initial, rule, config.horizon, keep_initial=True
            )

        model, train_meta = train_eca_surrogate(
            rule,
            n_train_ics=config.train_ics,
            n_test_ics=max(2, config.test_ics // 2),
            width=config.width,
            train_steps=config.train_steps,
            seed=config.seed + rule,
            hidden=config.hidden,
            depth=config.depth,
            epochs=config.epochs,
            batch_size=config.batch_size,
            lr=config.lr,
            device=device,
            holdout_patterns=config.holdout_patterns,
        )
        with timer() as surrogate_timer:
            rollout = rollout_surrogate_1d(
                model,
                test_initial,
                config.horizon,
                boundary="wrap",
                device=device,
            )
        surrogate_trajectory = rollout.states
        metrics = trajectory_metrics(
            surrogate_trajectory, exact_trajectory, thresholds=(0.01, 0.05, 0.1)
        )
        diagnostics = _trajectory_diagnostics(
            exact_trajectory, rule, config.width, config.horizon, config.seed + rule
        )
        damage = damage_spreading_eca(
            rule,
            width=config.width,
            steps=min(config.horizon, 64),
            trials=4,
            seed=config.seed + rule,
        )

        record: dict[str, object] = {
            "rule": int(rule),
            "binary": format(int(rule), "08b"),
            "wolfram_class": wolfram_class(rule),
            "one_step_accuracy": train_meta["one_step_accuracy"],
            "train_accuracy": train_meta["train_accuracy"],
            "pattern_coverage": train_meta["pattern_coverage"],
            "holdout_patterns": ",".join(map(str, train_meta["holdout_patterns"])),
            "n_train": train_meta["n_train"],
            "train_seconds": train_meta["train_seconds"],
            "exact_rollout_seconds": exact_timer["seconds"],
            "surrogate_rollout_seconds": surrogate_timer["seconds"],
            "damage_slope": damage["slope"],
            "damage_log_slope": damage["log_slope"],
            "damage_max": damage["max"],
            "damage_final": damage["final"],
            **diagnostics,
            **{
                key: value
                for key, value in metrics.items()
                if key
                in {
                    "final_error",
                    "mean_error",
                    "max_error",
                    "density_mae",
                    "density_final_error",
                    "entropy_mae",
                    "density_corr",
                    "error_auc",
                    "horizon_0p01",
                    "horizon_0p05",
                    "horizon_0p1",
                    "horizon_0p01_fraction",
                    "horizon_0p05_fraction",
                    "horizon_0p1_fraction",
                }
            },
            "error_curve": metrics["error_curve"],
            "density_error_curve": metrics["density_error_curve"],
        }
        records.append(record)

        if model_dir is not None:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "in_dim": model.in_dim,
                    "hidden": config.hidden,
                    "depth": config.depth,
                    "rule": int(rule),
                },
                model_dir / f"rule_{rule:03d}.pt",
            )

    frame = pd.DataFrame(records)
    scalar_columns = [
        c for c in frame.columns if c not in {"error_curve", "density_error_curve"}
    ]
    frame[scalar_columns].to_csv(output_dir / "atlas.csv", index=False)
    save_json(output_dir / "atlas.json", records)
    save_json(output_dir / "config.json", config.to_dict())
    return frame


def load_atlas(output_dir: str | Path = "outputs/atlas") -> tuple[pd.DataFrame, list[dict]]:
    output_dir = Path(output_dir)
    frame = pd.read_csv(output_dir / "atlas.csv")
    with (output_dir / "atlas.json").open("r", encoding="utf-8") as fh:
        records = json.load(fh)
    return frame, records


def load_rule_model(
    rule: int,
    output_dir: str | Path = "outputs/atlas",
    device: torch.device | None = None,
):
    from ..models.local import LocalMLP

    device = device or get_device()
    path = Path(output_dir) / "models" / f"rule_{rule:03d}.pt"
    payload = torch.load(path, map_location=device, weights_only=False)
    model = LocalMLP(
        in_dim=int(payload["in_dim"]),
        hidden=int(payload["hidden"]),
        depth=int(payload["depth"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


__all__ = [
    "AtlasConfig",
    "build_eca_atlas",
    "load_atlas",
    "load_rule_model",
    "quick_rules",
]
