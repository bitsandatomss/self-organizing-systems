"""Macroscopic / behavioural surrogates.

A microscopic surrogate predicts every cell.  A behavioural surrogate predicts
observables such as density, disorder, or transition rates.  The latter can
remain useful even when the former's microscopic rollout has diverged.

This module implements a small GRU conditioned on rule bits.  It is deliberately
simple: the scientific question is not whether a large model can fit density
curves, but whether *coarse* predictability survives where *microscopic*
predictability does not.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from ..ca.elementary import random_states, rollout as eca_rollout, rule_bits as eca_rule_bits
from ..ca.metrics import MACRO_FEATURE_NAMES, trajectory_macro_features
from ..utils import get_device, set_seed, timer


class MacroGRU(nn.Module):
    """Predict the next ``horizon`` density values from a short macro history."""

    def __init__(
        self,
        n_features: int = len(MACRO_FEATURE_NAMES),
        n_rule_bits: int = 8,
        hidden: int = 64,
        horizon: int = 16,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        self.rule_proj = nn.Linear(n_rule_bits, hidden)
        self.gru = nn.GRU(n_features + hidden, hidden, batch_first=True, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, horizon),
        )
        self.horizon = horizon

    def forward(self, x: torch.Tensor, rule_bits: torch.Tensor) -> torch.Tensor:
        rule = self.rule_proj(rule_bits.float())
        rule_seq = rule.unsqueeze(1).expand(-1, x.shape[1], -1)
        inputs = torch.cat([x.float(), rule_seq], dim=-1)
        _, hidden = self.gru(inputs)
        return torch.sigmoid(self.head(hidden[-1]))


def build_macro_dataset(
    rules: Sequence[int],
    n_ics: int = 12,
    width: int = 96,
    steps: int = 48,
    window: int = 4,
    horizon: int = 16,
    seed: int = 0,
    density: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (macro-history, rule-bits, future-density) windows from exact runs."""
    if steps < window + horizon:
        raise ValueError("steps must be at least window + horizon")
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    rs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for rule in rules:
        initial = random_states(n_ics, width, density=density, rng=rng)
        traj = eca_rollout(initial, rule, steps, keep_initial=True)
        features = np.stack(
            [trajectory_macro_features(traj[:, i, :]) for i in range(n_ics)], axis=0
        )
        densities_by_ic = np.stack(
            [np.mean(traj[:, i, :], axis=1) for i in range(n_ics)], axis=0
        )
        rb = eca_rule_bits(rule)
        for i in range(n_ics):
            for t in range(window - 1, steps - horizon + 1):
                xs.append(features[i, t - window + 1 : t + 1, :])
                rs.append(rb)
                ys.append(densities_by_ic[i, t + 1 : t + 1 + horizon])
    return (
        np.stack(xs).astype(np.float32),
        np.stack(rs).astype(np.float32),
        np.stack(ys).astype(np.float32),
    )


def train_macro_gru(
    X: np.ndarray,
    rule_bits: np.ndarray,
    y: np.ndarray,
    hidden: int = 64,
    epochs: int = 40,
    batch_size: int = 512,
    lr: float = 3e-3,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[MacroGRU, dict[str, object]]:
    set_seed(seed)
    device = device or get_device()
    x_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    r_t = torch.as_tensor(rule_bits, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    model = MacroGRU(
        n_features=x_t.shape[-1],
        n_rule_bits=r_t.shape[-1],
        hidden=hidden,
        horizon=y_t.shape[-1],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    n = x_t.shape[0]
    history: dict[str, list[float]] = {"loss": [], "mae": []}
    with timer() as t:
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            total_loss = 0.0
            total_mae = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                pred = model(x_t[idx], r_t[idx])
                loss = loss_fn(pred, y_t[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += float(loss.detach()) * len(idx)
                total_mae += float(torch.mean(torch.abs(pred - y_t[idx])).detach()) * len(idx)
            history["loss"].append(total_loss / n)
            history["mae"].append(total_mae / n)
            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(
                    f"  epoch {epoch + 1:4d} mse={history['loss'][-1]:.6f} "
                    f"mae={history['mae'][-1]:.5f}"
                )
    model.eval()
    history["seconds"] = [t["seconds"]]
    return model, history


@torch.no_grad()
def predict_macro(
    model: MacroGRU,
    X: np.ndarray,
    rule_bits: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    x_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    r_t = torch.as_tensor(rule_bits, dtype=torch.float32, device=device)
    return model(x_t, r_t).cpu().numpy()


def persistence_baseline(X: np.ndarray, horizon: int) -> np.ndarray:
    """Predict that the last observed density stays constant."""
    last = X[:, -1, 0]
    return np.repeat(last[:, None], horizon, axis=1)


def evaluate_rule_macro(
    model: MacroGRU,
    rule: int,
    n_ics: int = 8,
    width: int = 96,
    steps: int = 48,
    window: int = 4,
    horizon: int = 16,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Evaluate one-step-ahead macro forecasts over an exact trajectory."""
    X, rb, y = build_macro_dataset(
        [rule], n_ics=n_ics, width=width, steps=steps, window=window, horizon=horizon, seed=seed
    )
    pred = predict_macro(model, X, rb, device=device)
    mae = np.abs(pred - y)
    return {
        "rule": int(rule),
        "density_mae": float(mae.mean()),
        "density_final_mae": float(mae[:, -1].mean()),
        "density_curve_error": mae.mean(axis=0).tolist(),
        "horizon_mae": float(np.mean(mae)),
        "n_windows": int(len(X)),
    }


__all__ = [
    "MacroGRU",
    "build_macro_dataset",
    "evaluate_rule_macro",
    "persistence_baseline",
    "predict_macro",
    "train_macro_gru",
]
