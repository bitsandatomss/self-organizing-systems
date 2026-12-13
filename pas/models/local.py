"""Local neural surrogates for cellular automata.

The core inductive bias is the same as a cellular automaton: a cell's next
state depends only on a small neighbourhood (and, for a rule-conditioned model,
on a description of the rule).  This makes the surrogate a *learned local
dynamics* rather than a generic sequence model.

Two architectures are provided:

``LocalMLP``
    A generic MLP over the neighbourhood, optionally concatenated with rule
    bits.  This is the flexible baseline.

``FactorizedRuleModel``
    A bilinear model that explicitly learns how each rule bit selects a
    neighbourhood pattern.  For ECA this architecture can represent the exact
    rule table and is a useful test of whether the right inductive bias helps
    cross-rule generalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ca.elementary import random_states, rollout as eca_rollout, rule_bits as eca_rule_bits
from ..ca.life import LifeRule, life_rollout, random_soups
from ..utils import get_device, set_seed, timer


class LocalMLP(nn.Module):
    """A small MLP applied independently to every cell's neighbourhood."""

    def __init__(
        self,
        in_dim: int,
        hidden: int = 64,
        depth: int = 2,
        out_dim: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        layers: list[nn.Module] = []
        last = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(last, hidden))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = hidden
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)
        self.in_dim = in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FactorizedRuleModel(nn.Module):
    """Bilinear interaction between rule bits and neighbourhood one-hot codes.

    For ECA the exact rule is ``output = rule_bit[neighbourhood]``.  This model
    learns an 8x8 coefficient matrix ``W`` such that

        logit(neighbourhood, rule) = sum_{i,j} rule_i W[i, j] onehot(neigh)_j + b.

    The identity matrix is an exact solution, so the architecture can express
    every ECA rule.  Whether it *generalizes* to held-out rules depends on the
    training coverage of (rule bit, neighbourhood) combinations.
    """

    factorized = True

    def __init__(self, n_neigh_bits: int = 3, n_rule_bits: int = 8) -> None:
        super().__init__()
        self.n_neigh_bits = n_neigh_bits
        self.n_rule_bits = n_rule_bits
        self.weight = nn.Parameter(torch.zeros(n_rule_bits, 2**n_neigh_bits))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, neigh: torch.Tensor, rule: torch.Tensor) -> torch.Tensor:
        if neigh.ndim != 2 or rule.ndim != 2:
            raise ValueError("expected neigh [N, k] and rule [N, r]")
        if neigh.shape[1] != self.n_neigh_bits or rule.shape[1] != self.n_rule_bits:
            raise ValueError("neighbourhood or rule dimension does not match the model")
        indices = torch.zeros(neigh.shape[0], dtype=torch.long, device=neigh.device)
        for i in range(self.n_neigh_bits):
            indices = indices * 2 + (neigh[:, i] > 0.5).long()
        one_hot = F.one_hot(indices, num_classes=2**self.n_neigh_bits).float()
        logits = torch.einsum("bi,ij,bj->b", rule.float(), self.weight, one_hot)
        return logits.unsqueeze(-1) + self.bias


@dataclass
class Rollout:
    """A surrogate rollout with optional per-cell probabilities."""

    states: np.ndarray
    probs: np.ndarray | None = None

    @property
    def final(self) -> np.ndarray:
        return self.states[-1]


def _effective_boundary(boundary: str) -> str:
    if boundary in ("wrap", "fixed", "zero"):
        return boundary
    raise ValueError("boundary must be 'wrap', 'fixed', or 'zero'")


def _pad_1d(x: torch.Tensor, radius: int, boundary: str) -> torch.Tensor:
    if boundary == "wrap":
        return F.pad(x.unsqueeze(1), (radius, radius), mode="circular").squeeze(1)
    return F.pad(x.unsqueeze(1), (radius, radius), mode="constant", value=0.0).squeeze(1)


def neighborhoods_1d(
    states: torch.Tensor, radius: int = 1, boundary: str = "wrap"
) -> torch.Tensor:
    """Extract [B, L, 2r+1] neighbourhoods from [B, L] states."""
    boundary = _effective_boundary(boundary)
    if states.ndim == 1:
        states = states.unsqueeze(0)
    padded = _pad_1d(states.float(), radius, boundary)
    return padded.unfold(-1, 2 * radius + 1, 1)


def neighborhoods_2d(
    states: torch.Tensor, radius: int = 1, boundary: str = "wrap"
) -> torch.Tensor:
    """Extract [B, H, W, (2r+1)^2] neighbourhoods from [B, H, W] states."""
    boundary = _effective_boundary(boundary)
    if states.ndim == 2:
        states = states.unsqueeze(0)
    x = states.float().unsqueeze(1)
    if boundary == "wrap":
        x = F.pad(x, (radius, radius, radius, radius), mode="circular")
    else:
        x = F.pad(x, (radius, radius, radius, radius), mode="constant", value=0.0)
    k = 2 * radius + 1
    patches = F.unfold(x, kernel_size=k, stride=1)
    b, _, n = patches.shape
    h = w = int(round(n**0.5))
    return patches.transpose(1, 2).reshape(b, h, w, k * k)


def np_neighborhoods_1d(states: np.ndarray, radius: int = 1) -> np.ndarray:
    """NumPy analogue of :func:`neighborhoods_1d`, used for dataset creation."""
    states = np.asarray(states, dtype=np.float32)
    if states.ndim == 1:
        states = states[None, :]
    padded = np.pad(states, ((0, 0), (radius, radius)), mode="wrap")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=-1)
    return windows.astype(np.float32)


def np_neighborhoods_2d(states: np.ndarray, radius: int = 1) -> np.ndarray:
    """NumPy analogue of :func:`neighborhoods_2d` for [B, H, W] states."""
    states = np.asarray(states, dtype=np.float32)
    if states.ndim == 2:
        states = states[None, ...]
    padded = np.pad(states, ((0, 0), (radius, radius), (radius, radius)), mode="wrap")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (2 * radius + 1, 2 * radius + 1), axis=(-2, -1)
    )
    return windows.reshape(states.shape[0], states.shape[1], states.shape[2], -1).astype(
        np.float32
    )


def _forward_cells(
    model: nn.Module, neigh: torch.Tensor, rule: torch.Tensor | None
) -> torch.Tensor:
    if getattr(model, "factorized", False):
        if rule is None:
            raise ValueError("a factorized model requires rule bits")
        return model(neigh, rule)
    if rule is not None:
        neigh = torch.cat([neigh, rule], dim=-1)
    return model(neigh)


def predict_proba_1d(
    model: nn.Module,
    states: torch.Tensor,
    rule_bits: torch.Tensor | None = None,
    boundary: str = "wrap",
) -> torch.Tensor:
    if states.ndim == 1:
        states = states.unsqueeze(0)
    neigh = neighborhoods_1d(states.float(), radius=1, boundary=boundary)
    b, length, k = neigh.shape
    flat = neigh.reshape(b * length, k)
    rule = None
    if rule_bits is not None:
        rb = rule_bits.float().to(states.device).reshape(1, -1).expand(b, -1)
        rule = rb.unsqueeze(1).expand(b, length, -1).reshape(b * length, -1)
    logits = _forward_cells(model, flat, rule)
    probs = torch.sigmoid(logits).reshape(b, length)
    return probs


def predict_proba_2d(
    model: nn.Module,
    states: torch.Tensor,
    rule_bits: torch.Tensor | None = None,
    boundary: str = "wrap",
) -> torch.Tensor:
    if states.ndim == 2:
        states = states.unsqueeze(0)
    neigh = neighborhoods_2d(states.float(), radius=1, boundary=boundary)
    b, h, w, k = neigh.shape
    flat = neigh.reshape(b * h * w, k)
    rule = None
    if rule_bits is not None:
        rb = rule_bits.float().to(states.device).reshape(1, -1).expand(b, -1)
        rule = rb.unsqueeze(1).expand(b, h * w, -1).reshape(b * h * w, -1)
    logits = _forward_cells(model, flat, rule)
    return torch.sigmoid(logits).reshape(b, h, w)


def rollout_surrogate_1d(
    model: nn.Module,
    states: np.ndarray | torch.Tensor,
    steps: int,
    rule_bits: np.ndarray | torch.Tensor | None = None,
    boundary: str = "wrap",
    device: torch.device | None = None,
    return_probs: bool = False,
) -> Rollout:
    """Roll a 1-D local surrogate forward deterministically (threshold 0.5)."""
    device = device or next(model.parameters()).device
    model.eval()
    if isinstance(states, np.ndarray):
        state = torch.as_tensor(states, dtype=torch.float32, device=device)
    else:
        state = states.float().to(device)
    if state.ndim == 1:
        state = state.unsqueeze(0)
    rule = None
    if rule_bits is not None:
        rule = torch.as_tensor(rule_bits, dtype=torch.float32, device=device)
    frames = [state.detach().cpu().numpy()]
    probs_frames: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(steps):
            probs = predict_proba_1d(model, state, rule, boundary=boundary)
            state = (probs > 0.5).float()
            frames.append(state.detach().cpu().numpy())
            if return_probs:
                probs_frames.append(probs.detach().cpu().numpy())
    return Rollout(
        states=np.stack(frames, axis=0).astype(np.uint8),
        probs=np.stack(probs_frames, axis=0) if return_probs else None,
    )


def rollout_surrogate_2d(
    model: nn.Module,
    states: np.ndarray | torch.Tensor,
    steps: int,
    rule_bits: np.ndarray | torch.Tensor | None = None,
    boundary: str = "wrap",
    device: torch.device | None = None,
    return_probs: bool = False,
) -> Rollout:
    """Roll a 2-D local surrogate forward deterministically (threshold 0.5)."""
    device = device or next(model.parameters()).device
    model.eval()
    if isinstance(states, np.ndarray):
        state = torch.as_tensor(states, dtype=torch.float32, device=device)
    else:
        state = states.float().to(device)
    if state.ndim == 2:
        state = state.unsqueeze(0)
    rule = None
    if rule_bits is not None:
        rule = torch.as_tensor(rule_bits, dtype=torch.float32, device=device)
    frames = [state.detach().cpu().numpy()]
    probs_frames: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(steps):
            probs = predict_proba_2d(model, state, rule, boundary=boundary)
            state = (probs > 0.5).float()
            frames.append(state.detach().cpu().numpy())
            if return_probs:
                probs_frames.append(probs.detach().cpu().numpy())
    return Rollout(
        states=np.stack(frames, axis=0).astype(np.uint8),
        probs=np.stack(probs_frames, axis=0) if return_probs else None,
    )


def entropy_of_probs(probs: np.ndarray | torch.Tensor, eps: float = 1e-7) -> np.ndarray:
    """Per-cell binary entropy in bits, shape preserved."""
    if isinstance(probs, torch.Tensor):
        p = probs.clamp(eps, 1 - eps)
        return (-(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))).cpu().numpy()
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def train_local_surrogate(
    X: np.ndarray,
    y: np.ndarray,
    hidden: int = 64,
    depth: int = 2,
    epochs: int = 40,
    batch_size: int = 4096,
    lr: float = 5e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
    early_stop_acc: float = 0.999,
    patience: int = 5,
) -> tuple[LocalMLP, dict[str, object]]:
    """Train a local MLP on (neighbourhood, next-state) pairs."""
    set_seed(seed)
    device = device or get_device()
    X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device).reshape(-1)
    model = LocalMLP(in_dim=X_t.shape[1], hidden=hidden, depth=depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    n = X_t.shape[0]
    history: dict[str, list[float]] = {"loss": [], "accuracy": []}
    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    with timer() as t:
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            total_loss = 0.0
            total_correct = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_t[idx]
                yb = y_t[idx]
                logits = model(xb).reshape(-1)
                loss = loss_fn(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += float(loss.detach()) * len(idx)
                total_correct += int(((logits > 0).float() == yb).sum())
            epoch_loss = total_loss / n
            epoch_acc = total_correct / n
            history["loss"].append(epoch_loss)
            history["accuracy"].append(epoch_acc)
            if epoch_acc > best_acc + 1e-9:
                best_acc = epoch_acc
                stale = 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"  epoch {epoch + 1:4d} loss={epoch_loss:.5f} acc={epoch_acc:.4f}")
            if best_acc >= early_stop_acc and stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    history["seconds"] = [t["seconds"]]
    history["n_samples"] = [n]
    return model, history


def train_factorized_eca(
    neigh: np.ndarray,
    rule_bits: np.ndarray,
    y: np.ndarray,
    epochs: int = 40,
    batch_size: int = 8192,
    lr: float = 5e-2,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[FactorizedRuleModel, dict[str, object]]:
    """Train the bilinear rule-factorized model on ECA examples."""
    set_seed(seed)
    device = device or get_device()
    x_t = torch.as_tensor(neigh, dtype=torch.float32, device=device)
    r_t = torch.as_tensor(rule_bits, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device).reshape(-1)
    model = FactorizedRuleModel(n_neigh_bits=x_t.shape[1], n_rule_bits=r_t.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    n = x_t.shape[0]
    history: dict[str, list[float]] = {"loss": [], "accuracy": []}
    with timer() as t:
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            total_loss = 0.0
            total_correct = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                logits = model(x_t[idx], r_t[idx]).reshape(-1)
                loss = loss_fn(logits, y_t[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += float(loss.detach()) * len(idx)
                total_correct += int(((logits > 0).float() == y_t[idx]).sum())
            epoch_loss = total_loss / n
            epoch_acc = total_correct / n
            history["loss"].append(epoch_loss)
            history["accuracy"].append(epoch_acc)
            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"  epoch {epoch + 1:4d} loss={epoch_loss:.5f} acc={epoch_acc:.4f}")
    model.eval()
    history["seconds"] = [t["seconds"]]
    history["n_samples"] = [n]
    return model, history


@torch.no_grad()
def predict_accuracy(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    rule_bits: np.ndarray | None = None,
    batch_size: int = 8192,
    device: torch.device | None = None,
) -> float:
    device = device or next(model.parameters()).device
    model.eval()
    x_t = torch.as_tensor(X, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device).reshape(-1)
    r_t = None
    if rule_bits is not None:
        r_t = torch.as_tensor(rule_bits, dtype=torch.float32, device=device)
    correct = 0
    for start in range(0, x_t.shape[0], batch_size):
        sl = slice(start, start + batch_size)
        rule = r_t[sl] if r_t is not None else None
        logits = _forward_cells(model, x_t[sl], rule).reshape(-1)
        correct += int(((logits > 0).float() == y_t[sl]).sum())
    return correct / max(1, x_t.shape[0])


def eca_transition_data(
    rule: int,
    n_ics: int = 32,
    width: int = 96,
    steps: int = 24,
    seed: int = 0,
    density: float = 0.5,
    boundary: str = "wrap",
    include_rule: bool = False,
    holdout_patterns: Iterable[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (neighbourhood, next-state) pairs from exact ECA trajectories.

    Examples are collected across time and across independently sampled initial
    conditions, so the test set can measure generalization to unseen states
    rather than memorization of one trajectory.
    """
    rng = np.random.default_rng(seed)
    initial = random_states(n_ics, width, density=density, rng=rng)
    traj = eca_rollout(initial, rule, steps, boundary=boundary, keep_initial=True)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for t in range(steps):
        neigh = np_neighborhoods_1d(traj[t])
        xs.append(neigh.reshape(-1, neigh.shape[-1]))
        ys.append(traj[t + 1].reshape(-1))
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    if holdout_patterns:
        held = {int(p) for p in holdout_patterns}
        keep = ~np.isin(neighborhood_pattern_index(X), list(held))
        X = X[keep]
        y = y[keep]
    if include_rule:
        rb = np.repeat(eca_rule_bits(rule)[None, :], X.shape[0], axis=0)
        X = np.concatenate([X, rb], axis=1)
    return X.astype(np.float32), y


def neighborhood_pattern_index(neigh: np.ndarray) -> np.ndarray:
    """Map 1-D three-cell neighbourhoods to their integer code 0..7."""
    neigh = np.asarray(neigh)
    if neigh.ndim != 2 or neigh.shape[1] != 3:
        raise ValueError("expected [N, 3] neighbourhoods")
    return (
        (neigh[:, 0] > 0.5).astype(np.int64) * 4
        + (neigh[:, 1] > 0.5).astype(np.int64) * 2
        + (neigh[:, 2] > 0.5).astype(np.int64)
    )


def pattern_coverage(neigh: np.ndarray) -> float:
    """Fraction of the 8 ECA neighbourhood patterns observed in a dataset."""
    return float(len(np.unique(neighborhood_pattern_index(neigh))) / 8.0)


def life_transition_data(
    rule: LifeRule | str,
    n_ics: int = 8,
    size: int = 48,
    steps: int = 12,
    seed: int = 0,
    density: float = 0.3,
    boundary: str = "wrap",
    include_rule: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3x3-neighbourhood transition examples from Life-like runs."""
    if isinstance(rule, str):
        rule = LifeRule.from_notation(rule)
    rng = np.random.default_rng(seed)
    initial = random_soups(n_ics, size, size, density=density, rng=rng)
    traj = life_rollout(initial, rule, steps, boundary=boundary, keep_initial=True)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for t in range(steps):
        neigh = np_neighborhoods_2d(traj[t])
        xs.append(neigh.reshape(-1, neigh.shape[-1]))
        ys.append(traj[t + 1].reshape(-1))
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    if include_rule:
        rb = np.repeat(rule.bits()[None, :], X.shape[0], axis=0)
        X = np.concatenate([X, rb], axis=1)
    return X.astype(np.float32), y


def train_eca_surrogate(
    rule: int,
    n_train_ics: int = 32,
    n_test_ics: int = 8,
    width: int = 96,
    train_steps: int = 24,
    seed: int = 0,
    hidden: int = 64,
    depth: int = 2,
    epochs: int = 40,
    batch_size: int = 4096,
    lr: float = 5e-3,
    device: torch.device | None = None,
    verbose: bool = False,
    holdout_patterns: Iterable[int] | None = None,
) -> tuple[LocalMLP, dict[str, object]]:
    """Convenience wrapper: generate data, train, and measure one-step accuracy."""
    X_train, y_train = eca_transition_data(
        rule,
        n_ics=n_train_ics,
        width=width,
        steps=train_steps,
        seed=seed,
        holdout_patterns=holdout_patterns,
    )
    X_test, y_test = eca_transition_data(
        rule, n_ics=n_test_ics, width=width, steps=train_steps, seed=seed + 10_000
    )
    model, history = train_local_surrogate(
        X_train,
        y_train,
        hidden=hidden,
        depth=depth,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        device=device,
        verbose=verbose,
    )
    acc = predict_accuracy(model, X_test, y_test, device=device)
    metadata = {
        "rule": int(rule),
        "one_step_accuracy": float(acc),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_seconds": float(history["seconds"][0]),
        "train_loss": float(history["loss"][-1]),
        "train_accuracy": float(history["accuracy"][-1]),
        "epochs": int(epochs),
        "hidden": int(hidden),
        "depth": int(depth),
        "pattern_coverage": pattern_coverage(X_train),
        "holdout_patterns": sorted(int(p) for p in holdout_patterns)
        if holdout_patterns
        else [],
    }
    return model, metadata


def train_life_surrogate(
    rule: LifeRule | str,
    n_train_ics: int = 6,
    n_test_ics: int = 2,
    size: int = 40,
    train_steps: int = 10,
    seed: int = 0,
    hidden: int = 96,
    depth: int = 2,
    epochs: int = 30,
    batch_size: int = 8192,
    lr: float = 3e-3,
    device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[LocalMLP, dict[str, object]]:
    if isinstance(rule, str):
        rule = LifeRule.from_notation(rule)
    X_train, y_train = life_transition_data(
        rule, n_ics=n_train_ics, size=size, steps=train_steps, seed=seed
    )
    X_test, y_test = life_transition_data(
        rule, n_ics=n_test_ics, size=size, steps=train_steps, seed=seed + 10_000
    )
    model, history = train_local_surrogate(
        X_train,
        y_train,
        hidden=hidden,
        depth=depth,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        device=device,
        verbose=verbose,
    )
    acc = predict_accuracy(model, X_test, y_test, device=device)
    metadata = {
        "rule": rule.notation,
        "one_step_accuracy": float(acc),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_seconds": float(history["seconds"][0]),
        "train_loss": float(history["loss"][-1]),
        "train_accuracy": float(history["accuracy"][-1]),
        "epochs": int(epochs),
        "hidden": int(hidden),
        "depth": int(depth),
    }
    return model, metadata


__all__ = [
    "FactorizedRuleModel",
    "LocalMLP",
    "Rollout",
    "eca_transition_data",
    "entropy_of_probs",
    "life_transition_data",
    "neighborhoods_1d",
    "neighborhoods_2d",
    "np_neighborhoods_1d",
    "np_neighborhoods_2d",
    "predict_accuracy",
    "predict_proba_1d",
    "predict_proba_2d",
    "rollout_surrogate_1d",
    "rollout_surrogate_2d",
    "train_eca_surrogate",
    "train_factorized_eca",
    "train_life_surrogate",
    "train_local_surrogate",
]
