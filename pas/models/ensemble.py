"""Ensemble surrogates and disagreement-based uncertainty.

A single neural network can be confidently wrong.  For adaptive-fidelity
scheduling we need an uncertainty signal that is at least sensitive to states
the ensemble has not learned to agree on.  Disagreement is not a guarantee of
correctness, but it is a useful trigger for spending an exact oracle call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..ca.life import LifeRule
from ..models.local import (
    LocalMLP,
    eca_transition_data,
    entropy_of_probs,
    life_transition_data,
    predict_proba_1d,
    predict_proba_2d,
    train_local_surrogate,
)
from ..utils import get_device


@dataclass
class EnsembleRollout:
    states: np.ndarray
    mean_probs: np.ndarray
    std_probs: np.ndarray
    entropy: np.ndarray
    disagreement: np.ndarray


def train_ensemble_eca(
    rule: int,
    n_models: int = 3,
    n_train_ics: int = 24,
    width: int = 96,
    train_steps: int = 20,
    hidden: int = 64,
    depth: int = 2,
    epochs: int = 100,
    batch_size: int = 4096,
    lr: float = 5e-3,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
    holdout_patterns: set[int] | None = None,
) -> tuple[list[LocalMLP], list[dict[str, object]]]:
    """Train an ensemble on independently sampled trajectories of one rule."""
    device = device or get_device()
    models: list[LocalMLP] = []
    metadata: list[dict[str, object]] = []
    for member in range(n_models):
        member_seed = seed + member * 7_919
        X, y = eca_transition_data(
            rule,
            n_ics=n_train_ics,
            width=width,
            steps=train_steps,
            seed=member_seed,
            holdout_patterns=holdout_patterns,
        )
        model, history = train_local_surrogate(
            X,
            y,
            hidden=hidden,
            depth=depth,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=member_seed,
            device=device,
            verbose=verbose,
        )
        models.append(model)
        metadata.append(
            {
                "member": member,
                "seed": member_seed,
                "train_seconds": float(history["seconds"][0]),
                "train_loss": float(history["loss"][-1]),
                "train_accuracy": float(history["accuracy"][-1]),
                "n_train": int(len(X)),
            }
        )
    return models, metadata


def train_ensemble_life(
    rule: LifeRule | str,
    n_models: int = 3,
    n_train_ics: int = 5,
    size: int = 40,
    train_steps: int = 10,
    hidden: int = 96,
    depth: int = 2,
    epochs: int = 60,
    batch_size: int = 8192,
    lr: float = 3e-3,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[list[LocalMLP], list[dict[str, object]]]:
    if isinstance(rule, str):
        rule = LifeRule.from_notation(rule)
    device = device or get_device()
    models: list[LocalMLP] = []
    metadata: list[dict[str, object]] = []
    for member in range(n_models):
        member_seed = seed + member * 7_919
        X, y = life_transition_data(
            rule,
            n_ics=n_train_ics,
            size=size,
            steps=train_steps,
            seed=member_seed,
        )
        model, history = train_local_surrogate(
            X,
            y,
            hidden=hidden,
            depth=depth,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=member_seed,
            device=device,
            verbose=verbose,
        )
        models.append(model)
        metadata.append(
            {
                "member": member,
                "seed": member_seed,
                "train_seconds": float(history["seconds"][0]),
                "train_loss": float(history["loss"][-1]),
                "train_accuracy": float(history["accuracy"][-1]),
                "n_train": int(len(X)),
            }
        )
    return models, metadata


def _stack_probs(probs: list[np.ndarray]) -> np.ndarray:
    return np.stack(probs, axis=0)


def ensemble_probs_1d(
    models: list[LocalMLP],
    state: np.ndarray | torch.Tensor,
    rule_bits: np.ndarray | None = None,
    boundary: str = "wrap",
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mean, std, and mean entropy for one 1-D state."""
    device = device or next(models[0].parameters()).device
    if isinstance(state, np.ndarray):
        x = torch.as_tensor(state, dtype=torch.float32, device=device)
    else:
        x = state.float().to(device)
    probs = []
    with torch.no_grad():
        for model in models:
            model.eval()
            probs.append(predict_proba_1d(model, x, rule_bits, boundary=boundary).cpu().numpy())
    stack = _stack_probs(probs)
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    entropy = entropy_of_probs(stack).mean(axis=0)
    return mean, std, entropy


def ensemble_probs_2d(
    models: list[LocalMLP],
    state: np.ndarray | torch.Tensor,
    rule_bits: np.ndarray | None = None,
    boundary: str = "wrap",
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = device or next(models[0].parameters()).device
    if isinstance(state, np.ndarray):
        x = torch.as_tensor(state, dtype=torch.float32, device=device)
    else:
        x = state.float().to(device)
    probs = []
    with torch.no_grad():
        for model in models:
            model.eval()
            probs.append(predict_proba_2d(model, x, rule_bits, boundary=boundary).cpu().numpy())
    stack = _stack_probs(probs)
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    entropy = entropy_of_probs(stack).mean(axis=0)
    return mean, std, entropy


def rollout_ensemble_1d(
    models: list[LocalMLP],
    state: np.ndarray,
    steps: int,
    rule_bits: np.ndarray | None = None,
    boundary: str = "wrap",
    device: torch.device | None = None,
) -> EnsembleRollout:
    device = device or next(models[0].parameters()).device
    current = torch.as_tensor(state, dtype=torch.float32, device=device)
    frames = [current.detach().cpu().numpy()]
    mean_frames: list[np.ndarray] = []
    std_frames: list[np.ndarray] = []
    entropy_frames: list[np.ndarray] = []
    disagreement_frames: list[np.ndarray] = []
    for _ in range(steps):
        mean, std, entropy = ensemble_probs_1d(
            models, current, rule_bits, boundary=boundary, device=device
        )
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
        current = (mean_t > 0.5).float()
        frames.append(current.detach().cpu().numpy())
        mean_frames.append(mean)
        std_frames.append(std)
        entropy_frames.append(entropy)
        disagreement_frames.append((std > 0.15).astype(np.float32))
    return EnsembleRollout(
        states=np.stack(frames, axis=0).astype(np.uint8),
        mean_probs=np.stack(mean_frames, axis=0),
        std_probs=np.stack(std_frames, axis=0),
        entropy=np.stack(entropy_frames, axis=0),
        disagreement=np.stack(disagreement_frames, axis=0),
    )


def rollout_ensemble_2d(
    models: list[LocalMLP],
    state: np.ndarray,
    steps: int,
    rule_bits: np.ndarray | None = None,
    boundary: str = "wrap",
    device: torch.device | None = None,
) -> EnsembleRollout:
    device = device or next(models[0].parameters()).device
    current = torch.as_tensor(state, dtype=torch.float32, device=device)
    frames = [current.detach().cpu().numpy()]
    mean_frames: list[np.ndarray] = []
    std_frames: list[np.ndarray] = []
    entropy_frames: list[np.ndarray] = []
    disagreement_frames: list[np.ndarray] = []
    for _ in range(steps):
        mean, std, entropy = ensemble_probs_2d(
            models, current, rule_bits, boundary=boundary, device=device
        )
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
        current = (mean_t > 0.5).float()
        frames.append(current.detach().cpu().numpy())
        mean_frames.append(mean)
        std_frames.append(std)
        entropy_frames.append(entropy)
        disagreement_frames.append((std > 0.15).astype(np.float32))
    return EnsembleRollout(
        states=np.stack(frames, axis=0).astype(np.uint8),
        mean_probs=np.stack(mean_frames, axis=0),
        std_probs=np.stack(std_frames, axis=0),
        entropy=np.stack(entropy_frames, axis=0),
        disagreement=np.stack(disagreement_frames, axis=0),
    )


__all__ = [
    "EnsembleRollout",
    "ensemble_probs_1d",
    "ensemble_probs_2d",
    "rollout_ensemble_1d",
    "rollout_ensemble_2d",
    "train_ensemble_eca",
    "train_ensemble_life",
]
