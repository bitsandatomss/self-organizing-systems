"""Metrics for exact and surrogate CA trajectories.

The metrics deliberately separate three questions that are often conflated:

1. Can the model reproduce the next microscopic state?
2. How long can it be rolled forward before microscopic errors dominate?
3. Can it still predict macroscopic observables when (2) fails?

The last question is the one that makes surrogates scientifically interesting.
"""

from __future__ import annotations

import zlib
from typing import Iterable, Sequence

import numpy as np

from .elementary import random_state, rollout as eca_rollout
from .life import LifeRule, life_rollout


def density(state: np.ndarray) -> float:
    state = np.asarray(state)
    return float(np.mean(state > 0))


def hamming_fraction(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean(a != b))


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return int(np.count_nonzero(a != b))


def binary_entropy(state: np.ndarray) -> float:
    p = float(np.mean(np.asarray(state) > 0))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def _block_entropy_1d(state: np.ndarray, block: int = 2) -> float:
    state = np.asarray(state, dtype=np.int64).ravel()
    if state.size < block:
        return 0.0
    n_states = 2**block
    values = np.zeros(state.size - block + 1, dtype=np.int64)
    for offset in range(block):
        values = (values << 1) | state[offset : offset + values.size]
    counts = np.bincount(values, minlength=n_states).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    entropy = float(-np.sum(probs * np.log2(probs)))
    return entropy / float(block)


def macro_features_1d(state: np.ndarray) -> np.ndarray:
    """Observable coarse features of a 1-D binary state.

    These are intentionally cheap: density, spatial disorder, block entropies,
    and run structure.  A behavioural surrogate may use them even when it never
    reconstructs the microscopic configuration.
    """
    state = np.asarray(state, dtype=np.uint8).ravel()
    if state.size == 0:
        return np.zeros(6, dtype=np.float32)
    transitions = float(np.mean(state != np.roll(state, -1))) if state.size > 1 else 0.0
    runs = int(np.count_nonzero(state != np.roll(state, -1))) if state.size > 1 else 0
    return np.array(
        [
            density(state),
            transitions,
            _block_entropy_1d(state, 2),
            _block_entropy_1d(state, 3),
            runs / max(1, state.size),
            binary_entropy(state),
        ],
        dtype=np.float32,
    )


MACRO_FEATURE_NAMES: tuple[str, ...] = (
    "density",
    "transition_rate",
    "block2_entropy",
    "block3_entropy",
    "run_rate",
    "binary_entropy",
)


def trajectory_macro_features(trajectory: np.ndarray) -> np.ndarray:
    return np.stack([macro_features_1d(frame) for frame in trajectory], axis=0)


def compressibility(trajectory: np.ndarray, level: int = 9) -> float:
    """1 - (compressed size / packed raw size) for a spatiotemporal pattern.

    Values near 1 mean highly compressible/regular; values near 0 mean
    incompressible.  Small negative values are possible because of container
    overhead.
    """
    raw = np.packbits(np.asarray(trajectory, dtype=np.uint8).ravel()).tobytes()
    if not raw:
        return 0.0
    compressed = zlib.compress(raw, level)
    return float(1.0 - len(compressed) / len(raw))


def compressibility_ratio(trajectory: np.ndarray, level: int = 9) -> float:
    raw = np.packbits(np.asarray(trajectory, dtype=np.uint8).ravel()).tobytes()
    if not raw:
        return 0.0
    return float(len(zlib.compress(raw, level)) / len(raw))


def estimate_period(trajectory: np.ndarray, max_period: int = 64) -> int | None:
    """Period of the final state if it repeats within ``max_period`` steps."""
    traj = np.asarray(trajectory, dtype=np.uint8)
    if len(traj) < 2:
        return None
    final = traj[-1].tobytes()
    for lag in range(1, min(max_period, len(traj) - 1) + 1):
        if traj[-1 - lag].tobytes() == final:
            return lag
    return None


def _damage_slope(curve: np.ndarray) -> float:
    """Linear rate at which a perturbation occupies the lattice.

    ECA damage typically spreads as a front at finite speed, so a linear slope
    is a better sensitivity measure than an exponential fit to the fraction of
    differing cells.  The slope is computed before saturation.
    """
    curve = np.asarray(curve, dtype=np.float64)
    if curve.size < 3:
        return 0.0
    usable = np.where(curve < 0.4)[0]
    usable = usable[usable > 0]
    if usable.size < 2:
        return 0.0
    t = usable.astype(np.float64)
    y = curve[usable]
    slope, _ = np.polyfit(t, y, 1)
    return float(slope)


def _damage_log_slope(curve: np.ndarray) -> float:
    """Log-growth slope during the pre-saturation phase (diagnostic only)."""
    curve = np.asarray(curve, dtype=np.float64)
    if curve.size < 3:
        return 0.0
    usable = np.where((curve > 1e-9) & (curve < 0.4))[0]
    usable = usable[usable > 0]
    if usable.size < 2:
        return 0.0
    t = usable.astype(np.float64)
    y = np.log(curve[usable] + 1e-12)
    slope, _ = np.polyfit(t, y, 1)
    return float(slope)


def damage_spreading_eca(
    rule: int,
    width: int = 128,
    steps: int = 64,
    trials: int = 8,
    seed: int = 0,
    boundary: str = "wrap",
    density: float = 0.5,
) -> dict[str, object]:
    """Measure how a one-cell perturbation spreads in an ECA.

    This is a finite-time, finite-size proxy for a Lyapunov exponent.  It is not
    a proof of chaoticity, but it is a useful empirical sensitivity measure.
    """
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(trials):
        base = random_state(width, density=density, rng=rng)
        damaged = base.copy()
        pos = int(rng.integers(0, width))
        damaged[pos] ^= 1
        a = eca_rollout(base, rule, steps, boundary=boundary, keep_initial=True)
        b = eca_rollout(damaged, rule, steps, boundary=boundary, keep_initial=True)
        curves.append(np.mean(a != b, axis=1))
    curve = np.mean(np.stack(curves, axis=0), axis=0)
    slope = _damage_slope(curve)
    grow = curve > 1e-9
    return {
        "curve": curve.tolist(),
        "slope": slope,
        "log_slope": _damage_log_slope(curve),
        "max": float(curve.max()),
        "final": float(curve[-1]),
        "first_growth_step": int(np.argmax(grow)) if grow.any() else None,
        "saturation_step": int(np.argmax(curve >= 0.4)) if np.any(curve >= 0.4) else None,
    }


def damage_spreading_life(
    rule: LifeRule | str,
    size: int = 64,
    steps: int = 48,
    trials: int = 4,
    seed: int = 0,
    boundary: str = "wrap",
    density: float = 0.3,
) -> dict[str, object]:
    from .life import random_soup

    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(trials):
        base = random_soup(size, size, density=density, rng=rng)
        damaged = base.copy()
        damaged[int(rng.integers(0, size)), int(rng.integers(0, size))] ^= 1
        a = life_rollout(base, rule, steps, boundary=boundary, keep_initial=True)
        b = life_rollout(damaged, rule, steps, boundary=boundary, keep_initial=True)
        curves.append(np.mean((a != b).reshape(len(a), -1), axis=1))
    curve = np.mean(np.stack(curves, axis=0), axis=0)
    return {
        "curve": curve.tolist(),
        "slope": _damage_slope(curve),
        "log_slope": _damage_log_slope(curve),
        "max": float(curve.max()),
        "final": float(curve[-1]),
    }


def prediction_horizon(errors: Sequence[float], threshold: float) -> int:
    """First time index at which error exceeds threshold, else len(errors)-1."""
    arr = np.asarray(errors, dtype=np.float64)
    hits = np.where(arr > threshold)[0]
    return int(hits[0]) if hits.size else int(len(arr) - 1)


def trajectory_metrics(
    predicted: np.ndarray,
    exact: np.ndarray,
    thresholds: Iterable[float] = (0.01, 0.05, 0.1),
) -> dict[str, object]:
    """Compare a predicted trajectory against the exact reference trajectory.

    Both arrays have shape (time, ...).  Time 0 is assumed to be the same
    initial condition, so error curves are reported from t=0 onward.
    """
    predicted = np.asarray(predicted, dtype=np.uint8)
    exact = np.asarray(exact, dtype=np.uint8)
    if predicted.shape != exact.shape:
        raise ValueError(f"trajectory shape mismatch: {predicted.shape} vs {exact.shape}")
    if predicted.ndim < 2:
        raise ValueError("trajectories must have a leading time axis and at least one spatial axis")

    flat_pred = predicted.reshape(len(predicted), -1)
    flat_exact = exact.reshape(len(exact), -1)
    errors = np.mean(flat_pred != flat_exact, axis=1)

    pred_density = np.mean(flat_pred, axis=1)
    exact_density = np.mean(flat_exact, axis=1)
    density_error = np.abs(pred_density - exact_density)

    pred_entropy = np.array([binary_entropy(frame) for frame in predicted])
    exact_entropy = np.array([binary_entropy(frame) for frame in exact])

    out: dict[str, object] = {
        "error_curve": errors.tolist(),
        "density_pred": pred_density.tolist(),
        "density_exact": exact_density.tolist(),
        "density_error_curve": density_error.tolist(),
        "entropy_error_curve": np.abs(pred_entropy - exact_entropy).tolist(),
        "final_error": float(errors[-1]),
        "mean_error": float(errors.mean()),
        "max_error": float(errors.max()),
        "density_mae": float(density_error.mean()),
        "density_final_error": float(density_error[-1]),
        "entropy_mae": float(np.mean(np.abs(pred_entropy - exact_entropy))),
        "density_corr": _corr(pred_density, exact_density),
        "error_auc": float(np.sum((errors[1:] + errors[:-1]) * 0.5) / max(1, len(errors) - 1)),
    }
    for threshold in thresholds:
        key = f"horizon_{threshold:g}".replace(".", "p")
        out[key] = prediction_horizon(errors, threshold)
        out[f"{key}_fraction"] = out[key] / max(1, len(errors) - 1)
    return out


def trajectory_metrics_macro(
    predicted_density: np.ndarray, exact_density: np.ndarray, threshold: float = 0.05
) -> dict[str, float]:
    predicted_density = np.asarray(predicted_density, dtype=np.float64).ravel()
    exact_density = np.asarray(exact_density, dtype=np.float64).ravel()
    errors = np.abs(predicted_density - exact_density)
    return {
        "density_mae": float(errors.mean()),
        "density_final_error": float(errors[-1]),
        "density_corr": _corr(predicted_density, exact_density),
        "density_horizon": float(prediction_horizon(errors, threshold)),
        "density_error_curve": errors.tolist(),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 1.0 if np.allclose(a, b) else float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def classify_regime(
    entropy: float,
    compressibility_value: float,
    damage_slope: float,
    damage_max: float,
    period: int | None,
) -> str:
    """A crude, reproducible behavioural label derived from measurements.

    This is not intended to replace Wolfram's classification.  It is a
    quantitative cross-check that can be computed for any trajectory.
    """
    if damage_max < 1e-6 and entropy < 1e-6:
        return "fixed"
    if damage_max < 1e-3:
        return "fixed"
    if damage_slope < 0.0005 and (period is not None and period <= 8):
        return "periodic"
    if damage_slope > 0.0015 and compressibility_value < 0.55:
        return "chaotic"
    return "complex"


__all__ = [
    "MACRO_FEATURE_NAMES",
    "binary_entropy",
    "classify_regime",
    "compressibility",
    "compressibility_ratio",
    "damage_spreading_eca",
    "damage_spreading_life",
    "density",
    "estimate_period",
    "hamming_distance",
    "hamming_fraction",
    "macro_features_1d",
    "prediction_horizon",
    "trajectory_macro_features",
    "trajectory_metrics",
    "trajectory_metrics_macro",
]
