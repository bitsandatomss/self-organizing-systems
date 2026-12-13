"""Periodic collective dynamics and comparable phase observables."""

from dataclasses import dataclass

import numpy as np

from .life import LifeRule, neighbor_count


@dataclass(frozen=True)
class Regime:
    family: str
    name: str
    parameter: str | float | tuple[int, int]


REGIMES = (
    Regime("life", "Conway", "B3/S23"),
    Regime("life", "HighLife", "B36/S23"),
    Regime("life", "Seeds", "B2/S"),
    Regime("cyclic", "4 states", (4, 2)),
    Regime("cyclic", "8 states", (8, 1)),
    Regime("cyclic", "12 states", (12, 1)),
    Regime("oscillators", "weak", 0.4),
    Regime("oscillators", "medium", 1.5),
    Regime("oscillators", "strong", 4.0),
    Regime("flock", "low noise", 0.3),
    Regime("flock", "medium noise", 2.0),
    Regime("flock", "high noise", 4.5),
)
FAMILIES = tuple(dict.fromkeys(r.family for r in REGIMES))


def neighbors(z):
    for axis in (-1, -2):
        for offset in (-1, 1):
            yield np.roll(z, offset, axis=axis)


def cyclic_step(grid, states, threshold):
    target = (grid + 1) % states
    votes = np.zeros_like(grid)
    for dx in (-1, 0, 1):
        row = np.roll(grid, dx, axis=-1)
        for dy in (-1, 0, 1):
            if dx or dy:
                votes += np.roll(row, dy, axis=-2) == target
    return np.where(votes >= threshold, target, grid)


def oscillator_step(z, omega, coupling, dt=0.2):
    field = sum(neighbors(z)) / 4
    return z * np.exp(1j * dt * (omega + coupling * (field * z.conj()).imag))


def contacts(pos, box):
    """Radius-one metric neighbors on the torus, including self."""
    distance = np.abs(pos[:, :, None] - pos[:, None, :])
    distance = np.minimum(distance, box - distance)
    return (distance[..., 0] ** 2 + distance[..., 1] ** 2) <= 1.0


def flock_step(pos, z, links, box, noise):
    field = np.einsum("bij,bj->bi", links, z)
    heading = np.where(np.abs(field) < 1e-12, np.angle(z), np.angle(field))
    new = np.exp(1j * (heading + noise))
    return (pos + 0.25 * np.stack((new.real, new.imag), axis=-1)) % box, new


def observe(z, previous, links=None):
    """Global order, local alignment and temporal alignment per realization."""
    axes = tuple(range(1, z.ndim))
    order = np.abs(z.mean(axis=axes))
    if links is None:
        local = ((sum(neighbors(z)) / 4) * z.conj()).real.mean(axis=axes)
    else:
        count = links.sum(axis=-1) - 1
        field = np.einsum("bij,bj->bi", links, z) - z
        local = ((field * z.conj()).real / np.maximum(1, count)).mean(axis=axes)
    temporal = (z * previous.conj()).real.mean(axis=axes)
    return np.stack((order, local, temporal), axis=-1).clip(-1, 1)


def trajectories(regime, n, side, frames, rng):
    """Return (realization, time, feature). Keep only current microscopic state."""
    family, p = regime.family, regime.parameter
    shape = (n, side, side)
    if family == "life":
        table = LifeRule.from_notation(p).bits().astype(np.uint8)
        grid = (rng.random(shape) < 0.35).astype(np.uint8)
        z = 2.0 * grid - 1
    elif family == "cyclic":
        grid = rng.integers(p[0], size=shape)
        roots = np.exp(2j * np.pi * np.arange(p[0]) / p[0])
        z = roots[grid]
    elif family == "oscillators":
        omega = rng.normal(0, 0.25, shape)
        z = np.exp(2j * np.pi * rng.random(shape))
    elif family == "flock":
        box = side / 2
        pos = rng.uniform(0, box, (n, side**2, 2))
        z = np.exp(2j * np.pi * rng.random((n, side**2)))
    else:
        raise ValueError(f"Unknown family {family}")
    previous = z
    history = []
    for t in range(frames):
        links = contacts(pos, box) if family == "flock" else None
        history.append(observe(z, previous, links))
        if t + 1 == frames:
            break
        previous = z
        if family == "life":
            grid = table[neighbor_count(grid) + 9 * grid]
            z = 2.0 * grid - 1
        elif family == "cyclic":
            grid = cyclic_step(grid, *p)
            z = roots[grid]
        elif family == "oscillators":
            z = oscillator_step(z, omega, p)
        else:
            pos, z = flock_step(pos, z, links, box, rng.uniform(-p / 2, p / 2, z.shape))
    return np.stack(history, axis=1)
