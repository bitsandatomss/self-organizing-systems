"""Selective, simultaneous forecasts of ECA density from a fixed observation prefix."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..ca.elementary import random_states, rollout, rule_bits
from ..ca.metrics import trajectory_macro_features
from ..models.macro import MacroGRU, predict_macro, train_macro_gru
from ..utils import ensure_dir, get_device, save_json


@dataclass(frozen=True)
class ForecastConfig:
    rules: tuple[int, ...] = (18, 30, 45, 54, 73, 90, 110, 150, 184, 204)
    seed: int = 0
    width: int = 96
    window: int = 6
    horizon: int = 24
    train: int = 256
    tune: int = 128
    calibration: int = 256
    test: int = 256
    epochs: int = 60
    alpha: float = 0.1
    tolerance: float = 0.10
    shift: float = 0.15

    def __post_init__(self):
        if (
            not self.rules
            or len(set(self.rules)) != len(self.rules)
            or any(not 0 <= r <= 255 for r in self.rules)
        ):
            raise ValueError("Supply unique ECA rules in 0..255")
        if (
            self.window < 2
            or self.width < 3
            or min(self.train, self.tune, self.calibration, self.test, self.epochs, self.horizon)
            < 1
        ):
            raise ValueError(
                "Need width >= 3, window >= 2 and positive sample counts, epochs and horizon"
            )
        if not 0 < self.alpha < 1 or not 0 <= self.tolerance <= 1:
            raise ValueError("Require 0 < alpha < 1 and 0 <= tolerance <= 1")
        if not 0 <= self.shift <= 1 or self.shift == 0.5:
            raise ValueError("Shifted density must be in [0,1] and differ from .5")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be a uint32")


def radius(scores, alpha):
    """Finite-sample split conformal rank. Density errors are bounded by one."""
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return float(np.partition(scores, rank - 1)[rank - 1]) if rank <= len(scores) else 1.0


def features(prefix):
    x = np.stack([trajectory_macro_features(row) for row in prefix]).astype(float)
    # Keep density-conserving baselines exact even at zero tolerance.
    x[:, :, 0] = prefix.mean(axis=2)
    return x


def sample(c, rule, split):
    # Independent streams, stable even when other rules or split sizes change.
    n = [c.train, c.tune, c.calibration, c.test, c.test][split]
    rng = np.random.default_rng([c.seed, rule, split])
    initial = random_states(n, c.width, c.shift if split == 4 else 0.5, rng)
    frames = rollout(initial, rule, c.window - 1 + c.horizon).swapaxes(0, 1)
    return frames[:, : c.window], frames[:, c.window :]


def forecast(name, model, rule, x, mean):
    if name == "persist":
        return np.repeat(x[:, -1, :1].astype(float), model.horizon, axis=1)
    if name == "cycle2":
        return x[:, np.arange(model.horizon) % 2 - 2, 0].astype(float)
    if name == "climate":
        return np.tile(mean, (len(x), 1))
    if name != "gru":
        raise ValueError(name)
    bits = np.tile(rule_bits(rule), (len(x), 1))
    return predict_macro(model, x, bits).astype(float)


def candidates(model, rule, x, mean):
    return {k: forecast(k, model, rule, x, mean) for k in ("persist", "cycle2", "climate", "gru")}


def groups(x):
    # Last observed fraction of adjacent pairs with different values.
    return x[:, -1, 1]


def fit_gate(c, model, rule, mean):
    prefix, future = sample(c, rule, 1)
    x = features(prefix)
    predictions = candidates(model, rule, x, mean)
    y = future.mean(2)
    winner = min(predictions, key=lambda k: np.abs(predictions[k] - y).max(1).mean())
    cut = float(np.median(groups(x)))
    prefix, future = sample(c, rule, 2)
    x = features(prefix)
    pred = candidates(model, rule, x, mean)[winner]
    scores = np.abs(pred - future.mean(2)).max(1)
    bins = groups(x) > cut
    return dict(
        winner=winner,
        cut=cut,
        mean=mean.tolist(),
        counts=[int(sum(bins == i)) for i in range(2)],
        radii=[radius(scores[bins == i], c.alpha) for i in range(2)],
    )


class Forecaster:
    def __init__(self, config, model, gates):
        self.config, self.model, self.gates = config, model, gates

    @classmethod
    def load(cls, directory):
        import json

        path = Path(directory)
        meta = json.loads((path / "forecast.json").read_text(encoding="utf8"))
        c = ForecastConfig(**meta["config"])
        model = MacroGRU(horizon=c.horizon)
        model.load_state_dict(torch.load(path / "gru.pt", map_location="cpu", weights_only=True))
        return cls(c, model.eval(), {int(k): v for k, v in meta["gates"].items()})

    def predict(self, rule, prefix, tolerance=None):
        """Return density curves, raw radii and a mask of exact replay requests."""
        c = self.config
        tolerance = c.tolerance if tolerance is None else tolerance
        if not 0 <= tolerance <= 1:
            raise ValueError("Tolerance must be in [0,1]")
        prefix = np.asarray(prefix)
        if (
            prefix.ndim != 3
            or prefix.shape[1:] != (c.window, c.width)
            or not len(prefix)
            or not np.isin(prefix, [0, 1]).all()
        ):
            raise ValueError(f"Expected binary prefixes of shape (batch,{c.window},{c.width})")
        gate = self.gates[rule]
        x = features(prefix)
        q = np.take(gate["radii"], (groups(x) > gate["cut"]).astype(int))
        exact = q > tolerance
        out = np.empty((len(prefix), c.horizon))
        if exact.any():
            out[exact] = rollout(prefix[exact, -1], rule, c.horizon, keep_initial=False).mean(2).T
        if (~exact).any():
            out[~exact] = forecast(gate["winner"], self.model, rule, x[~exact], gate["mean"])
        return out, q, exact


def evaluate(engine, rule, split):
    c = engine.config
    prefix, future = sample(c, rule, split)
    y = future.mean(2)
    gate = engine.gates[rule]
    forecasts = candidates(engine.model, rule, features(prefix), gate["mean"])
    raw = forecasts[gate["winner"]]
    served, q, exact = engine.predict(rule, prefix)
    # Paired damage experiment, independent of prediction and calibration.
    twin = prefix[:, -1].copy()
    twin[:, c.width // 2] ^= 1
    damaged = rollout(twin, rule, c.horizon, keep_initial=False).swapaxes(0, 1)
    damage = (damaged != future).mean(2)
    err = np.abs(raw - y)
    rows = pd.DataFrame(
        dict(
            rule=rule,
            domain="matched" if split == 3 else "shifted",
            sample=np.arange(len(y)),
            model=gate["winner"],
            radius=q,
            exact=exact,
            covered=err.max(1) <= q,
            peak=err.max(1),
            raw_mae=err.mean(1),
            served_mae=np.abs(served - y).mean(1),
            violation=np.abs(served - y).max(1) > c.tolerance,
            damage=damage[:, -1],
            **{k: np.abs(v - y).mean(1) for k, v in forecasts.items()},
        )
    )
    curves = pd.DataFrame(
        dict(
            rule=rule,
            domain=rows.domain.iloc[0],
            lead=np.arange(1, c.horizon + 1),
            damage=damage.mean(0),
            raw_mae=err.mean(0),
            served_mae=np.abs(served - y).mean(0),
            **{k: np.abs(v - y).mean(0) for k, v in forecasts.items()},
        )
    )
    return rows, curves


def frontier(rows, c):
    """Replay fixed gates. One decision pays for either zero or all H future steps."""
    records = []
    for domain, group in rows.groupby("domain"):
        for tolerance in sorted({c.tolerance, *(i / 100 for i in range(101))}):
            accepted = group.radius <= tolerance
            misses = accepted & (group.peak > tolerance)
            records.append(
                dict(
                    domain=domain,
                    tolerance=tolerance,
                    paths=len(group),
                    accepted=int(accepted.sum()),
                    exact_steps=int((~accepted).sum()) * c.horizon,
                    skipped_fraction=accepted.mean(),
                    violation=misses.mean(),
                    accepted_violation=misses.sum() / accepted.sum() if accepted.any() else None,
                    served_mae=group.raw_mae.where(accepted, 0).mean(),
                )
            )
    return pd.DataFrame(records)


def run_forecast(c: ForecastConfig, directory, device=None):
    path = ensure_dir(directory)
    device = torch.device(device) if device else get_device()
    train, means = [], {}
    for rule in c.rules:
        prefix, future = sample(c, rule, 0)
        y = future.mean(2)
        means[rule] = y.mean(0)
        train.append((features(prefix), np.tile(rule_bits(rule), (c.train, 1)), y))
    model, history = train_macro_gru(
        *(np.concatenate(cols) for cols in zip(*train)), epochs=c.epochs, seed=c.seed, device=device
    )
    gates = {r: fit_gate(c, model, r, means[r]) for r in c.rules}
    engine = Forecaster(c, model, gates)
    rows, curves = [
        pd.concat(items, ignore_index=True)
        for items in zip(*(evaluate(engine, r, s) for r in c.rules for s in (3, 4)))
    ]
    summary = (
        rows.groupby(["domain", "rule", "model"])
        .mean(numeric_only=True)
        .drop(columns="sample")
        .reset_index()
    )
    for name, data in [
        ("trajectories", rows),
        ("horizons", curves),
        ("summary", summary),
        ("frontier", frontier(rows, c)),
    ]:
        data.to_csv(path / f"{name}.csv", index=False)
    torch.save(model.state_dict(), path / "gru.pt")
    save_json(
        path / "forecast.json",
        dict(
            config=asdict(c),
            gates=gates,
            history=history,
            device=str(device),
            torch=str(torch.__version__),
            numpy=np.__version__,
        ),
    )
    from .forecast_report import write_report

    write_report(path, c, rows, curves)
    return summary
