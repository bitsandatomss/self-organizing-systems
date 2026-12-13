"""Leave one dynamics family out. Forecast global order from observable prefixes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from ..ca.collective import FAMILIES, REGIMES, trajectories
from ..utils import ensure_dir, save_json
from .forecast import radius


@dataclass(frozen=True)
class TransferConfig:
    seed: int = 0
    repeats: int = 3
    window: int = 8
    horizon: int = 16
    train: int = 96
    adapt: int = 16
    calibration: int = 48
    test: int = 48
    trees: int = 64
    alpha: float = 0.1

    def __post_init__(self):
        if (
            min(
                self.repeats,
                self.horizon,
                self.train,
                self.adapt,
                self.calibration,
                self.test,
                self.trees,
            )
            < 1
            or self.window < 2
        ):
            raise ValueError("Use positive counts and at least two observed frames")
        if not 0 < self.alpha < 1 or not 0 <= self.seed <= 2**32 - self.repeats:
            raise ValueError("Invalid alpha or seed range")


def dataset(c, seed, index, split):
    regime = REGIMES[index]
    counts = dict(
        train=c.train, adapt=c.adapt, calibration=c.calibration, test=c.test, large=c.test
    )
    rng = np.random.default_rng([seed, index, list(counts).index(split)])
    side = 8 if regime.family == "flock" else 16
    if split == "large":
        side = side * 3 // 2
    chunks = []
    for start in range(0, counts[split], 16):
        chunks.append(
            trajectories(regime, min(16, counts[split] - start), side, c.window + c.horizon, rng)
        )
    data = np.concatenate(chunks)
    return data[:, : c.window], data[:, c.window :, 0]


def pool(bank, family, split):
    indices = [i for i, r in enumerate(REGIMES) if r.family != family]
    return tuple(np.concatenate(a) for a in zip(*(bank[i, split] for i in indices)))


def fit(x, y, c, seed):
    forest = ExtraTreesRegressor(n_estimators=c.trees, min_samples_leaf=2, random_state=seed)
    return forest.fit(x.reshape(len(x), -1), y - x[:, -1, :1])


def predict(model, x):
    return (x[:, -1, :1] + model.predict(x.reshape(len(x), -1)).reshape(len(x), -1)).clip(0, 1)


class TransferModel:
    """Train only an additive per-lead correction on target support paths."""

    def __init__(self, source, x, y, c, seed):
        self.source = source
        self.local = fit(x, y, c, seed)
        self.bias = (y - predict(source, x)).mean(0)
        self.drift = (y - x[:, -1, :1]).mean(0)
        self.horizon = c.horizon

    def forecasts(self, x):
        base = x[:, -1, :1]
        raw = predict(self.source, x)
        return dict(
            persistence=np.repeat(base, self.horizon, axis=1),
            cycle2=x[:, np.arange(self.horizon) % 2 - 2, 0],
            frozen=raw,
            local=predict(self.local, x),
            drift=(base + self.drift).clip(0, 1),
            adapted=(raw + self.bias).clip(0, 1),
        )


def peak(y, pred):
    return np.abs(y - pred).max(axis=1)


def run_seed(c, seed):
    bank = {
        (i, s): dataset(c, seed, i, s)
        for i in range(len(REGIMES))
        for s in ("train", "adapt", "calibration", "test", "large")
    }
    rows = []
    curves = []
    for family in FAMILIES:
        source = fit(*pool(bank, family, "train"), c, seed)
        sx, sy = pool(bank, family, "calibration")
        source_q = radius(peak(sy, predict(source, sx)), c.alpha)
        for i, r in enumerate(REGIMES):
            if r.family != family:
                continue
            model = TransferModel(source, *bank[i, "adapt"], c, seed)
            cx, cy = bank[i, "calibration"]
            bands = {k: radius(peak(cy, p), c.alpha) for k, p in model.forecasts(cx).items()}
            for size in ("test", "large"):
                x, y = bank[i, size]
                for method, p in model.forecasts(x).items():
                    error = np.abs(y - p)
                    key = dict(seed=seed, family=family, regime=r.name, size=size, method=method)
                    rows.append(
                        pd.DataFrame(
                            dict(
                                **key,
                                path=np.arange(len(x)),
                                mae=error.mean(1),
                                peak=error.max(1),
                                radius=bands[method],
                                covered=error.max(1) <= bands[method],
                                source_radius=source_q if method == "frozen" else np.nan,
                                source_covered=(error.max(1) <= source_q).astype(float)
                                if method == "frozen"
                                else np.nan,
                            )
                        )
                    )
                    curves.append(
                        pd.DataFrame(
                            dict(
                                **key,
                                lead=np.arange(1, c.horizon + 1),
                                mae=error.mean(0),
                                predicted=p.mean(0),
                                actual=y.mean(0),
                            )
                        )
                    )
    return pd.concat(rows, ignore_index=True), pd.concat(curves, ignore_index=True)


def run_transfer(c, directory):
    path = ensure_dir(directory)
    runs = []
    for seed in range(c.seed, c.seed + c.repeats):
        print(f"Transfer benchmark seed {seed}", flush=True)
        runs.append(run_seed(c, seed))
    rows, curves = [pd.concat(a, ignore_index=True) for a in zip(*runs)]
    metrics = ["mae", "peak", "radius", "covered", "source_radius", "source_covered"]
    summary = rows.groupby(["size", "family", "method"])[metrics].mean().reset_index()
    paired = rows.pivot(
        index=["size", "family", "regime", "seed", "path"], columns="method", values="mae"
    )
    for a, b in [
        ("frozen", "persistence"),
        ("adapted", "frozen"),
        ("adapted", "local"),
        ("adapted", "drift"),
    ]:
        paired[f"{a}_minus_{b}"] = paired[a] - paired[b]
    by_seed = paired.groupby(["size", "family", "seed"]).mean().reset_index()
    for name, data in dict(paths=rows, horizons=curves, summary=summary, paired=by_seed).items():
        data.to_csv(path / f"{name}.csv", index=False)
    save_json(path / "config.json", dict(config=asdict(c), regimes=[asdict(r) for r in REGIMES]))
    from .transfer_report import write_report

    write_report(path, c, summary, curves, by_seed)
    return summary
