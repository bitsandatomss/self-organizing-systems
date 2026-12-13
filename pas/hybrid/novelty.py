"""Training-support monitors.

A surrogate can be confidently wrong when it encounters a local pattern that
was absent from its training data.  Predictive entropy and ensemble variance
often miss this because every member shares the same blind spot.  A support
monitor records which local patterns were actually observed, and turns "this
neighbourhood is outside the training support" into an explicit uncertainty
signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models.local import neighborhood_pattern_index, np_neighborhoods_1d, np_neighborhoods_2d


def _pattern_indices_2d(neigh: np.ndarray) -> np.ndarray:
    neigh = np.asarray(neigh)
    if neigh.ndim != 2 or neigh.shape[1] != 9:
        raise ValueError("expected [N, 9] Life-like neighbourhoods")
    values = np.zeros(neigh.shape[0], dtype=np.int64)
    for i in range(9):
        values = (values << 1) | (neigh[:, i] > 0.5).astype(np.int64)
    return values


@dataclass
class SupportMonitor:
    observed_1d: set[int] = field(default_factory=set)
    observed_2d: set[int] = field(default_factory=set)

    @classmethod
    def from_eca_data(cls, neigh: np.ndarray) -> "SupportMonitor":
        return cls(observed_1d=set(neighborhood_pattern_index(neigh).tolist()))

    @classmethod
    def from_life_data(cls, neigh: np.ndarray) -> "SupportMonitor":
        return cls(observed_2d=set(_pattern_indices_2d(neigh).tolist()))

    @classmethod
    def union(cls, monitors: list["SupportMonitor"]) -> "SupportMonitor":
        out = cls()
        for monitor in monitors:
            out.observed_1d |= monitor.observed_1d
            out.observed_2d |= monitor.observed_2d
        return out

    def novelty_fraction_1d(self, state: np.ndarray) -> float:
        if not self.observed_1d:
            return 0.0
        neigh = np_neighborhoods_1d(np.asarray(state)[None, ...]).reshape(-1, 3)
        indices = neighborhood_pattern_index(neigh)
        return float(np.mean(~np.isin(indices, list(self.observed_1d))))

    def novelty_fraction_2d(self, state: np.ndarray) -> float:
        if not self.observed_2d:
            return 0.0
        neigh = np_neighborhoods_2d(np.asarray(state)[None, ...]).reshape(-1, 9)
        indices = _pattern_indices_2d(neigh)
        return float(np.mean(~np.isin(indices, list(self.observed_2d))))

    def novelty_curve_1d(self, trajectory: np.ndarray) -> np.ndarray:
        return np.array([self.novelty_fraction_1d(frame) for frame in trajectory])

    def novelty_curve_2d(self, trajectory: np.ndarray) -> np.ndarray:
        return np.array([self.novelty_fraction_2d(frame) for frame in trajectory])


__all__ = ["SupportMonitor"]
