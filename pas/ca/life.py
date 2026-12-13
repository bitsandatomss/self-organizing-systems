"""Two-dimensional Life-like cellular automata as a second exact oracle.

A Life-like rule is written ``B<birth counts>/S<survival counts>``.  The
best-known member is Conway's Game of Life, ``B3/S23``.  The rule space has
2**18 = 262,144 members, which makes it a useful test bed for surrogate-guided
search.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np

NEIGHBOUR_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (dy, dx)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if not (dy == 0 and dx == 0)
)


def _parse_counts(text: str) -> frozenset[int]:
    text = text.strip().replace(",", "")
    if not text:
        return frozenset()
    counts = sorted({int(ch) for ch in text})
    if any(c < 0 or c > 8 for c in counts):
        raise ValueError(f"Life-like counts must be in 0..8, got {counts}")
    return frozenset(counts)


@dataclass(frozen=True)
class LifeRule:
    """A B/S Life-like rule."""

    birth: frozenset[int]
    survive: frozenset[int]

    def __init__(self, birth: Iterable[int] = (), survive: Iterable[int] = ()) -> None:
        object.__setattr__(self, "birth", frozenset(int(b) for b in birth))
        object.__setattr__(self, "survive", frozenset(int(s) for s in survive))
        if any(b < 0 or b > 8 for b in self.birth):
            raise ValueError("birth counts must be in 0..8")
        if any(s < 0 or s > 8 for s in self.survive):
            raise ValueError("survival counts must be in 0..8")

    @classmethod
    def from_notation(cls, notation: str) -> "LifeRule":
        raw = notation.upper().replace(" ", "")
        if "/" not in raw:
            raise ValueError("expected notation like B3/S23")
        birth_part, survive_part = raw.split("/", 1)
        if not birth_part.startswith("B") or not survive_part.startswith("S"):
            raise ValueError("expected notation like B3/S23")
        return cls(_parse_counts(birth_part[1:]), _parse_counts(survive_part[1:]))

    @classmethod
    def from_bits(cls, bits: Iterable[int | float]) -> "LifeRule":
        arr = np.asarray(list(bits), dtype=np.int64)
        if arr.shape != (18,):
            raise ValueError("a Life-like rule needs exactly 18 bits (9 birth, 9 survive)")
        birth = frozenset(int(i) for i in range(9) if arr[i] > 0)
        survive = frozenset(int(i) for i in range(9) if arr[9 + i] > 0)
        return cls(birth, survive)

    @property
    def notation(self) -> str:
        return f"B{''.join(map(str, sorted(self.birth)))}/S{''.join(map(str, sorted(self.survive)))}"

    def bits(self) -> np.ndarray:
        arr = np.zeros(18, dtype=np.float32)
        for b in self.birth:
            arr[b] = 1.0
        for s in self.survive:
            arr[9 + s] = 1.0
        return arr

    def step(self, state: np.ndarray, boundary: str = "wrap") -> np.ndarray:
        return life_step(state, self, boundary=boundary)

    def rollout(
        self, state: np.ndarray, steps: int, boundary: str = "wrap", keep_initial: bool = True
    ) -> np.ndarray:
        return life_rollout(state, self, steps, boundary=boundary, keep_initial=keep_initial)

    def __str__(self) -> str:
        return self.notation


def neighbor_count(state: np.ndarray, boundary: str = "wrap") -> np.ndarray:
    state = np.asarray(state, dtype=np.uint8)
    if boundary == "wrap":
        total = np.zeros(state.shape, dtype=np.uint8)
        for dy, dx in NEIGHBOUR_OFFSETS:
            total += np.roll(state, shift=(dy, dx), axis=(-2, -1))
        return total
    if boundary in ("fixed", "zero"):
        pad_width = [(0, 0)] * state.ndim
        pad_width[-2] = (1, 1)
        pad_width[-1] = (1, 1)
        padded = np.pad(state, pad_width, mode="constant", constant_values=0)
        total = np.zeros(state.shape, dtype=np.uint8)
        for dy, dx in NEIGHBOUR_OFFSETS:
            total += padded[
                1 + dy : 1 + dy + state.shape[-2],
                1 + dx : 1 + dx + state.shape[-1],
            ]
        return total
    raise ValueError("boundary must be 'wrap', 'fixed', or 'zero'")


def life_step(state: np.ndarray, rule: LifeRule, boundary: str = "wrap") -> np.ndarray:
    state = np.asarray(state, dtype=np.uint8)
    counts = neighbor_count(state, boundary=boundary)
    birth_mask = np.isin(counts, np.fromiter(rule.birth, dtype=np.uint8)) if rule.birth else np.zeros_like(
        counts, dtype=bool
    )
    survive_mask = (
        np.isin(counts, np.fromiter(rule.survive, dtype=np.uint8))
        if rule.survive
        else np.zeros_like(counts, dtype=bool)
    )
    born = (state == 0) & birth_mask
    alive = (state == 1) & survive_mask
    return (born | alive).astype(np.uint8)


def life_rollout(
    state: np.ndarray,
    rule: LifeRule | str,
    steps: int,
    boundary: str = "wrap",
    keep_initial: bool = True,
) -> np.ndarray:
    if isinstance(rule, str):
        rule = LifeRule.from_notation(rule)
    if steps < 0:
        raise ValueError("steps must be >= 0")
    state = np.asarray(state, dtype=np.uint8)
    frames = [state.copy()] if keep_initial else []
    current = state
    for _ in range(steps):
        current = life_step(current, rule, boundary=boundary)
        frames.append(current.copy())
    return np.stack(frames, axis=0)


def random_soup(
    height: int,
    width: int | None = None,
    density: float = 0.3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    width = height if width is None else width
    rng = rng or np.random.default_rng()
    return (rng.random((height, width)) < density).astype(np.uint8)


def random_soups(
    n: int,
    height: int,
    width: int | None = None,
    density: float = 0.3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    width = height if width is None else width
    rng = rng or np.random.default_rng()
    return (rng.random((n, height, width)) < density).astype(np.uint8)


def glider_state(size: int = 16, row: int = 2, col: int = 2) -> np.ndarray:
    """A single Conway glider, useful for exact-engine regression tests."""
    state = np.zeros((size, size), dtype=np.uint8)
    pattern = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8)
    state[row : row + 3, col : col + 3] = pattern
    return state


@lru_cache(maxsize=None)
def _cached_rule(notation: str) -> LifeRule:
    return LifeRule.from_notation(notation)


def parse_rule(rule: LifeRule | str) -> LifeRule:
    if isinstance(rule, LifeRule):
        return rule
    return _cached_rule(rule)


def random_life_rule(
    rng: np.random.Generator | None = None, allow_b0: bool = False, p: float = 0.35
) -> LifeRule:
    """Sample a Life-like rule, optionally excluding B0 explosion rules."""
    rng = rng or np.random.default_rng()
    birth = [i for i in range(9) if (i > 0 or allow_b0) and rng.random() < p]
    survive = [i for i in range(9) if rng.random() < p]
    return LifeRule(birth, survive)


def rule_bits_to_rule(bits: Iterable[int | float]) -> LifeRule:
    return LifeRule.from_bits(bits)


def life_rule_from_int(value: int) -> LifeRule:
    """Decode an 18-bit integer into a Life-like rule (birth low bits, then survive)."""
    if not 0 <= int(value) < 2**18:
        raise ValueError("Life-like rule integer must be in [0, 2**18)")
    bits = [(int(value) >> i) & 1 for i in range(18)]
    return LifeRule.from_bits(bits)


def life_rule_to_int(rule: LifeRule) -> int:
    bits = rule.bits().astype(int)
    return int(sum(int(v) << i for i, v in enumerate(bits)))


KNOWN_LIFE_RULES: dict[str, str] = {
    "life": "B3/S23",
    "highlife": "B36/S23",
    "day_and_night": "B3678/S34678",
    "seeds": "B2/S",
    "life_without_death": "B3/S012345678",
    "diamoeba": "B35678/S5678",
    "anneal": "B4678/S35678",
}


__all__ = [
    "KNOWN_LIFE_RULES",
    "NEIGHBOUR_OFFSETS",
    "LifeRule",
    "glider_state",
    "life_rollout",
    "life_rule_from_int",
    "life_rule_to_int",
    "life_step",
    "neighbor_count",
    "parse_rule",
    "random_life_rule",
    "random_soup",
    "random_soups",
    "rule_bits_to_rule",
]
