"""Elementary cellular automata (ECA): exact dynamics and rule-space structure.

An ECA has binary states arranged on a line, and each cell's next state is a
Boolean function of its left neighbour, itself, and its right neighbour.  There
are 2**8 = 256 such functions, indexed by Wolfram's rule number.

This module is intentionally dependency-light (NumPy only) because it is the
oracle against which every learned surrogate is judged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

ALL_RULES: tuple[int, ...] = tuple(range(256))

WOLFRAM_CLASS_NAMES: dict[str, str] = {
    "I": "fixed / homogeneous",
    "II": "periodic / localized",
    "III": "chaotic / aperiodic",
    "IV": "complex / localized structures",
}


def _check_rule(rule: int) -> None:
    if not isinstance(rule, (int, np.integer)) or not 0 <= int(rule) <= 255:
        raise ValueError(f"ECA rule must be an integer in [0, 255], got {rule!r}")


def rule_table(rule: int) -> np.ndarray:
    """Return the 8-entry truth table, indexed by neighbourhood value.

    Index n = 4 * left + 2 * centre + right, so table[0] is the output for 000
    and table[7] the output for 111.
    """
    _check_rule(rule)
    return np.array([(int(rule) >> n) & 1 for n in range(8)], dtype=np.uint8)


def pack_table(table: np.ndarray) -> int:
    table = np.asarray(table, dtype=np.uint8).ravel()
    if table.shape != (8,):
        raise ValueError("an ECA truth table must have exactly 8 entries")
    return int(sum(int(v) << n for n, v in enumerate(table)))


def rule_bits(rule: int) -> np.ndarray:
    """The rule as an 8-vector of outputs, ordered n=0..7."""
    return rule_table(rule).astype(np.float32)


@dataclass(frozen=True)
class ECARule:
    """Convenience wrapper around a rule number and its truth table."""

    number: int

    def __post_init__(self) -> None:
        _check_rule(self.number)

    @property
    def table(self) -> np.ndarray:
        return rule_table(self.number)

    @property
    def bits(self) -> np.ndarray:
        return rule_bits(self.number)

    @property
    def binary(self) -> str:
        return format(self.number, "08b")

    @property
    def wolfram_class(self) -> str:
        return wolfram_class(self.number)

    def step(self, state: np.ndarray, boundary: str = "wrap") -> np.ndarray:
        return step(state, self.number, boundary=boundary)

    def rollout(
        self, state: np.ndarray, steps: int, boundary: str = "wrap", keep_initial: bool = True
    ) -> np.ndarray:
        return rollout(state, self.number, steps, boundary=boundary, keep_initial=keep_initial)


def step(state: np.ndarray, rule: int, boundary: str = "wrap") -> np.ndarray:
    """Advance a state (or a batch of states) by one synchronous ECA update.

    The last axis is the spatial axis.  ``boundary='wrap'`` uses a periodic
    ring; ``boundary='fixed'`` (alias ``'zero'``) pads with zeros.
    """
    table = rule_table(rule)
    state = np.asarray(state, dtype=np.uint8)
    if boundary == "wrap":
        left = np.roll(state, 1, axis=-1)
        right = np.roll(state, -1, axis=-1)
    elif boundary in ("fixed", "zero"):
        pad_width = [(0, 0)] * state.ndim
        pad_width[-1] = (1, 1)
        padded = np.pad(state, pad_width, mode="constant", constant_values=0)
        left = padded[..., :-2]
        right = padded[..., 2:]
    else:
        raise ValueError("boundary must be 'wrap', 'fixed', or 'zero'")
    index = (4 * left + 2 * state + right).astype(np.uint8)
    return table[index]


def rollout(
    state: np.ndarray,
    rule: int,
    steps: int,
    boundary: str = "wrap",
    keep_initial: bool = True,
) -> np.ndarray:
    """Run an exact ECA trajectory.

    Returns an array with leading time axis.  With ``keep_initial=True`` the
    result has length ``steps + 1``; otherwise it has length ``steps``.
    """
    if steps < 0:
        raise ValueError("steps must be >= 0")
    state = np.asarray(state, dtype=np.uint8)
    frames = [state.copy()] if keep_initial else []
    current = state
    for _ in range(steps):
        current = step(current, rule, boundary=boundary)
        frames.append(current.copy())
    return np.stack(frames, axis=0)


def random_state(
    width: int, density: float = 0.5, rng: np.random.Generator | None = None
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return (rng.random(width) < density).astype(np.uint8)


def random_states(
    n: int, width: int, density: float = 0.5, rng: np.random.Generator | None = None
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return (rng.random((n, width)) < density).astype(np.uint8)


def reflected_rule(rule: int) -> int:
    """The same rule seen in a mirror (left/right neighbourhoods swapped)."""
    table = rule_table(rule)
    mirrored = np.zeros(8, dtype=np.uint8)
    for left in (0, 1):
        for centre in (0, 1):
            for right in (0, 1):
                n = 4 * left + 2 * centre + right
                n_mirror = 4 * right + 2 * centre + left
                mirrored[n] = table[n_mirror]
    return pack_table(mirrored)


def complemented_rule(rule: int) -> int:
    """The same rule with 0 and 1 exchanged in both inputs and output."""
    table = rule_table(rule)
    out = np.array([1 - table[7 - n] for n in range(8)], dtype=np.uint8)
    return pack_table(out)


@lru_cache(maxsize=None)
def orbit(rule: int) -> tuple[int, ...]:
    """Equivalence class under left-right reflection and bit complement."""
    _check_rule(rule)
    seen = {int(rule)}
    frontier = [int(rule)]
    while frontier:
        current = frontier.pop()
        for neighbour in (reflected_rule(current), complemented_rule(current)):
            if neighbour not in seen:
                seen.add(neighbour)
                frontier.append(neighbour)
    return tuple(sorted(seen))


@lru_cache(maxsize=None)
def canonical_rule(rule: int) -> int:
    """Smallest member of the rule's reflection/complement equivalence class."""
    return min(orbit(rule))


# Representatives of the 88 equivalence classes and their Wolfram classes.
# Source: G. J. Martínez et al., "A Note on Elementary Cellular Automata
# Classification" (arXiv:1306.5577), Table 2, reviewing Wolfram's tables.
_CLASS_REPRESENTATIVES: dict[str, tuple[int, ...]] = {
    "I": (0, 8, 32, 40, 128, 136, 160, 168),
    "II": (
        1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 19, 23, 24, 25, 26,
        27, 28, 29, 33, 34, 35, 36, 37, 38, 42, 43, 44, 46, 50, 51, 56, 57,
        58, 62, 72, 73, 74, 76, 77, 78, 94, 104, 108, 130, 132, 134, 138,
        140, 142, 152, 154, 156, 162, 164, 170, 172, 178, 184, 200, 204, 232,
    ),
    "III": (18, 22, 30, 45, 60, 90, 105, 122, 126, 146, 150),
    "IV": (41, 54, 106, 110),
}


def _build_class_map() -> dict[int, str]:
    mapping: dict[int, str] = {}
    for label, reps in _CLASS_REPRESENTATIVES.items():
        for rep in reps:
            for member in orbit(rep):
                if member in mapping and mapping[member] != label:
                    raise RuntimeError(f"inconsistent Wolfram class for rule {member}")
                mapping[member] = label
    if set(mapping) != set(ALL_RULES):
        missing = sorted(set(ALL_RULES) - set(mapping))
        raise RuntimeError(f"Wolfram class map does not cover all rules: {missing}")
    return mapping


_CLASS_MAP = _build_class_map()


def wolfram_class(rule: int) -> str:
    """Wolfram behavioural class (I, II, III, IV) for an ECA rule."""
    _check_rule(rule)
    return _CLASS_MAP[int(rule)]


def wolfram_class_name(rule: int) -> str:
    return WOLFRAM_CLASS_NAMES[wolfram_class(rule)]


def equivalence_classes() -> list[tuple[int, ...]]:
    """All 88 reflection/complement equivalence classes."""
    seen: set[int] = set()
    classes: list[tuple[int, ...]] = []
    for rule in ALL_RULES:
        if rule in seen:
            continue
        cls = orbit(rule)
        classes.append(cls)
        seen.update(cls)
    return classes


def orbit_split(
    test_fraction: float = 0.2, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Split rules into train/test while keeping equivalence classes intact.

    This prevents reflection/complement variants of the same rule from leaking
    between training and test sets, which would make cross-rule generalization
    look better than it is.
    """
    classes = equivalence_classes()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(classes))
    n_test = max(1, int(round(len(classes) * test_fraction)))
    test_classes = [classes[i] for i in order[:n_test]]
    train_classes = [classes[i] for i in order[n_test:]]
    train = [r for cls in train_classes for r in cls]
    test = [r for cls in test_classes for r in cls]
    return sorted(train), sorted(test)


def rule_fingerprint(rule: int) -> dict[str, object]:
    """Small JSON-friendly description of a rule."""
    return {
        "rule": int(rule),
        "binary": format(int(rule), "08b"),
        "table": rule_table(rule).tolist(),
        "wolfram_class": wolfram_class(rule),
        "orbit": list(orbit(rule)),
        "canonical": canonical_rule(rule),
    }


__all__ = [
    "ALL_RULES",
    "ECARule",
    "WOLFRAM_CLASS_NAMES",
    "canonical_rule",
    "complemented_rule",
    "equivalence_classes",
    "orbit",
    "orbit_split",
    "pack_table",
    "random_state",
    "random_states",
    "reflected_rule",
    "rule_bits",
    "rule_fingerprint",
    "rule_table",
    "rollout",
    "step",
    "wolfram_class",
    "wolfram_class_name",
]
