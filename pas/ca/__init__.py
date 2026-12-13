"""Exact cellular-automaton engines used as the oracle."""

from .elementary import (
    ALL_RULES,
    ECARule,
    WOLFRAM_CLASS_NAMES,
    canonical_rule,
    orbit,
    rule_bits,
    rule_table,
    rollout,
    step,
    wolfram_class,
)
from .life import LifeRule, life_rollout, life_step, random_soup

__all__ = [
    "ALL_RULES",
    "ECARule",
    "WOLFRAM_CLASS_NAMES",
    "canonical_rule",
    "orbit",
    "rule_bits",
    "rule_table",
    "rollout",
    "step",
    "wolfram_class",
    "LifeRule",
    "life_rollout",
    "life_step",
    "random_soup",
]
