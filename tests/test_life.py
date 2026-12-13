import numpy as np

from pas.ca.life import (
    LifeRule,
    glider_state,
    life_rollout,
    life_rule_from_int,
    life_rule_to_int,
    neighbor_count,
)


def test_glider_translates_one_cell_diagonally_every_four_steps():
    initial = glider_state(20, row=3, col=3)
    moved = life_rollout(initial, "B3/S23", 4)[-1]
    before = np.argwhere(initial == 1)
    after = np.argwhere(moved == 1)
    assert len(after) == 5
    np.testing.assert_array_equal(after - after.min(axis=0), before - before.min(axis=0))
    np.testing.assert_array_equal(after.min(axis=0) - before.min(axis=0), [1, 1])


def test_neighbor_count_periodic_and_fixed():
    state = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    assert int(neighbor_count(state, "wrap").sum()) == 8
    assert int(neighbor_count(state, "fixed").sum()) == 3


def test_rule_notion_and_int_roundtrip():
    rule = LifeRule.from_notation("B36/S23")
    assert rule.notation == "B36/S23"
    value = life_rule_to_int(rule)
    assert life_rule_from_int(value) == rule


def test_b0_is_disallowed_by_random_rule_helper():
    from pas.ca.life import random_life_rule

    rng = np.random.default_rng(4)
    for _ in range(50):
        rule = random_life_rule(rng)
        assert 0 not in rule.birth

    b0 = LifeRule.from_notation("B0/S")
    empty = np.zeros((8, 8), dtype=np.uint8)
    assert life_rollout(empty, b0, 1)[-1].sum() == 64
