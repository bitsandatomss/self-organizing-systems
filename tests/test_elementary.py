import numpy as np

from pas.ca.elementary import (
    equivalence_classes,
    orbit,
    orbit_split,
    rollout,
    rule_bits,
    step,
    wolfram_class,
)


def test_rule_90_is_left_xor_right():
    state = np.array([0, 0, 1, 0, 0], dtype=np.uint8)
    expected = np.array([0, 1, 0, 1, 0], dtype=np.uint8)
    np.testing.assert_array_equal(step(state, 90), expected)


def test_rule_30_orbit_and_equivalence_classes():
    assert orbit(30) == (30, 86, 135, 149)
    classes = equivalence_classes()
    assert len(classes) == 88
    assert sorted(rule for cls in classes for rule in cls) == list(range(256))


def test_orbit_split_has_no_leakage():
    train, test = orbit_split(0.25, seed=3)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == 256
    assert len(train) > len(test)


def test_wolfram_class_and_rule_bits():
    assert wolfram_class(30) == "III"
    assert wolfram_class(90) == "III"
    bits = rule_bits(30)
    assert bits.shape == (8,)
    assert int(sum(int(b) << i for i, b in enumerate(bits))) == 30


def test_rollout_shapes_and_initial_condition():
    initial = np.array([0, 0, 1, 0, 0], dtype=np.uint8)
    trajectory = rollout(initial, 30, 4, keep_initial=True)
    assert trajectory.shape == (5, 5)
    np.testing.assert_array_equal(trajectory[0], initial)
    assert np.any(trajectory[-1] != initial)
