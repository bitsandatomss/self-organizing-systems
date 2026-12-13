import numpy as np
import pandas as pd
import pytest

from pas.ca.collective import (
    FAMILIES,
    REGIMES,
    contacts,
    cyclic_step,
    flock_step,
    observe,
    oscillator_step,
    trajectories,
)
from pas.ca.life import life_rollout
from pas.experiments.transfer import TransferConfig, dataset, pool, run_transfer


def test_life_matches_reference():
    rng = np.random.default_rng(12)
    initial = (rng.random((5, 12, 12)) < 0.35).astype(np.uint8)
    for r in REGIMES[:3]:
        exact = life_rollout(initial, r.parameter, 7)
        observed = trajectories(r, 5, 12, 8, np.random.default_rng(12))
        np.testing.assert_allclose(
            observed[:, :, 0], np.abs(2 * exact.mean((2, 3)).T - 1), atol=1e-14
        )


def test_cyclic_wrap_threshold_and_modulo():
    grid = np.full((5, 5), 3)
    grid[-1, -1] = grid[1, 0] = 0
    assert cyclic_step(grid, 4, 2)[0, 0] == 0
    assert cyclic_step(grid, 4, 3)[0, 0] == 3


def test_oscillator_invariants():
    z = np.ones((2, 5, 5), complex)
    np.testing.assert_allclose(oscillator_step(z, 0, 4), z)
    np.testing.assert_allclose(oscillator_step(z, 0.5, 0), np.exp(0.1j) * z)
    np.testing.assert_allclose(observe(z, z), 1.0)
    w = np.exp(1j * np.random.default_rng(42).random(z.shape))
    np.testing.assert_allclose(observe(w, w), observe(1j * w, 1j * w))


def test_mobile_periodic_neighborhood_and_speed():
    pos = np.array([[[0.1, 0], [3.9, 0], [2.0, 2.0]]])
    graph = contacts(pos, 4)
    np.testing.assert_array_equal(graph, [[[1, 1, 0], [1, 1, 0], [0, 0, 1]]])
    z = np.array([[1, 1j, -1]])
    out, head = flock_step(pos, z, graph, 4, 0)
    np.testing.assert_allclose(head, [[np.exp(0.25j * np.pi)] * 2 + [-1]], atol=1e-12)
    assert (out >= 0).all() and (out < 4).all()
    np.testing.assert_allclose(np.linalg.norm((out - pos + 2) % 4 - 2, axis=-1), 0.25)


@pytest.mark.parametrize("family", FAMILIES)
def test_no_target_or_adaptation_leakage(family):
    bank = {(i, "train"): (np.array([i]), np.array([i])) for i in range(len(REGIMES))}
    x, y = pool(bank, family, "train")
    assert len(x) == 9
    assert all(REGIMES[i].family != family for i in y)


def test_splits_and_shapes():
    c = TransferConfig(train=5, adapt=5)
    x, y = dataset(c, 42, 10, "train")
    assert x.shape == (5, c.window, 3) and y.shape == (5, c.horizon)
    np.testing.assert_array_equal(x, dataset(c, 42, 10, "train")[0])
    assert not np.array_equal(x, dataset(c, 42, 10, "adapt")[0])


def test_full_transfer_protocol(tmp_path):
    c = TransferConfig(
        train=4, adapt=3, test=2, calibration=4, trees=2, repeats=1, window=3, horizon=2
    )
    summary = run_transfer(c, tmp_path)
    assert len(summary) == 2 * 4 * 6
    assert (summary.radius == 1).all()
    assert (summary.covered == 1).all()
    assert summary.mae.between(0, 1).all()
    paths = pd.read_csv(tmp_path / "paths.csv")
    assert len(paths) == 2 * 12 * 6 * c.test
    assert (tmp_path / "report.html").exists()
    assert paths.groupby(["regime", "method"]).radius.nunique().max() == 1
