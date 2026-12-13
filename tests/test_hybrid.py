import numpy as np
import torch

from pas.ca.elementary import random_state, rollout
from pas.hybrid.scheduler import (
    Policy,
    evaluate_policy_result,
    run_policy_eca,
)
from pas.models.local import train_eca_surrogate


def _fixture():
    device = torch.device("cpu")
    initial = random_state(32, density=0.5, rng=np.random.default_rng(0))
    exact = rollout(initial, 30, 8, keep_initial=True)
    model, _ = train_eca_surrogate(
        30,
        n_train_ics=6,
        n_test_ics=2,
        width=32,
        train_steps=5,
        epochs=40,
        device=device,
        seed=0,
    )
    return initial, exact, model, device


def test_exact_policy_is_exact_and_pays_full_cost():
    initial, exact, _, device = _fixture()
    policy = Policy("exact", "exact")
    result = run_policy_eca(None, initial, 30, 8, policy, device=device)
    np.testing.assert_array_equal(result.states, exact)
    assert result.oracle_calls == 8
    assert result.surrogate_calls == 0
    metrics = evaluate_policy_result(result, exact)
    assert metrics["mean_error"] == 0
    assert metrics["cost_fraction"] == 1.0


def test_surrogate_policy_uses_no_oracle():
    initial, exact, model, device = _fixture()
    policy = Policy("surrogate", "surrogate")
    result = run_policy_eca([model], initial, 30, 8, policy, device=device)
    assert result.oracle_calls == 0
    assert result.surrogate_calls == 8
    assert result.states.shape == exact.shape


def test_periodic_observe_repairs_at_unit_cost():
    initial, exact, model, device = _fixture()
    policy = Policy("periodic_observe_4", "periodic", period=4, oracle_mode="observe")
    result = run_policy_eca(
        [model], initial, 30, 8, policy, exact_trajectory=exact, device=device
    )
    assert result.oracle_calls == 2
    assert result.oracle_cost_steps == 2
    np.testing.assert_array_equal(result.states[4], exact[4])
    np.testing.assert_array_equal(result.states[-1], exact[-1])


def test_resync_pays_for_gap_but_recovers_exact_trajectory():
    initial, exact, model, device = _fixture()
    policy = Policy("resync_4", "periodic", period=4, oracle_mode="resync")
    result = run_policy_eca([model], initial, 30, 8, policy, device=device)
    assert result.oracle_calls == 2
    assert result.oracle_cost_steps == 8
    np.testing.assert_array_equal(result.states[4], exact[4])
    np.testing.assert_array_equal(result.states[-1], exact[-1])


def test_budget_pacing_caps_oracle_calls():
    initial, exact, model, device = _fixture()
    policy = Policy(
        "budget_2",
        "budgeted",
        oracle_budget=2,
        entropy_threshold=2.0,
        oracle_mode="observe",
    )
    result = run_policy_eca(
        [model], initial, 30, 8, policy, exact_trajectory=exact, device=device
    )
    assert result.oracle_calls <= 2
    assert result.oracle_cost_steps <= 2


def test_observe_requires_exact_trajectory():
    initial, exact, model, device = _fixture()
    policy = Policy("observe", "periodic", period=2, oracle_mode="observe")
    try:
        run_policy_eca([model], initial, 30, 4, policy, device=device)
    except ValueError as exc:
        assert "exact_trajectory" in str(exc)
    else:
        raise AssertionError("expected ValueError")
