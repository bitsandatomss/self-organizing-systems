import numpy as np
import torch

from pas.ca.elementary import rule_bits
from pas.hybrid.novelty import SupportMonitor
from pas.models.local import (
    FactorizedRuleModel,
    LocalMLP,
    eca_transition_data,
    predict_accuracy,
    predict_proba_1d,
    predict_proba_2d,
    train_factorized_eca,
)


def test_factorized_model_rule_alignment_shapes():
    model = FactorizedRuleModel().eval()
    states = torch.randint(0, 2, (2, 9)).float()
    rb = torch.as_tensor(rule_bits(30), dtype=torch.float32)
    probs = predict_proba_1d(model, states, rb)
    assert probs.shape == (2, 9)
    assert torch.all((probs >= 0) & (probs <= 1))


def test_conditioned_mlp_rule_alignment_shapes():
    model = LocalMLP(in_dim=11, hidden=16).eval()
    states = torch.randint(0, 2, (3, 7)).float()
    rb = torch.as_tensor(rule_bits(90), dtype=torch.float32)
    probs = predict_proba_1d(model, states, rb)
    assert probs.shape == (3, 7)


def test_life_probs_shapes():
    model = LocalMLP(in_dim=9, hidden=16).eval()
    states = torch.randint(0, 2, (2, 6, 6)).float()
    probs = predict_proba_2d(model, states)
    assert probs.shape == (2, 6, 6)

    conditioned = LocalMLP(in_dim=17, hidden=16).eval()
    rb = torch.as_tensor(np.zeros(8, dtype=np.float32))
    probs = predict_proba_2d(conditioned, states, rb)
    assert probs.shape == (2, 6, 6)


def test_factorized_model_learns_rule_30_exactly():
    X, y = eca_transition_data(30, n_ics=4, width=32, steps=5, seed=0)
    R = np.repeat(rule_bits(30)[None, :], len(X), axis=0)
    model, _ = train_factorized_eca(
        X, R, y, epochs=80, device=torch.device("cpu"), seed=0
    )
    accuracy = predict_accuracy(
        model, X, y, rule_bits=R, device=torch.device("cpu")
    )
    assert accuracy > 0.99


def test_support_monitor_flags_unseen_patterns():
    X, _ = eca_transition_data(
        30, n_ics=2, width=16, steps=2, seed=0, holdout_patterns=(0, 7)
    )
    monitor = SupportMonitor.from_eca_data(X)
    unseen = np.zeros(16, dtype=np.uint8)
    assert monitor.novelty_fraction_1d(unseen) > 0
