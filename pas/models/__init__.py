"""Learned surrogate models."""

from .local import (
    FactorizedRuleModel,
    LocalMLP,
    Rollout,
    eca_transition_data,
    entropy_of_probs,
    life_transition_data,
    neighborhoods_1d,
    neighborhoods_2d,
    rollout_surrogate_1d,
    rollout_surrogate_2d,
    train_eca_surrogate,
    train_factorized_eca,
    train_life_surrogate,
    train_local_surrogate,
    predict_accuracy,
)

__all__ = [
    "FactorizedRuleModel",
    "LocalMLP",
    "Rollout",
    "eca_transition_data",
    "entropy_of_probs",
    "life_transition_data",
    "neighborhoods_1d",
    "neighborhoods_2d",
    "rollout_surrogate_1d",
    "rollout_surrogate_2d",
    "train_eca_surrogate",
    "train_factorized_eca",
    "train_life_surrogate",
    "train_local_surrogate",
    "predict_accuracy",
]
