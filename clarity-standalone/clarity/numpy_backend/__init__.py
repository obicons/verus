"""Training: proximal policy optimization (PPO) of feedforward networks, in NumPy only."""
from .core import (Adam, Episode, GaussianActorCritic, HeldGaussianNoise, MLP,
                   PPO, PPOConfig, RolloutBatch, gae, gaussian_log_prob)

__all__ = ["Adam", "Episode", "GaussianActorCritic", "HeldGaussianNoise", "MLP",
           "PPO", "PPOConfig", "RolloutBatch", "gae", "gaussian_log_prob"]
