"""Compatibility imports for the original MNIST package."""

from distributional_rl.methods.adjoint_matching import am_update, lean_adjoints
from distributional_rl.methods.grpo import group_advantages, grpo_update
from distributional_rl.methods.sft import sft_update
from distributional_rl.methods.transitions import reward_values, select_transitions
from distributional_rl.samplers.ddpm import batch_means, normal_log_prob, transition_kl
from distributional_rl.samplers.mnist import epsilon_prediction

__all__ = [
    "am_update",
    "batch_means",
    "epsilon_prediction",
    "group_advantages",
    "grpo_update",
    "lean_adjoints",
    "normal_log_prob",
    "reward_values",
    "select_transitions",
    "sft_update",
    "transition_kl",
]
