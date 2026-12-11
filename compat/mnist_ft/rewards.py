"""Compatibility imports for the original MNIST package."""

from distributional_rl.rewards.mnist import ConditionalReward, RewardWeights, classification_reward

__all__ = ["ConditionalReward", "RewardWeights", "classification_reward"]
