"""Shared reward calls and stochastic transition selection."""

import torch


def reward_values(reward, images, labels=None):
    return reward(images, labels)


def select_transitions(rollout, sampler, count):
    batch = len(rollout["images"])
    selected = torch.randperm(sampler.num_actions, device=sampler.device)[: min(count, sampler.num_actions)]
    sample_ids = torch.arange(batch, device=sampler.device).repeat_interleave(len(selected))
    step_ids = selected.repeat(batch)
    return sample_ids, step_ids
