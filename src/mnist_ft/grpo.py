"""Notebook GRPO objective: grouped rewards, clipped per-transition ratios, no KL."""

import pandas as pd
import torch
from .diffusion import ddpm_posterior, transition_log_prob
from .utils import stream_seed


def group_advantages(rewards, groups, group_size, epsilon=1e-4, clip=5.0):
    grouped = rewards.reshape(groups, group_size)
    mean = grouped.mean(1, keepdim=True)
    std = grouped.std(1, unbiased=False, keepdim=True)
    advantages = ((grouped - mean) / (std + epsilon)).flatten()
    return advantages.clamp(-clip, clip), std.flatten()


def combined_reward(task, discriminator_logit, lambda_dist):
    return task + lambda_dist * discriminator_logit


def policy_update(policy, scheduler, optimizer, scaler, trajectory, advantages, device, iteration, c):
    cfg = c["rl"]
    total, rows = len(trajectory["t"]), []
    policy.train()
    for epoch in range(cfg["policy_epochs"]):
        generator = torch.Generator().manual_seed(stream_seed(c["seed"], 10000 + iteration * 100 + epoch))
        indices = torch.randperm(total, generator=generator)[: min(total, cfg["transitions_per_epoch"])]
        for begin in range(0, len(indices), cfg["transition_minibatch"]):
            ids = indices[begin : begin + cfg["transition_minibatch"]]
            x, next_x = trajectory["x"][ids].to(device), trajectory["next"][ids].to(device)
            t, previous = trajectory["t"][ids].to(device), trajectory["previous_t"][ids].to(device)
            labels = trajectory["class_labels"][ids].to(device) if "class_labels" in trajectory else None
            old_logp = trajectory["old_logp"][ids].to(device)
            advantage = advantages[trajectory["trajectory_id"][ids]].to(device)
            optimizer.zero_grad(set_to_none=True)
            mean, variance = ddpm_posterior(policy, scheduler, x, t, previous, device, cfg["use_amp"], labels)
            new_logp = transition_log_prob(next_x, mean, variance)
            ratio = (new_logp - old_logp).clamp(-20, 20).exp()
            surrogate = torch.minimum(
                ratio * advantage, ratio.clamp(1 - cfg["clip_range"], 1 + cfg["clip_range"]) * advantage
            )
            loss = -surrogate.mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            rows.append(
                {
                    "policy_loss": float(loss.detach()),
                    "ratio_mean": float(ratio.mean().detach()),
                    "ratio_std": float(ratio.std(unbiased=False).detach()),
                    "clip_fraction": float(((ratio - 1).abs() > cfg["clip_range"]).float().mean()),
                    "gradient_norm": float(norm),
                }
            )
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict()
