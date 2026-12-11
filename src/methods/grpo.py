"""Group-relative policy optimization on stochastic diffusion transitions."""

import torch
from torch import nn

from distributional_rl.methods.transitions import reward_values, select_transitions
from distributional_rl.runtime.torch import chunks, require_finite
from distributional_rl.samplers.ddpm import batch_means, normal_log_prob, transition_kl


def group_advantages(rewards, group_size, normalization):
    grouped = rewards.reshape(-1, group_size)
    centered = grouped - grouped.mean(1, keepdim=True)
    std = grouped.std(1, unbiased=False, keepdim=True)
    if normalization == "group_std":
        centered = torch.where(std > 1e-6, centered / std.clamp_min(1e-6), torch.zeros_like(centered))
    elif normalization != "center":
        raise ValueError(normalization)
    return centered.flatten().detach()


def grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, microbatch, *, score=reward_values):
    labels = rollout.get("labels")
    if labels is not None:
        grouped_labels = labels.reshape(-1, cfg.group_size)
        if not (grouped_labels == grouped_labels[:, :1]).all():
            raise ValueError("Every GRPO group must contain one requested condition")
    with torch.no_grad():
        values = torch.cat(
            [
                score(reward, rollout["images"][part], None if labels is None else labels[part])
                for part in chunks(len(rollout["images"]), microbatch)
            ]
        )
        require_finite("reward", values)
        advantages = group_advantages(values, cfg.group_size, cfg.advantage_normalization)
    sample_ids, step_ids = select_transitions(rollout, sampler, cfg.training_times)
    order = torch.argsort(step_ids)
    sample_ids, step_ids = sample_ids[order], step_ids[order]
    x = rollout["states"][sample_ids, step_ids].detach()
    next_x = rollout["states"][sample_ids, step_ids + 1].detach()
    old_logps = rollout["old_logps"][sample_ids, step_ids].detach()
    with torch.no_grad():
        reference_mean = torch.cat(
            [
                batch_means(
                    base,
                    sampler,
                    x[part],
                    step_ids[part],
                    None if labels is None else labels[sample_ids[part]],
                )[0]
                for part in chunks(len(x), microbatch)
            ]
        )
    stats = []
    net.eval()
    for epoch in range(cfg.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        total_loss, total_kl, total_clipped = 0.0, 0.0, 0.0
        ratio_sum, ratio_squared = 0.0, 0.0
        for part in chunks(len(x), microbatch):
            mean, std = batch_means(
                net, sampler, x[part], step_ids[part], None if labels is None else labels[sample_ids[part]]
            )
            logp = normal_log_prob(next_x[part], mean, std)
            log_ratio = logp - old_logps[part]
            require_finite("log ratio", log_ratio)
            if log_ratio.abs().max() > 60:
                raise FloatingPointError(
                    "Policy ratio overflow risk. Reduce learning rate and inspect the run."
                )
            ratio = log_ratio.exp()
            advantage = advantages[sample_ids[part]]
            unclipped = ratio * advantage
            clipped = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * advantage
            kl = transition_kl(mean, reference_mean[part], std)
            loss = (-torch.minimum(unclipped, clipped) + cfg.reference_strength * kl).sum() / len(x)
            require_finite("GRPO loss", loss)
            loss.backward()
            total_loss += float(loss.detach())
            total_kl += float(kl.detach().sum()) / len(x)
            total_clipped += float((ratio.detach().sub(1).abs() > cfg.clip_ratio).sum()) / len(x)
            ratio_sum += float(ratio.detach().sum()) / len(x)
            ratio_squared += float(ratio.detach().square().sum()) / len(x)
        norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        require_finite("GRPO gradient", norm)
        optimizer.step()
        stats.append(
            {
                "loss": total_loss,
                "transition_kl": total_kl,
                "clip_fraction": total_clipped,
                "ratio_mean": ratio_sum,
                "ratio_std": max(0.0, ratio_squared - ratio_sum**2) ** 0.5,
                "gradient_norm": float(norm),
            }
        )
    return {
        **stats[-1],
        "reward_mean": float(values.mean()),
        "reward_std": float(values.std()),
        "optimizer_updates": cfg.ppo_epochs,
        "selected_transitions": len(x),
        "advantage_mean": float(advantages.mean()),
        "advantage_std": float(advantages.std(unbiased=False)),
        "active_group_fraction": float(
            (values.reshape(-1, cfg.group_size).std(1, unbiased=False) > 1e-6).float().mean()
        ),
        "policy_backward_calls": cfg.ppo_epochs * ((len(x) + microbatch - 1) // microbatch),
        "reference_backward_calls": 0,
    }
