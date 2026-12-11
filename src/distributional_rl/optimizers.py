"""GRPO, lean Adjoint Matching and supervised fine-tuning on a Gaussian DDPM rollout."""

import time
import torch
from torch import nn
from torch.nn import functional as F
from .torch_utils import chunks, require_finite, synchronize
from .diffusion import normal_log_prob, transition_kl, batch_means


def reward_values(reward, images, labels=None):
    return reward(images, labels)


def group_advantages(rewards, group_size, normalization):
    grouped = rewards.reshape(-1, group_size)
    centered = grouped - grouped.mean(1, keepdim=True)
    std = grouped.std(1, unbiased=False, keepdim=True)
    if normalization == "group_std":
        centered = torch.where(std > 1e-6, centered / std.clamp_min(1e-6), torch.zeros_like(centered))
    elif normalization != "center":
        raise ValueError(normalization)
    return centered.flatten().detach()


def select_transitions(rollout, sampler, count):
    batch = len(rollout["images"])
    selected = torch.randperm(sampler.num_actions, device=sampler.device)[: min(count, sampler.num_actions)]
    sample_ids = torch.arange(batch, device=sampler.device).repeat_interleave(len(selected))
    step_ids = selected.repeat(batch)
    return sample_ids, step_ids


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


def lean_adjoints(base, sampler, rollout, reward, strength, microbatch, *, score=reward_values):
    states = rollout["states"]
    labels = rollout.get("labels")
    adjoints = torch.empty_like(states[:, :-1])
    reference_means = torch.empty_like(adjoints)
    for part in chunks(len(states), microbatch):
        with torch.enable_grad():
            terminal = states[part, -1].detach().requires_grad_(True)
            part_labels = None if labels is None else labels[part]
            cost = -score(reward, sampler.decode(base, terminal, part_labels), part_labels).sum() / strength
            a = torch.autograd.grad(cost, terminal)[0].detach()
        for k in range(sampler.num_actions - 1, -1, -1):
            with torch.enable_grad():
                x = states[part, k].detach().requires_grad_(True)
                mean, _ = sampler.mean_std(base, x, k, None if labels is None else labels[part])
                a = torch.autograd.grad(mean, x, grad_outputs=a, create_graph=False)[0].detach()
            require_finite("lean adjoint", a)
            adjoints[part, k] = a
            reference_means[part, k] = mean.detach()
    return adjoints.detach(), reference_means.detach()


def am_update(net, base, sampler, rollout, reward, optimizer, cfg, microbatch, *, score=reward_values):
    labels = rollout.get("labels")
    synchronize(sampler.device)
    adjoint_started = time.perf_counter()
    adjoints, reference_means = lean_adjoints(
        base, sampler, rollout, reward, cfg.reference_strength, microbatch, score=score
    )
    synchronize(sampler.device)
    adjoint_seconds = time.perf_counter() - adjoint_started
    sample_ids, step_ids = select_transitions(rollout, sampler, cfg.training_times)
    order = torch.argsort(step_ids)
    sample_ids, step_ids = sample_ids[order], step_ids[order]
    x = rollout["states"][sample_ids, step_ids].detach()
    a = adjoints[sample_ids, step_ids]
    ref = reference_means[sample_ids, step_ids]
    optimizer.zero_grad(set_to_none=True)
    total_loss, control_norm = 0.0, 0.0
    net.eval()
    for part in chunks(len(x), microbatch):
        mean, std = batch_means(
            net, sampler, x[part], step_ids[part], None if labels is None else labels[sample_ids[part]]
        )
        control = (mean - ref[part]) / std
        residual = control + std * a[part]
        loss = 0.5 * residual.square().flatten(1).sum(1).sum() / len(x)
        require_finite("AM loss", loss)
        loss.backward()
        total_loss += float(loss.detach())
        control_norm += float(control.detach().square().flatten(1).sum(1).sum()) / len(x)
    norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
    require_finite("AM gradient", norm)
    optimizer.step()
    with torch.no_grad():
        values = torch.cat(
            [
                score(reward, rollout["images"][part], None if labels is None else labels[part])
                for part in chunks(len(rollout["images"]), microbatch)
            ]
        )
    return {
        "loss": total_loss,
        "reward_mean": float(values.mean()),
        "reward_std": float(values.std()),
        "transition_kl": 0.5 * control_norm,
        "adjoint_rms": float(adjoints.square().mean().sqrt()),
        "optimizer_updates": 1,
        "control_norm": control_norm,
        "gradient_norm": float(norm),
        "adjoint_seconds": adjoint_seconds,
        "selected_transitions": len(x),
        "policy_backward_calls": (len(x) + microbatch - 1) // microbatch,
        "reference_backward_calls": ((len(rollout["images"]) + microbatch - 1) // microbatch)
        * (sampler.num_actions + 1),
    }


def sft_update(net, sampler, target_x, optimizer, batch_size, microbatch, grad_clip, target_y=None):
    selected = torch.randint(len(target_x), (batch_size,), device=target_x.device)
    if target_y is not None:
        target_y = target_y[selected]
    clean = target_x[selected]
    epsilon = torch.randn_like(clean)
    timesteps = torch.randint(len(sampler.abar), (batch_size,), device=target_x.device)
    a = sampler.abar[timesteps].view(-1, 1, 1, 1)
    noisy = a.sqrt() * clean + (1 - a).sqrt() * epsilon
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for part in chunks(batch_size, microbatch):
        prediction = sampler.epsilon_prediction(
            net, noisy[part], timesteps[part], None if target_y is None else target_y[part]
        )
        loss = F.mse_loss(prediction, epsilon[part], reduction="sum") / epsilon.numel()
        loss.backward()
        total += float(loss.detach())
    norm = nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    require_finite("SFT gradient", norm)
    optimizer.step()
    return {
        "loss": total,
        "optimizer_updates": 1,
        "gradient_norm": float(norm),
        "selected_transitions": batch_size,
        "policy_backward_calls": (batch_size + microbatch - 1) // microbatch,
        "reference_backward_calls": 0,
        "transition_kl": None,
    }
