"""Lean adjoint propagation and discrete Adjoint Matching."""

import time

import torch
from torch import nn

from distributional_rl.methods.transitions import reward_values, select_transitions
from distributional_rl.runtime.torch import chunks, require_finite, synchronize
from distributional_rl.samplers.ddpm import batch_means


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
