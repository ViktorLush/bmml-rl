"""Supervised denoising with the pretrained diffusion schedule."""

import torch
from torch import nn
from torch.nn import functional as F

from distributional_rl.runtime.torch import chunks, require_finite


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
