"""Tensor batching and numerical checks for diffusion training."""

import torch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def require_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite {name}; run is not complete")


def chunks(length, size):
    return (slice(i, min(i + size, length)) for i in range(0, length, size))
