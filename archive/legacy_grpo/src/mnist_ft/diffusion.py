"""Notebook DDPM transitions, extended with explicit class conditioning.

Likelihoods sum over pixels; deterministic final transitions never enter GRPO.
"""

from pathlib import Path
import contextlib
import torch
from diffusers import UNet2DModel, DDPMScheduler
from .utils import atomic_json, stream_seed


def amp_context(device, enabled=True):
    return (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if enabled and device.type == "cuda"
        else contextlib.nullcontext()
    )


def build_model(c):
    m = c["model"]
    kwargs = {
        k: m[k]
        for k in (
            "sample_size",
            "block_out_channels",
            "layers_per_block",
            "down_block_types",
            "up_block_types",
            "norm_num_groups",
            "attention_head_dim",
            "dropout",
        )
    }
    return UNet2DModel(
        in_channels=1,
        out_channels=1,
        num_class_embeds=m["num_classes"] if m["conditional"] else None,
        **kwargs,
    )


def build_scheduler(c):
    return DDPMScheduler(**c["scheduler"])


def save_pipeline(model, scheduler, path):
    path = Path(path)
    model.save_pretrained(path / "unet", safe_serialization=True)
    scheduler.save_pretrained(path / "scheduler")
    # Components are Diffusers-native; sampling is ours because DDPMPipeline.__call__ lacks class_labels.
    atomic_json(
        {
            "_class_name": "DDPMPipeline",
            "_diffusers_version": "0.35.2",
            "unet": ["diffusers", "UNet2DModel"],
            "scheduler": ["diffusers", "DDPMScheduler"],
        },
        path / "model_index.json",
    )


def load_pipeline(path, device, conditional=None):
    path = Path(path)
    model = UNet2DModel.from_pretrained(path / "unet", local_files_only=True, low_cpu_mem_usage=False).to(
        device
    )
    scheduler = DDPMScheduler.from_pretrained(path / "scheduler", local_files_only=True)
    if conditional is not None and (model.config.num_class_embeds is not None) != conditional:
        raise ValueError(
            "Checkpoint conditioning does not match config; unconditional weights are not silently converted"
        )
    if model.config.in_channels != 1 or model.config.out_channels != 1 or model.config.sample_size != 28:
        raise ValueError("Expected a 1-channel 28×28 MNIST UNet")
    if model.config.dropout != 0:
        raise ValueError("GRPO requires dropout=0 for matching old/current likelihoods")
    return model, scheduler


def model_epsilon(model, x, timestep, device, use_amp=True, class_labels=None):
    t = torch.as_tensor(timestep, device=device, dtype=torch.long)
    if t.ndim == 0:
        t = t.expand(len(x))
    with amp_context(device, use_amp):
        return model(x, t, class_labels=class_labels).sample.float()


def ddpm_posterior(
    model, scheduler, x_t, timestep, previous_timestep, device, use_amp=True, class_labels=None
):
    config = scheduler.config
    if config.prediction_type != "epsilon" or config.variance_type != "fixed_small" or config.thresholding:
        raise ValueError("Likelihood requires epsilon/fixed_small/no thresholding")
    t = torch.as_tensor(timestep, device=device, dtype=torch.long)
    prev = torch.as_tensor(previous_timestep, device=device, dtype=torch.long)
    if t.ndim == 0:
        t = t.expand(len(x_t))
    if prev.ndim == 0:
        prev = prev.expand(len(x_t))
    alpha_bar = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    alpha_t = alpha_bar[t].view(-1, 1, 1, 1)
    alpha_prev = torch.where(
        prev >= 0, alpha_bar[prev.clamp_min(0)], torch.ones_like(t, dtype=torch.float32)
    ).view(-1, 1, 1, 1)
    current_alpha = alpha_t / alpha_prev
    current_beta = 1 - current_alpha
    eps = model_epsilon(model, x_t, t, device, use_amp, class_labels)
    predicted_x0 = (x_t.float() - (1 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
    if config.clip_sample:
        predicted_x0 = predicted_x0.clamp(-float(config.clip_sample_range), float(config.clip_sample_range))
    beta_product = (1 - alpha_t).clamp_min(1e-20)
    mean = alpha_prev.sqrt() * current_beta / beta_product * predicted_x0
    mean = mean + current_alpha.sqrt() * (1 - alpha_prev) / beta_product * x_t.float()
    variance = ((1 - alpha_prev) / beta_product * current_beta).clamp_min(1e-20)
    return mean, variance


def transition_log_prob(next_sample, mean, variance):
    variance = torch.as_tensor(variance, device=mean.device, dtype=torch.float32)
    return (
        (
            -0.5
            * ((next_sample.float() - mean.float()).square() / variance + torch.log(2 * torch.pi * variance))
        )
        .flatten(1)
        .sum(1)
    )


def to_image01(x):
    return x.float().add(1).div(2).clamp(0, 1)


def to_model_space(x):
    return x.float().mul(2).sub(1)


def condition_labels(c, n, stream, group_size=1):
    if not c["model"]["conditional"]:
        return None
    if n % group_size:
        raise ValueError("Condition groups must divide sample count")
    generator = torch.Generator().manual_seed(stream_seed(c["seed"], stream))
    classes = torch.tensor(c["model"]["condition_classes"])
    return classes[torch.randint(len(classes), (n // group_size,), generator=generator)].repeat_interleave(
        group_size
    )


@torch.no_grad()
def sample_ddpm(
    model,
    scheduler,
    n,
    num_steps,
    device,
    seed,
    batch_size=128,
    record_trajectory=False,
    class_labels=None,
    use_amp=True,
):
    if n < 1 or not 2 <= num_steps <= scheduler.config.num_train_timesteps:
        raise ValueError("Invalid sample count or denoising step count")
    was_training = model.training
    model.eval()
    scheduler.set_timesteps(num_steps, device=device)
    times = [int(v) for v in scheduler.timesteps.cpu().tolist()]
    if times[-1] != 0:
        raise ValueError("Leading scheduler must finish at t=0")
    conditional = model.config.num_class_embeds is not None
    if conditional != (class_labels is not None):
        raise ValueError("class_labels are required exactly for conditional models")
    if class_labels is not None and len(class_labels) != n:
        raise ValueError("One class label per sample required")
    generator = torch.Generator(device=device).manual_seed(seed)
    all_images, records = [], []
    try:
        for begin in range(0, n, batch_size):
            batch = min(batch_size, n - begin)
            labels = class_labels[begin : begin + batch].to(device) if conditional else None
            x = torch.randn((batch, 1, 28, 28), generator=generator, device=device)
            for position, t in enumerate(times):
                previous = times[position + 1] if position + 1 < len(times) else -1
                mean, variance = ddpm_posterior(model, scheduler, x, t, previous, device, use_amp, labels)
                next_x = (
                    mean + variance.sqrt() * torch.randn(x.shape, generator=generator, device=device)
                    if previous >= 0
                    else mean
                )
                if record_trajectory and previous >= 0:
                    row = {
                        "x": x.float().cpu(),
                        "next": next_x.float().cpu(),
                        "t": torch.full((batch,), t, dtype=torch.long),
                        "previous_t": torch.full((batch,), previous, dtype=torch.long),
                        "old_logp": transition_log_prob(next_x, mean, variance).float().cpu(),
                        "trajectory_id": torch.arange(begin, begin + batch),
                    }
                    if conditional:
                        row["class_labels"] = labels.cpu()
                    records.append(row)
                x = next_x
            all_images.append(x.clamp(-1, 1).float().cpu())
    finally:
        model.train(was_training)
    trajectory = {k: torch.cat([r[k] for r in records]) for k in records[0]} if records else None
    return torch.cat(all_images), trajectory
