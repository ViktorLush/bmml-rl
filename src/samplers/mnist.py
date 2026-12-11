"""AM-source stochastic DDPM, shared by every method, with a frozen terminal decoder."""

from pathlib import Path

import torch

from distributional_rl.runtime.mnist import atomic_json, freeze, model_hash
from distributional_rl.samplers.ddpm import GaussianDDPMSampler
from distributional_rl.samplers.ddpm import batch_means as batch_means
from distributional_rl.samplers.ddpm import normal_log_prob as normal_log_prob
from distributional_rl.samplers.ddpm import transition_kl as transition_kl


def epsilon_prediction(net, x, t, labels=None):
    """The noise the network predicts, with the class labels of the images when the network is conditional."""
    if labels is None:
        return net(x, t, return_dict=False)[0].float()
    return net(x, t, class_labels=labels, return_dict=False)[0].float()


class DDPMSampler(GaussianDDPMSampler):
    def __init__(self, config, steps, device, clip_x0):
        if config.get("trained_betas") is not None:
            betas = torch.tensor(config["trained_betas"], dtype=torch.float64)
        elif config["beta_schedule"] == "linear":
            betas = torch.linspace(
                config["beta_start"], config["beta_end"], config["num_train_timesteps"], dtype=torch.float64
            )
        else:
            raise ValueError("Source beta schedule must be linear")
        abar = (1 - betas).cumprod(0).float().to(device)
        times = torch.linspace(len(betas) - 1, 0, steps).round().long().to(device)
        super().__init__(
            abar=abar,
            times=times,
            image_shape=(1, 28, 28),
            device=device,
            clip_x0=clip_x0,
            epsilon_prediction=epsilon_prediction,
        )


def load_reference(path, device):
    import json

    from diffusers import UNet2DModel

    path = Path(path)
    if not (path / "unet/config.json").is_file():
        raise FileNotFoundError(f"Expected Diffusers components at {path}/unet and {path}/scheduler")
    model = (
        UNet2DModel.from_pretrained(path / "unet", local_files_only=True, low_cpu_mem_usage=False)
        .float()
        .to(device)
    )
    if model.config.num_class_embeds != 10 or not isinstance(model.class_embedding, torch.nn.Embedding):
        raise ValueError(
            "A conditional DDPM with ten trained class embeddings is required; unconditional weights are not converted"
        )
    if (model.config.in_channels, model.config.out_channels, model.config.sample_size) != (1, 1, 28):
        raise ValueError("Expected 1×28×28 MNIST DDPM")
    if model.config.dropout != 0:
        raise ValueError("Matching rollout likelihoods require a dropout-free policy")
    schedule = json.loads((path / "scheduler/scheduler_config.json").read_text())
    if schedule.get("_class_name", "DDPMScheduler") != "DDPMScheduler":
        raise ValueError("Expected a DDPM scheduler configuration")
    steps = schedule.get("num_train_timesteps")
    if not isinstance(steps, int) or steps < 2:
        raise ValueError("Invalid scheduler num_train_timesteps")
    if schedule.get("trained_betas") is None:
        if schedule.get("beta_schedule") != "linear":
            raise ValueError("Source beta schedule must be linear")
        betas = torch.linspace(schedule["beta_start"], schedule["beta_end"], steps, dtype=torch.float64)
    else:
        betas = torch.as_tensor(schedule["trained_betas"], dtype=torch.float64)
    if betas.shape != (steps,) or not torch.isfinite(betas).all() or not ((betas > 0) & (betas < 1)).all():
        raise ValueError("Scheduler betas must be finite probabilities with the declared length")
    if (
        schedule.get("prediction_type") != "epsilon"
        or schedule.get("variance_type") != "fixed_small"
        or schedule.get("thresholding", False)
    ):
        raise ValueError("Sampler requires epsilon prediction, fixed_small variance and no thresholding")
    return freeze(model), schedule


def balanced_labels(count, classes, device):
    names = torch.tensor(classes, device=device)
    return names[torch.arange(count, device=device) % len(names)]


def rollout_labels(c, iteration, device):
    # Across five iterations: 4 groups × 5 iterations = 4 groups per class.
    names = torch.tensor(c.model["target_classes"], device=device)
    group_ids = (
        torch.arange(c.training["groups"], device=device) + (iteration - 1) * c.training["groups"]
    ) % len(names)
    return names[group_ids].repeat_interleave(c.training["group_size"])


def sampler_manifest(sampler, reference_hash, schedule):
    return {
        "protocol": "am_stochastic_ddpm_v2",
        "timesteps": sampler.times.cpu().tolist(),
        "clip_x0": sampler.clip_x0,
        "precision": "float32",
        "prediction_type": "epsilon",
        "variance_type": "fixed_small",
        "terminal_decoder": "frozen_reference_UNet_t0",
        "reference_model_sha256": reference_hash,
        "reference_checkpoint_identifier": "sha256:" + reference_hash,
        "scheduler": schedule,
        "requires_reference_weights_for_inference": True,
        "entry_point": "distributional_rl.samplers.mnist.infer_export",
    }


def export_model(model, base, sampler, schedule, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder / "unet", safe_serialization=True)
    atomic_json(sampler_manifest(sampler, model_hash(base), schedule), folder / "sampler_manifest.json")


def infer_export(folder, reference_path, labels, seed, microbatch=128, device="cuda:0"):
    """Inference for exports: verifies and uses the frozen source, not a standard DDPMPipeline."""
    import json

    from diffusers import UNet2DModel

    from distributional_rl.runtime.mnist import isolated_rng

    device = torch.device(device)
    folder = Path(folder)
    base, schedule = load_reference(reference_path, device)
    manifest = json.loads((folder / "sampler_manifest.json").read_text())
    if model_hash(base) != manifest["reference_model_sha256"]:
        raise ValueError("Wrong frozen decoder/reference checkpoint")
    sampler = DDPMSampler(schedule, len(manifest["timesteps"]), device, manifest["clip_x0"])
    if sampler.times.cpu().tolist() != manifest["timesteps"]:
        raise ValueError("Sampler grid does not match the export")
    net = UNet2DModel.from_pretrained(folder / "unet", local_files_only=True).float().to(device)
    with isolated_rng(seed):
        return sampler.sample(net, base, len(labels), microbatch, labels=labels.to(device))
