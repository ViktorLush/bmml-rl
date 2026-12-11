"""AM-source stochastic DDPM, shared by every method, with a frozen terminal decoder."""

from pathlib import Path
import math
import torch
from .utils import chunks, require_finite, freeze, model_hash, atomic_json


def epsilon_prediction(net, x, t, labels=None):
    """The noise the network predicts, with the class labels of the images when the network is conditional."""
    if labels is None:
        return net(x, t, return_dict=False)[0].float()
    return net(x, t, class_labels=labels, return_dict=False)[0].float()


class DDPMSampler:
    def __init__(self, config, steps, device, clip_x0=True):
        if config.get("trained_betas") is not None:
            betas = torch.tensor(config["trained_betas"], dtype=torch.float64)
        elif config["beta_schedule"] == "linear":
            betas = torch.linspace(
                config["beta_start"], config["beta_end"], config["num_train_timesteps"], dtype=torch.float64
            )
        else:
            raise ValueError("Source beta schedule must be linear")
        self.abar = (1 - betas).cumprod(0).float().to(device)
        self.times = torch.linspace(len(betas) - 1, 0, steps).round().long().to(device)
        if not (self.times[:-1] > self.times[1:]).all():
            raise ValueError("Sampling timesteps must be strictly decreasing")
        self.clip_x0 = clip_x0
        self.device = device
        self.steps = steps
        self.num_actions = steps - 1
        self.coefficients = []
        for t, previous in zip(self.times[:-1], self.times[1:]):
            a, ap = self.abar[t], self.abar[previous]
            alpha = a / ap
            beta = 1 - alpha
            variance = (1 - ap) / (1 - a) * beta
            if variance <= 0:
                raise ValueError("A trainable transition has zero variance")
            self.coefficients.append(
                (ap.sqrt() * beta / (1 - a), alpha.sqrt() * (1 - ap) / (1 - a), variance.sqrt())
            )
        self.coefficient_tensor = torch.stack([torch.stack(row) for row in self.coefficients])

    def mean_std(self, net, x, k, labels=None):
        t = self.times[k]
        epsilon = epsilon_prediction(net, x, t, labels)
        a = self.abar[t]
        x0 = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
        if self.clip_x0:
            x0 = x0.clamp(-1, 1)
        c0, cx, std = self.coefficients[k]
        return c0 * x0 + cx * x, std

    def decode(self, base, x, labels=None):
        t = self.times[-1]
        a = self.abar[t]
        epsilon = epsilon_prediction(base, x, t, labels)
        return ((x - (1 - a).sqrt() * epsilon) / a.sqrt()).clamp(-1, 1)

    @torch.no_grad()
    def sample(self, net, base, count, microbatch, keep_trajectory=False, labels=None):
        net.eval()
        if labels is not None and len(labels) != count:
            raise ValueError("One label per sampled image is required")
        pieces = []
        # Generate the same random inputs regardless of physical microbatch size.
        initial = torch.randn(count, 1, 28, 28, device=self.device)
        innovations = torch.randn(count, self.num_actions, 1, 28, 28, device=self.device)
        for part in chunks(count, microbatch):
            x = initial[part]
            states, old_logps = [], []
            for k in range(self.num_actions):
                mean, std = self.mean_std(net, x, k, None if labels is None else labels[part])
                next_x = mean + std * innovations[part, k]
                if keep_trajectory:
                    states.append(x)
                    old_logps.append(normal_log_prob(next_x, mean, std))
                x = next_x
            images = self.decode(base, x, None if labels is None else labels[part])
            require_finite("samples", images)
            if keep_trajectory:
                states.append(x)
                pieces.append(
                    {
                        "states": torch.stack(states, 1),
                        "old_logps": torch.stack(old_logps, 1),
                        "images": images,
                        "labels": None if labels is None else labels[part],
                    }
                )
            else:
                pieces.append(images)
        if keep_trajectory:
            whole = {
                key: torch.cat([piece[key] for piece in pieces])
                for key in pieces[0]
                if pieces[0][key] is not None
            }
            return whole if labels is None else {**whole, "labels": labels}
        return torch.cat(pieces)


def normal_log_prob(value, mean, std):
    return (
        (
            -0.5 * ((value.float() - mean.float()) / std).square()
            - torch.log(std)
            - 0.5 * math.log(2 * math.pi)
        )
        .flatten(1)
        .sum(1)
    )


def transition_kl(mean, reference_mean, std):
    return 0.5 * ((mean - reference_mean) / std).square().flatten(1).sum(1)


def batch_means(net, sampler, x, step_ids, labels=None):
    # One physical batch can contain different times without changing the transitions.
    times = sampler.times[step_ids]
    epsilon = epsilon_prediction(net, x, times, labels)
    a = sampler.abar[times].view(-1, 1, 1, 1)
    x0 = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
    if sampler.clip_x0:
        x0 = x0.clamp(-1, 1)
    coefficients = sampler.coefficient_tensor[step_ids]
    c0, cx, std = [coefficients[:, index].view(-1, 1, 1, 1) for index in range(3)]
    return c0 * x0 + cx * x, std


def load_reference(path, device):
    from diffusers import UNet2DModel
    import json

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


def balanced_labels(count, classes=(5, 6, 7, 8, 9), device="cpu"):
    names = torch.tensor(classes, device=device)
    return names[torch.arange(count, device=device) % len(names)]


def rollout_labels(c, iteration, device):
    # Across five iterations: 4 groups × 5 iterations = 4 groups per class.
    names = torch.tensor(c.model["target_classes"], device=device)
    group_ids = (torch.arange(c.grpo["groups"], device=device) + (iteration - 1) * c.grpo["groups"]) % len(
        names
    )
    return names[group_ids].repeat_interleave(c.grpo["group_size"])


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
        "entry_point": "mnist_ft.diffusion.infer_export",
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
    from .utils import isolated_rng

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
