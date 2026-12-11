"""Frozen image rewards, reference statistics and first variations."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import frozen_networks
from .utils import chunks, file_hash, freeze, model_hash


def reward_values(reward, images, labels=None):
    """The reward of images, with the requested label of every image when the run is conditional."""
    return reward(images) if labels is None else reward(images, labels)


class Backbone(nn.Module):
    """Frozen ImageNet64 feature encoder and classifier.

    `forward(images)` are the unit CLS features of DINOv2 ViT-B/14, the space of the MMD and Gaussian rewards
    and of the evaluation. `logits(images)` are the logits over the ImageNet classes of a ready classifier of
    `timm`. Every call runs in microbatches and keeps the graph, so the gradient of a reward reaches the images."""

    def __init__(self, encoder, classifier, microbatch):
        super().__init__()
        self.encoder = encoder
        self.net = classifier
        self.microbatch = microbatch
        self.feature_dim = self.encoder.feature_dim

    def forward(self, images):
        parts = [
            frozen_networks.unit(self.encoder(images[part])) for part in chunks(len(images), self.microbatch)
        ]
        return torch.cat(parts)

    def logits(self, images):
        return torch.cat([self.net(images[part]) for part in chunks(len(images), self.microbatch)])


def frozen_report(backbone, target_class, data):
    """What a ready classifier is and how often it names the target class on real images."""
    with torch.no_grad():

        def rate(images):
            return float((backbone.logits(images).argmax(1) == target_class).float().mean())

        return {
            "classifier": backbone.net.name,
            "model_sha256": model_hash(backbone.net),
            "input_size": backbone.net.size,
            "parameters": sum(parameter.numel() for parameter in backbone.net.parameters()),
            "trained_here": False,
            "target_class_rate_on_real_train": rate(data["target_x"]),
            "target_class_rate_on_real_holdout": rate(data["target_holdout_x"]),
        }


def fit_gaussian(z, ridge):
    z = z.detach().double()
    mean = z.mean(0)
    delta = z - mean
    covariance = delta.T @ delta / len(z)
    covariance = covariance + ridge * torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
    return {
        "mean": mean,
        "covariance": covariance,
        "precision": torch.linalg.inv(covariance),
        "logdet": torch.linalg.slogdet(covariance)[1],
    }


def gaussian_log_density(z, gaussian):
    delta = z.double() - gaussian["mean"]
    quadratic = torch.einsum("bi,ij,bj->b", delta, gaussian["precision"], delta)
    return (-0.5 * (quadratic + gaussian["logdet"] + z.shape[1] * math.log(2 * math.pi))).float()


def gaussian_kl(p, q):
    delta = p["mean"] - q["mean"]
    return 0.5 * (
        torch.trace(q["precision"] @ p["covariance"])
        + delta @ q["precision"] @ delta
        - len(delta)
        + q["logdet"]
        - p["logdet"]
    )


def kernel_matrix(x, y, bandwidths):
    """Gaussian kernels on the squared distance between features, one kernel per width."""
    distance = torch.cdist(x.float(), y.float()).square()
    return sum(torch.exp(-distance / (2 * bandwidth**2)) for bandwidth in bandwidths) / len(bandwidths)


def mmd_squared(x, y, bandwidths):
    xx, yy = kernel_matrix(x, x, bandwidths), kernel_matrix(y, y, bandwidths)
    xy = kernel_matrix(x, y, bandwidths)
    return (
        (xx.sum() - xx.diagonal().sum()) / (len(x) * (len(x) - 1))
        + (yy.sum() - yy.diagonal().sum()) / (len(y) * (len(y) - 1))
        - 2 * xy.mean()
    )


class Reward:
    def __init__(
        self,
        *,
        kind,
        features,
        target_x,
        discriminator,
        category_smoothing,
        covariance_ridge,
        mmd_bandwidths,
        target_class,
        num_classes,
        microbatch,
    ):
        self.kind, self.features, self.discriminator = kind, features, discriminator
        self.category_smoothing, self.covariance_ridge = category_smoothing, covariance_ridge
        self.mmd_bandwidths, self.microbatch = mmd_bandwidths, microbatch
        with torch.no_grad():
            self.target_z = torch.cat(
                [features(target_x[part]) for part in chunks(len(target_x), microbatch)]
            )
        self.target_gaussian = fit_gaussian(self.target_z, covariance_ridge)
        # The target of the categorical KL is the target class alone, smoothed.
        self.target_probabilities = torch.zeros(num_classes, device=self.target_z.device)
        self.target_probabilities[target_class] = 1
        self.target_probabilities = self.smooth(self.target_probabilities)
        self.current_z = None
        self.current_gaussian = None
        self.current_probabilities = None
        self.scale = 1.0

    def smooth(self, probabilities):
        epsilon = self.category_smoothing
        return (1 - epsilon) * probabilities + epsilon / len(probabilities)

    @torch.no_grad()
    def refresh(self, images):
        self.current_z = torch.cat(
            [self.features(images[part]) for part in chunks(len(images), self.microbatch)]
        )
        self.current_gaussian = fit_gaussian(self.current_z, self.covariance_ridge)
        # The class probabilities of the buffer are needed by the categorical KL alone
        self.current_probabilities = None
        if self.kind == "catkl":
            probabilities = torch.cat(
                [
                    self.features.logits(images[part]).softmax(1)
                    for part in chunks(len(images), self.microbatch)
                ]
            ).mean(0)
            self.current_probabilities = self.smooth(probabilities)

    def raw(self, images, labels=None):
        if self.kind == "class":
            if labels is None or len(labels) != len(images):
                raise ValueError("The classifier reward needs the requested label of every image")
            return self.features.logits(images).log_softmax(1).gather(1, labels.view(-1, 1)).flatten()
        if self.kind == "catkl":
            probability = self.features.logits(images).softmax(1)
            direction = self.target_probabilities.log() - self.current_probabilities.log()
            return (1 - self.category_smoothing) * (probability * direction).sum(1)
        if self.kind == "disc":
            if labels is None or len(labels) != len(images):
                raise ValueError("The discriminator reward needs the requested label of every image")
            return self.discriminator(images, labels).flatten()
        z = self.features(images)
        if self.kind == "gkl":
            return gaussian_log_density(z, self.target_gaussian) - gaussian_log_density(
                z, self.current_gaussian
            )
        if self.kind == "mmd":
            return 2 * (
                kernel_matrix(z, self.target_z, self.mmd_bandwidths).mean(1)
                - kernel_matrix(z, self.current_z, self.mmd_bandwidths).mean(1)
            )
        raise ValueError(self.kind)

    def __call__(self, images, labels=None):
        return self.raw(images, labels) / self.scale

    def state_dict(self):
        return {
            "current_z": self.current_z,
            "current_gaussian": self.current_gaussian,
            "current_probabilities": self.current_probabilities,
            "scale": self.scale,
        }

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)


class FrozenDiscriminator(nn.Module):
    """The saved head of stage 1 on the DINOv2 features: `forward(images, labels)` is its logit.

    The call runs in microbatches and keeps the graph, so the logit can be the terminal reward of AM."""

    def __init__(self, encoder, head, microbatch):
        super().__init__()
        self.encoder, self.head = freeze(encoder), freeze(head)
        self.microbatch = microbatch
        self.eval()

    def forward(self, images, labels):
        parts = [
            frozen_networks.reward_values(self.head, self.encoder, images[part], labels[part])
            for part in chunks(len(images), self.microbatch)
        ]
        return torch.cat(parts)


def load_discriminator(cfg, features, device):
    """The frozen head of stage 1 of the AM baseline of the project, with the report of where it comes from."""
    head = frozen_networks.load_head(cfg.discriminator_head, device)
    report = {
        "source": Path(cfg.discriminator_head).name,
        "sha256": file_hash(cfg.discriminator_head),
        "parameters": sum(parameter.numel() for parameter in head.parameters()),
        "classes": head.class_embedding.num_embeddings,
        "frozen": True,
        "trained_here": False,
        "recipe": "stage 1 of the AM baseline on ImageNet64: real train images of every class against "
        "the fakes of the base model, logistic loss, Adam 1e-4, batch 512, 1000 steps, R1 weight 0",
        "complete": True,
    }
    return FrozenDiscriminator(encoder=features.encoder, head=head, microbatch=cfg.feature_microbatch).to(
        device
    ), report


@torch.no_grad()
def validate_discriminator(discriminator, holdout_x, fresh_fake, target_class):
    """The frozen discriminator on real holdout images and on fresh fakes of the base model, all of the class."""
    real_labels = torch.full((len(holdout_x),), target_class, dtype=torch.long, device=holdout_x.device)
    fake_labels = torch.full((len(fresh_fake),), target_class, dtype=torch.long, device=fresh_fake.device)
    real_logits = discriminator(holdout_x, real_labels).flatten()
    fake_logits = discriminator(fresh_fake, fake_labels).flatten()
    return {
        "holdout_real_count": len(real_logits),
        "fresh_fake_count": len(fake_logits),
        "balanced_accuracy": float(
            0.5 * ((real_logits > 0).float().mean() + (fake_logits < 0).float().mean())
        ),
        "balanced_bce": float(0.5 * (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean())),
        "mean_logit_real": float(real_logits.mean()),
        "mean_logit_fake": float(fake_logits.mean()),
    }


def build_reward(kind, features, target_x, cfg, discriminator):
    return Reward(
        kind=kind,
        features=features,
        target_x=target_x,
        discriminator=discriminator,
        category_smoothing=cfg.category_smoothing,
        covariance_ridge=cfg.covariance_ridge,
        mmd_bandwidths=cfg.mmd_bandwidths,
        target_class=cfg.target_class,
        num_classes=cfg.architecture["num_classes"],
        microbatch=cfg.feature_microbatch,
    )


class CalibratedObjective:
    """Combine class and distribution terms after calibrating each on the same base samples."""

    def __init__(self, components):
        self.components = components

    def __call__(self, images, labels):
        return sum(weight * component(images, labels) for weight, component in self.components)

    @property
    def needs_refresh(self):
        return any(component.kind in {"mmd", "gkl", "catkl"} for _, component in self.components)

    @property
    def scales(self):
        return {component.kind: component.scale for _, component in self.components}

    def refresh(self, images):
        for _, component in self.components:
            if component.kind in {"mmd", "gkl", "catkl"}:
                component.refresh(images)

    def state_dict(self):
        if len(self.components) == 1:
            return self.components[0][1].state_dict()
        return {component.kind: component.state_dict() for _, component in self.components}

    def load_state_dict(self, state):
        # The notebook stored a single calibrated term directly. Preserve that checkpoint schema.
        if len(self.components) == 1 and "scale" in state:
            self.components[0][1].load_state_dict(state)
            return
        for _, component in self.components:
            component.load_state_dict(state[component.kind])


@torch.no_grad()
def build_objective(cfg, features, discriminator, real, base_statistics, calibration, labels, microbatch):
    components = []
    for kind, weight in (("class", cfg.task_weight), (cfg.distribution, cfg.distribution_weight)):
        if weight == 0:
            continue
        component = build_reward(kind, features, real, cfg, discriminator)
        if kind in {"mmd", "gkl", "catkl"}:
            component.refresh(base_statistics)
        scores = torch.cat(
            [component.raw(calibration[part], labels[part]) for part in chunks(len(calibration), microbatch)]
        )
        component.scale = max(float(scores.std(unbiased=False)), cfg.calibration_floor)
        components.append((weight, component))
    return CalibratedObjective(components=components)
