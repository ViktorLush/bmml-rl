"""The frozen networks of the earlier ImageNet64 runs of the project, as the notebook on one class calls them.

The blocks are verbatim copies of the package of the project (`imagenet64_rl`), so that the notebook runs from
this folder alone: the U-ViT-M/4 behind its checkpoint, the CLS features of the official DINOv2 ViT-B/14, the
projection head of Discriminator-Guided RL with its saved weights of stage 1, a ready ImageNet classifier of
`timm`, and the unit features with the median kernel width of the class conditional MMD. The functions put the
repository of U-ViT (`libs.uvit`) or of dinov2 (`dinov2.hub.backbones`) on the path and read the weights from
the files they are given. Every network is frozen, the forward passes keep the graph to the image.
"""

import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def math_attention():
    """One attention kernel for every image, and the double backward that the R1 penalty needs."""
    if hasattr(torch.nn, "attention"):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel(SDPBackend.MATH)
    return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)


class DinoV2RewardEncoder(nn.Module):
    """Official DINOv2 ViT-L/14 or ViT-B/14 CLS token on [-1, 1] images resized bicubically."""

    def __init__(self, repo, weights, arch="vit_large", size=224, dtype=torch.bfloat16):
        super().__init__()
        sys.path.insert(0, str(Path(repo).resolve()))
        from dinov2.hub.backbones import _make_dinov2_model
        self.net = _make_dinov2_model(arch_name=arch, pretrained=False)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net.eval().requires_grad_(False)
        self.arch = arch
        self.feature_dim = self.net.embed_dim
        self.size = size
        self.dtype = dtype
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

    def forward(self, images):
        """CLS features of one batch. Gradients reach the image when the caller keeps a graph."""
        pixels = (images.float().clamp(-1, 1) + 1) / 2
        pixels = F.interpolate(pixels, size=(self.size, self.size), mode="bicubic", align_corners=False)
        mean = pixels.new_tensor(self.mean)[None, :, None, None]
        std = pixels.new_tensor(self.std)[None, :, None, None]
        precision = torch.autocast("cuda", dtype=self.dtype) if images.is_cuda else nullcontext()
        # Real and generated images must go through identical arithmetic
        with precision, math_attention():
            return self.net((pixels - mean) / std).float()


def unit(features):
    """Features on the unit sphere, so that one kernel width serves every class."""
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def median_bandwidth(real, classes=200):
    """Median distance between the unit features of two real images of one class, the usual width of the kernel.

    Classes with a single image have no pair to measure, a data set of such classes alone gets the width 1."""
    generator = torch.Generator().manual_seed(0)
    names = [name for name, value in real.items() if len(value) > 1]
    if not names:
        return 1.0
    order = torch.randperm(len(names), generator=generator)[:classes].tolist()
    distances = []
    for name in order:
        features = real[names[name]][:64]
        pairs = torch.triu(torch.ones(len(features), len(features), dtype=torch.bool, device=features.device), 1)
        distances.append(torch.cdist(features, features)[pairs])
    return float(torch.cat(distances).median())


class ProjectionDiscriminator(nn.Module):
    """D(x, y) = output(h(x)) + <h(x), e(y)> + b(y) with a linear h, the DRL default head."""

    def __init__(self, features, classes, hidden=512):
        super().__init__()
        self.hidden = nn.Linear(features, hidden)
        self.class_embedding = nn.Embedding(classes, hidden)
        self.class_bias = nn.Embedding(classes, 1)
        # Class terms start small so that every class begins near the same logit
        nn.init.normal_(self.class_embedding.weight, std=hidden ** -0.5)
        nn.init.zeros_(self.class_bias.weight)
        self.output = nn.Linear(hidden, 1)

    def forward(self, features, labels):
        hidden = self.hidden(features.float())
        projection = (hidden * self.class_embedding(labels)).sum(1)
        return self.output(hidden).squeeze(1) + projection + self.class_bias(labels).squeeze(1)


def load_head(path, device):
    """The saved head of the DINOv2 family, frozen for use as a reward."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("kind", "dino") != "dino":
        raise ValueError("This file is a head of another family")
    model = ProjectionDiscriminator(payload["features"], payload["classes"], payload["hidden"])
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def reward_values(head, encoder, images, labels):
    """Logits of the head for one batch of images. The graph stays, so a reward can reach the images."""
    return head(encoder(images), labels).float()


class ClassClassifier(nn.Module):
    """A ready classifier of `timm` and the log probability of the class of an image under it.

    The images of 64 pixels go from the [-1, 1] scale of the sampler to the input size of the classifier with
    the interpolation of its configuration, then through its mean and standard deviation."""

    def __init__(self, name="eva02_base_patch14_448.mim_in22k_ft_in1k"):
        super().__init__()
        # `timm` is a dependency of the arms on the class alone, the arm of the pilot runs without it
        import timm
        from timm.data import resolve_model_data_config

        self.name = name
        self.net = timm.create_model(name, pretrained=True).eval().requires_grad_(False)
        settings = resolve_model_data_config(self.net)
        self.size = settings["input_size"][-1]
        self.interpolation = settings["interpolation"]
        self.register_buffer("mean", torch.tensor(settings["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(settings["std"]).view(1, 3, 1, 1))

    def forward(self, images):
        pixels = F.interpolate((images.float().clamp(-1, 1) + 1) / 2, size=(self.size, self.size), mode=self.interpolation,
                               antialias=True, align_corners=False)
        # Half precision of the card for speed, the log probabilities come out in float32
        context = torch.autocast("cuda", dtype=torch.bfloat16) if images.is_cuda else nullcontext()
        with context:
            return self.net((pixels - self.mean) / self.std).float()

    @torch.no_grad()
    def log_prob(self, images, labels, microbatch):
        """Log probability of the label of every image, the images arrive on the uint8 grid of the real data."""
        return torch.cat([self(part).log_softmax(-1).gather(1, part_labels[:, None]).flatten()
                          for part, part_labels in zip(images.split(microbatch), labels.split(microbatch))])

    def describe(self):
        return {"classifier": self.name, "input_size": self.size, "parameters": sum(parameter.numel() for parameter in self.net.parameters())}


def load_uvit(repo, checkpoint, device, trainable=False):
    sys.path.insert(0, str(Path(repo).resolve()))
    from libs.uvit import UViT
    net = UViT(
        img_size=64,
        patch_size=4,
        embed_dim=768,
        depth=16,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=False,
        mlp_time_embed=False,
        num_classes=1000,
        use_checkpoint=trainable,
    )
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    state = {key.removeprefix("module."): value for key, value in state.items()}
    net.load_state_dict(state, strict=True)
    return net.to(device).eval().requires_grad_(trainable)
