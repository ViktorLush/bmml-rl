"""The discriminator of the AM baseline on ImageNet64 and the way it is called.

`D(x, y) = output(h(x)) + <h(x), e(y)> + b(y)` on the CLS token of the frozen DINOv2 ViT-B/14 (the image resized
bicubically to 224), the default head of Discriminator-Guided RL. It was trained in Stage 1 to tell the real
train images from the generations of the frozen U-ViT-M/4 of every class: logistic loss, Adam 1e-4, batch 512,
1 000 steps, R1 weight 0, the snapshot of step 1 000 is the reward. On held out images and fakes it reaches a
balanced accuracy of 0.964.

The weights are in `checkpoints/discriminator_dino_r1_step_1000.pt` of this repository (3.6 MB, 907 241
parameters). The encoder is the official DINOv2 ViT-B/14, `dinov2_vitb14_pretrain.pth` of the DINOv2 release,
its code is the `dinov2` folder of facebookresearch/dinov2 at commit `7764ea0`.

Use as the reward of AM or GRPO:

    head = load_head("checkpoints/discriminator_dino_r1_step_1000.pt", device)
    encoder = DinoV2RewardEncoder("<dinov2 repository>", "<dinov2_vitb14_pretrain.pth>", "vit_base", 224).to(device)
    reward = DiscriminatorReward(encoder, head)
    logits = reward(images, labels, microbatch=128)

`images` are in [-1, 1] of shape [batch, 3, 64, 64], `labels` are the class ids from 0 to 999 of the canonical
order of the project. Without the encoder the head alone scores feature vectors of 768 numbers:

    python scripts/author_replay/discriminator_dino.py --self-test
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class ProjectionDiscriminator(nn.Module):
    """D(x, y) = output(h(x)) + <h(x), e(y)> + b(y) with a linear h, the DRL default head."""

    def __init__(self, features, classes, hidden=512):
        super().__init__()
        self.hidden = nn.Linear(features, hidden)
        self.class_embedding = nn.Embedding(classes, hidden)
        self.class_bias = nn.Embedding(classes, 1)
        # Class terms start small so that every class begins near the same logit
        nn.init.normal_(self.class_embedding.weight, std=hidden**-0.5)
        nn.init.zeros_(self.class_bias.weight)
        self.output = nn.Linear(hidden, 1)

    def forward(self, features, labels):
        hidden = self.hidden(features.float())
        projection = (hidden * self.class_embedding(labels)).sum(1)
        return self.output(hidden).squeeze(1) + projection + self.class_bias(labels).squeeze(1)


def quantize_like_training(images):
    """Apply the fake cache's uint8 image grid before D scoring."""
    pixels = images.float().clamp(-1, 1).add(1).mul(127.5).round().clamp(0, 255)
    return pixels.div(127.5).sub(1)


def chunks(length, size):
    for start in range(0, length, size):
        yield slice(start, min(start + size, length))


def load_head(path, device):
    """The saved head, frozen for use as a reward."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("kind", "dino") != "dino":
        raise ValueError("This file is a head of another family")
    model = ProjectionDiscriminator(payload["features"], payload["classes"], payload["hidden"])
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def reward_values(head, encoder, images, labels):
    """Logits of the head for one batch of images."""
    return head(encoder(images), labels).float()


@torch.no_grad()
def score_logits(head, encoder, images, labels, microbatch):
    """Per image logit D(x, y), the fixed reward of the RL stage."""
    scores = []
    for part in chunks(len(images), microbatch):
        scores.append(reward_values(head, encoder, images[part], labels[part]))
    return torch.cat(scores)


class DiscriminatorReward:
    """`reward(images, labels, microbatch)` is the frozen logit of the discriminator on the uint8 grid."""

    def __init__(self, encoder, head):
        self.encoder, self.head = encoder, head

    @torch.no_grad()
    def __call__(self, images, labels, microbatch):
        return score_logits(self.head, self.encoder, quantize_like_training(images), labels, microbatch)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--head",
        default=str(
            Path(__file__).resolve().parents[2] / "checkpoints" / "discriminator_dino_r1_step_1000.pt"
        ),
    )
    parser.add_argument(
        "--self-test", action="store_true", help="score random feature vectors, no encoder needed"
    )
    parser.add_argument("--dinov2-repo", help="the folder of facebookresearch/dinov2")
    parser.add_argument("--dinov2-weights", help="dinov2_vitb14_pretrain.pth")
    parser.add_argument(
        "--features", help="a stored tensor of shape [images, 768] to score with the head alone"
    )
    parser.add_argument(
        "--labels", default="104", help="class ids of the images, one number or as many as images"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    head = load_head(args.head, device)
    if args.self_test:
        torch.manual_seed(0)
        features, labels = torch.randn(4, 768, device=device), torch.tensor([0, 104, 999, 104], device=device)
    elif args.features:
        features = torch.load(args.features, map_location=device, weights_only=True).float()
        labels = torch.tensor([int(value) for value in args.labels.split(",")], device=device)
        if len(labels) == 1:
            labels = labels.expand(len(features))
    else:
        if not (args.dinov2_repo and args.dinov2_weights):
            parser.error(
                "Give --features, or --self-test, or the encoder with --dinov2-repo and --dinov2-weights"
            )
        encoder = DinoV2RewardEncoder(args.dinov2_repo, args.dinov2_weights, "vit_base", 224).to(device)
        labels = torch.tensor([int(value) for value in args.labels.split(",")], device=device)
        features = encoder(torch.zeros(len(labels), 3, 64, 64, device=device))
    logits = head(features, labels)
    print(torch.stack([labels, logits], 1).to("cpu").tolist())


if __name__ == "__main__":
    main()
