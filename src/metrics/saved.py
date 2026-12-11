"""Use the same reference features and metric definitions as online evaluation."""

import json
from pathlib import Path

import numpy as np
import torch


def _mnist(recipe, samples):
    from distributional_rl.config.mnist import build_config
    from distributional_rl.evaluation.mnist import common_metrics
    from distributional_rl.runtime.mnist import json_safe, load_checkpoint, setup_device, sha256, signature
    from distributional_rl.training.mnist_preparation import verify_shared

    cfg = build_config(recipe)
    manifest = verify_shared(cfg)
    completion = json.loads((samples.parent / "completion.json").read_text())
    if completion["contract"]["shared"] != signature(manifest):
        raise ValueError("The samples and the reference features belong to different MNIST preparations")
    device = setup_device(cfg)
    reference = load_checkpoint(Path(cfg.output) / "shared/reference_features.pt", device)

    def array(name):
        file = samples / name
        if sha256(file) != completion["files"][f"samples/{name}"]:
            raise ValueError(f"MNIST evaluation artifact changed: {file}")
        return torch.from_numpy(np.load(file, allow_pickle=False)).to(device)

    metrics, _ = common_metrics(
        cfg, array("features.npy"), array("condition_labels.npy"), array("generated_images.npy"), reference
    )
    return json_safe(metrics)


def _imagenet(recipe, samples):
    from distributional_rl.config.imagenet import build_config
    from distributional_rl.data.wallaby import load_wallaby
    from distributional_rl.evaluation.imagenet import score_images
    from distributional_rl.samplers.imagenet import condition_labels
    from distributional_rl.training.imagenet import build_backbone, build_encoder, resolve_bandwidth

    cfg = build_config(recipe)
    images = torch.load(samples, map_location="cpu", weights_only=True)
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1:] != (3, 64, 64):
        raise ValueError("Expected a tensor of ImageNet64 samples [N, 3, 64, 64]")
    if len(images) < 2 or not torch.is_floating_point(images) or not torch.isfinite(images).all():
        raise ValueError("ImageNet evaluation requires at least two finite floating-point images")
    if images.min() < -1 or images.max() > 1:
        raise ValueError("Expected ImageNet64 samples on the sampler scale [-1, 1]")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data, _ = load_wallaby(cfg, device)
    evaluator = build_backbone(
        encoder=build_encoder(cfg, device),
        classifier_name=cfg.evaluator_classifier,
        microbatch=cfg.feature_microbatch,
        device=device,
    )
    resolve_bandwidth(cfg, evaluator, data)
    requested = condition_labels(cfg, len(images), device)
    return score_images(images.to(device), requested, evaluator, data, cfg, cfg.feature_microbatch)


@torch.no_grad()
def score(recipe, samples):
    dataset = recipe["data"]["name"]
    if dataset == "mnist":
        return _mnist(recipe, samples)
    if dataset == "imagenet":
        return _imagenet(recipe, samples)
    raise ValueError(f"Unknown dataset {dataset!r}")
