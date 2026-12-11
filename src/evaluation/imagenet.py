"""Paired baseline and fine-tuned model evaluation."""

import math
import time

import numpy as np
import torch

from distributional_rl.metrics.imagenet import fit_gaussian, gaussian_kl, mmd_squared
from distributional_rl.runtime.imagenet import atomic_json, atomic_torch, chunks, isolated_rng, synchronize
from distributional_rl.samplers.imagenet import condition_labels


@torch.no_grad()
def encode_batch(features, images, microbatch):
    return torch.cat([features(images[part]) for part in chunks(len(images), microbatch)])


def save_image_grid(images, path):
    import matplotlib.pyplot as plt

    images = images[:64].detach().cpu().clamp(-1, 1)
    columns = 8
    rows = math.ceil(len(images) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for index, ax in enumerate(axes.flat):
        ax.axis("off")
        if index < len(images):
            ax.imshow((images[index].permute(1, 2, 0) + 1) / 2, vmin=0, vmax=1)
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def mmd_evaluation_reference(target, limit, seed):
    """Real images for the MMD of the evaluation: as many as the evaluation sample, a fixed seeded choice."""
    if len(target) < 2:
        raise ValueError("MMD evaluation requires at least two reference images")
    count = min(limit, len(target))
    positions = np.sort(np.random.default_rng(seed).choice(len(target), count, replace=False))
    return target[torch.as_tensor(positions, device=target.device)]


@torch.no_grad()
def nearest_distance(query, reference, *, microbatch):
    return torch.cat(
        [torch.cdist(query[part], reference).amin(1) for part in chunks(len(query), microbatch)]
    ).mean()


@torch.no_grad()
def score_images(images, requested, evaluator, data, cfg, microbatch):
    z = encode_batch(evaluator, images, microbatch)
    target = encode_batch(evaluator, data["target_holdout_x"], microbatch)
    train = encode_batch(evaluator, data["target_x"], microbatch)
    mmd_target = mmd_evaluation_reference(target, cfg.mmd_reference_limit, cfg.mmd_reference_seed)
    probabilities = torch.cat(
        [evaluator.logits(images[part]).softmax(1) for part in chunks(len(images), microbatch)]
    )
    labels = probabilities.argmax(1)
    mean_probabilities = probabilities.mean(0)
    # Every image was asked for the target class, the share is its rate under the evaluator
    selected = labels == cfg.target_class
    within_class_variance = None
    if selected.sum() >= 2:
        within_class_variance = float(z[selected].var(0, unbiased=False).sum())
    return {
        "sample_count": len(images),
        "gaussian_feature_kl": float(
            gaussian_kl(fit_gaussian(z, cfg.covariance_ridge), fit_gaussian(target, cfg.covariance_ridge))
        ),
        "mmd2_unbiased": float(mmd_squared(z, mmd_target, cfg.mmd_bandwidths)),
        "mmd_generated_count": len(z),
        "mmd_reference_count": len(mmd_target),
        "mmd_reference_seed": cfg.mmd_reference_seed,
        "target_class_rate": float(selected.float().mean()),
        "conditioning_accuracy": float((labels == requested).float().mean()),
        "mean_target_probability": float(mean_probabilities[cfg.target_class]),
        "mean_classifier_confidence": float(probabilities.amax(1).mean()),
        "feature_variance_trace": float(z.var(0, unbiased=False).sum()),
        "target_class_feature_variance_trace": within_class_variance,
        "nearest_train_feature_distance": float(
            nearest_distance(z, train, microbatch=cfg.nearest_distance_microbatch)
        ),
        "nearest_holdout_feature_distance": float(
            nearest_distance(z, target, microbatch=cfg.nearest_distance_microbatch)
        ),
        "reward_holdout_is_independent_of_pretraining": False,
    }


@torch.no_grad()
def evaluate(net, base, sampler, evaluator, data, cfg, microbatch, folder, iteration, updates):
    started = time.perf_counter()
    with isolated_rng(cfg.eval_seed):
        requested = condition_labels(cfg, cfg.eval_size, sampler.device)
        images = sampler.sample(net, base, cfg.eval_size, microbatch, labels=requested)
    report = score_images(images, requested, evaluator, data, cfg, microbatch)
    report.update(
        iteration=iteration,
        optimizer_updates=updates,
        eval_seed=cfg.eval_seed,
        sampler_steps=cfg.sampler_steps,
    )
    synchronize(sampler.device)
    report["seconds"] = time.perf_counter() - started
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{iteration:05d}"
    save_image_grid(images, folder / f"{stem}.png")
    atomic_torch(folder / f"{stem}_samples.pt", images.cpu())
    # Include metrics, image export and serialization in the evaluation cost.
    report["seconds"] = time.perf_counter() - started
    atomic_json(folder / f"{stem}.json", report)
    print(
        {
            key: report[key]
            for key in [
                "iteration",
                "optimizer_updates",
                "gaussian_feature_kl",
                "mmd2_unbiased",
                "target_class_rate",
            ]
        }
    )
    return report


def plot_results(root, reports):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    keys = ["gaussian_feature_kl", "mmd2_unbiased", "target_class_rate"]
    for report in reports:
        if not report.get("complete"):
            continue
        points = report["evaluations"]
        for ax, key in zip(axes, keys):
            pairs = [(point["optimizer_updates"], point[key]) for point in points if point[key] is not None]
            if pairs:
                ax.plot(*zip(*pairs), marker="o", label=f"{report['method']}, seed {report['seed']}")
            ax.set_xlabel("Actual optimizer updates")
            ax.set_ylabel(key)
    for ax in axes:
        if ax.lines:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "metrics.png", dpi=140)
    plt.close(fig)
