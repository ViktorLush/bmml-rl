"""CPU correctness tests of the ImageNet64 notebook on toy networks. No weights, no GPU jobs."""

import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from configs import compose_recipe
from distributional_rl.config import imagenet as config
from distributional_rl.config.imagenet import ALLOWED_RUNS, validate_config
from distributional_rl.data.wallaby import load_inputs, read_split
from distributional_rl.evaluation.imagenet import evaluate
from distributional_rl.methods.imagenet import am_update, grpo_update, lean_adjoints
from distributional_rl.methods.sft import sft_update
from distributional_rl.metrics.imagenet import fit_gaussian, gaussian_kl, gaussian_log_density, kernel_matrix
from distributional_rl.models import imagenet as frozen_networks
from distributional_rl.models import uvit
from distributional_rl.rewards.imagenet import (
    FrozenDiscriminator,
    build_objective,
    build_reward,
    frozen_report,
    load_discriminator,
    validate_discriminator,
)
from distributional_rl.runtime.imagenet import (
    check_manifest,
    file_hash,
    freeze,
    isolated_rng,
    model_hash,
    seed_all,
)
from distributional_rl.samplers.ddpm import batch_means
from distributional_rl.samplers.imagenet import (
    DDPMSampler,
    condition_labels,
    epsilon_prediction,
    normal_log_prob,
    transition_kl,
)
from distributional_rl.training import imagenet as trainer
from distributional_rl.training.imagenet import run_method


def fixture_config(**changes):
    return replace(config.build_config(compose_recipe("train_midtrain_imagenet_grpo_mmd")), **changes)


torch.set_num_threads(2)

SHAPE = (3, 8, 8)
TARGET = 7
VP = {
    "schedule": "vp",
    "beta_min": 0.1,
    "beta_max": 20.0,
    "num_train_timesteps": 1000,
    "prediction_type": "epsilon",
    "timestep_spacing": "trailing",
    "image_shape": list(SHAPE),
}


class TinyUViT(nn.Module):
    """Noise prediction in the calling convention of the U-ViT: `net(x, t, y=labels)`."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.tensor(0.02))
        self.embedding = nn.Embedding(1000, 1)

    def forward(self, x, t, y=None):
        labels = torch.zeros(len(x), dtype=torch.long, device=x.device) if y is None else y
        return self.weight * x + self.bias + self.embedding(labels).view(-1, 1, 1, 1)


class ToyEncoder(nn.Module):
    """Features of an image on a fixed random projection, the part `FrozenDiscriminator` calls."""

    def __init__(self, dimension, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.projection = nn.Parameter(
            torch.randn(SHAPE[0] * SHAPE[1] * SHAPE[2], dimension, generator=generator), requires_grad=False
        )

    def forward(self, images):
        return images.flatten(1) @ self.projection


class ToyBackbone(nn.Module):
    """The interface of `Backbone` on fixed random projections: unit features and class logits."""

    def __init__(self, dimension=6, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed + 100)
        self.encoder = ToyEncoder(dimension, seed)
        self.head = nn.Parameter(torch.randn(dimension, 1000, generator=generator), requires_grad=False)
        self.microbatch = 3
        self.feature_dim = dimension

    def forward(self, images):
        return frozen_networks.unit(self.encoder(images))

    def logits(self, images):
        return self.forward(images) @ self.head


class LabelledReward:
    """A reward that reads the requested label, as every reward of the notebook does."""

    scale = 1.0

    def __call__(self, x, labels=None):
        if labels is None:
            raise AssertionError("The requested labels are missing")
        return x.flatten(1).mean(1) * (labels.float() - 500)


def toy_discriminator(dimension=6):
    return FrozenDiscriminator(
        ToyEncoder(dimension, 0), frozen_networks.ProjectionDiscriminator(dimension, 1000, 16), 3
    )


@pytest.fixture
def setup():
    seed_all(5)
    cfg = fixture_config(
        target_class=TARGET,
        rollout_size=4,
        group_size=2,
        sampler_steps=4,
        training_times=3,
        stats_size=8,
        eval_size=8,
        iterations=2,
        eval_every=1,
        save_every=1,
        max_microbatch=4,
        feature_microbatch=3,
        mmd_bandwidths=(0.5,),
    )
    device = torch.device("cpu")
    base = freeze(TinyUViT())
    sampler = DDPMSampler(**VP, steps=cfg.sampler_steps, device=device, clip_x0=True)
    images = torch.randn(24, *SHAPE).clamp(-1, 1)
    labels = torch.full((24,), TARGET, dtype=torch.long)
    data = {
        "target_x": images[:12],
        "target_y": labels[:12],
        "target_holdout_x": images[12:],
        "target_holdout_y": labels[12:],
        "train_x": images[:12],
        "train_y": labels[:12],
        "holdout_x": images[12:],
        "holdout_y": labels[12:],
    }
    return cfg, base, sampler, freeze(ToyBackbone()), freeze(ToyBackbone(seed=1)), data


def test_grid_and_transitions_follow_the_ddim_step_with_eta_one(setup):
    from diffusers import DDIMScheduler

    _, base, _, _, _, _ = setup
    labels = torch.full((3,), TARGET, dtype=torch.long)
    for steps in (100, 4):
        ours = DDPMSampler(**VP, steps=steps, device=torch.device("cpu"), clip_x0=False)
        # The scheduler as `project_scheduler` of the project sets it: trailing grid with offset 1, the VP schedule
        reference = DDIMScheduler(clip_sample=False, set_alpha_to_one=False, steps_offset=1)
        reference.config.timestep_spacing = "trailing"
        reference.set_timesteps(steps)
        clock = torch.arange(1000) / 999
        reference.alphas_cumprod = torch.exp(-0.1 * clock - 0.5 * (20.0 - 0.1) * clock.square())
        reference.final_alpha_cumprod = (1 + reference.alphas_cumprod[reference.timesteps[-1]]) / 2
        torch.testing.assert_close(ours.abar, reference.alphas_cumprod, rtol=1e-5, atol=0)
        assert ours.times.tolist() == reference.timesteps.tolist()
        assert ours.times[0] == 999 and ours.times[-1] == 1000 // steps - 1
        assert float(ours.abar[ours.times[-1]]) < 1
        x = torch.randn(3, *SHAPE)
        for k in range(ours.num_actions):
            mean, std = ours.mean_std(base, x, k, labels)
            timestep = int(ours.times[k])
            previous = reference.alphas_cumprod[timestep - 1000 // steps]
            current = reference.alphas_cumprod[timestep]
            variance = (1 - previous) / (1 - current) * (1 - current / previous)
            epsilon = epsilon_prediction(base, x, ours.times[k], labels)
            clean = (x - (1 - current).sqrt() * epsilon) / current.sqrt()
            expected = previous.sqrt() * clean + (1 - previous - variance).sqrt() * epsilon
            torch.testing.assert_close(mean, expected, rtol=1e-4, atol=5e-5)
            torch.testing.assert_close(
                torch.full_like(mean[:, 0, 0, 0], float(std)), variance.sqrt().expand(3), rtol=1e-4, atol=1e-5
            )
            following, _ = reference.step(
                epsilon, timestep, x, eta=1.0, variance_noise=torch.zeros_like(x), return_dict=False
            )
            torch.testing.assert_close(mean, following, rtol=1e-4, atol=5e-5)
        clean = reference.step(
            epsilon_prediction(base, x, ours.times[-1], labels), int(ours.times[-1]), x, return_dict=False
        )[1]
        torch.testing.assert_close(ours.decode(base, x, labels), clean.clamp(-1, 1), rtol=1e-4, atol=5e-5)


def test_grid_and_transitions_are_those_of_the_sampler_of_the_am_runs(setup):
    """The same check against `SOCSampler` of the project, the sampler of the earlier AM runs on ImageNet64."""
    pipeline = pytest.importorskip("imagenet64_rl.soc_am.pipeline")
    _, base, _, _, _, _ = setup
    labels = torch.full((2,), TARGET, dtype=torch.long)
    ours = DDPMSampler(**VP, steps=100, device=torch.device("cpu"), clip_x0=False)
    theirs = pipeline.SOCSampler(100)
    assert ours.times.tolist() == theirs.scheduler.timesteps.tolist()
    torch.testing.assert_close(ours.abar, theirs.scheduler.alphas_cumprod, rtol=1e-5, atol=0)
    x = torch.randn(2, *SHAPE)
    with torch.no_grad():
        for k in range(ours.num_actions):
            mean, std = ours.mean_std(base, x, k, labels)
            reference_mean, reference_std = theirs.mean_std(base, x, labels, torch.tensor([k, k]))
            torch.testing.assert_close(mean, reference_mean, rtol=1e-4, atol=5e-5)
            torch.testing.assert_close(torch.full((2,), float(std)), reference_std, rtol=1e-4, atol=1e-5)
        # The last step: the project scores the policy there, this notebook scores the frozen base
        policy_image, _ = theirs.mean_std(base, x, labels, torch.tensor([theirs.steps - 1] * 2))
    torch.testing.assert_close(ours.decode(base, x, labels), policy_image.clamp(-1, 1), rtol=1e-4, atol=5e-5)


def test_condition_labels_are_the_target_class(setup):
    cfg, _, sampler, _, _, _ = setup
    assert condition_labels(cfg, 7, sampler.device).tolist() == [TARGET] * 7
    assert condition_labels(cfg, 1, sampler.device).dtype == torch.long


def test_sampling_is_microbatch_invariant_and_ratios_are_one(setup):
    cfg, base, sampler, _, _, _ = setup
    labels = condition_labels(cfg, 4, sampler.device)
    with isolated_rng(100):
        first = sampler.sample(base, base, 4, 1, True, labels=labels)
    with isolated_rng(100):
        second = sampler.sample(base, base, 4, 4, True, labels=labels)
    for key in first:
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
    assert first["labels"].tolist() == [TARGET] * 4 and first["images"].shape == (4, *SHAPE)
    assert first["states"].shape == (4, cfg.sampler_steps, *SHAPE)
    for k in range(sampler.num_actions):
        mean, std = sampler.mean_std(base, first["states"][:, k], k, labels)
        logps = normal_log_prob(first["states"][:, k + 1], mean, std)
        torch.testing.assert_close((logps - first["old_logps"][:, k]).exp(), torch.ones(4))
        torch.testing.assert_close(transition_kl(mean, mean, std), torch.zeros(4))
    with pytest.raises(ValueError):
        sampler.sample(base, base, 4, 4, labels=labels[:3])
    with pytest.raises(ValueError):
        DDPMSampler(**VP, steps=7, device=torch.device("cpu"), clip_x0=False)


def test_gaussian_kl_directional_first_variation_with_ridge():
    torch.manual_seed(9)
    x, y = torch.randn(11, 3, dtype=torch.float64), torch.randn(9, 3, dtype=torch.float64) + 1
    weights = torch.full((len(x),), 1 / len(x), dtype=torch.float64, requires_grad=True)
    mean = (weights[:, None] * x).sum(0)
    covariance = (x - mean).T @ ((x - mean) * weights[:, None]) + 0.05 * torch.eye(3)
    p = {"mean": mean, "covariance": covariance, "logdet": torch.linalg.slogdet(covariance)[1]}
    q = fit_gaussian(y, 0.05)
    derivative = torch.autograd.grad(gaussian_kl(p, q), weights)[0]
    fitted_p = fit_gaussian(x, 0.05)
    reward = gaussian_log_density(x, q) - gaussian_log_density(x, fitted_p)
    # Constants cancel for zero-mass perturbations of a probability distribution.
    torch.testing.assert_close(
        derivative - derivative.mean(), -(reward - reward.mean()).double(), atol=2e-6, rtol=2e-6
    )


def test_kernel_width_is_the_median_distance_inside_the_class():
    torch.manual_seed(3)
    features = frozen_networks.unit(torch.randn(70, 5))
    limit = fixture_config().bandwidth_reference_limit
    assert limit == 64
    for reference_limit in (limit, 8):
        first = features[:reference_limit]
        pairs = torch.triu(torch.ones(len(first), len(first), dtype=torch.bool), 1)
        expected = float(torch.cdist(first, first)[pairs].median())
        assert frozen_networks.median_bandwidth(features, reference_limit=reference_limit) == expected
    assert frozen_networks.median_bandwidth(features[:1], reference_limit=limit) == 1.0
    with pytest.raises(ValueError):
        validate_config(fixture_config(bandwidth_reference_limit=1))


def test_mmd_first_variation(setup):
    cfg, _, _, features, _, _ = setup
    assert cfg.mmd_bandwidths == (0.5,)
    torch.manual_seed(11)
    x, y = frozen_networks.unit(torch.randn(8, 3)), frozen_networks.unit(torch.randn(9, 3))
    weights = torch.full((len(x),), 1 / len(x), requires_grad=True)
    xx = kernel_matrix(x, x, (0.5, 1.0))
    xy = kernel_matrix(x, y, (0.5, 1.0))
    objective = weights @ xx @ weights - 2 * (weights[:, None] * xy).sum() / len(y)
    gradient = torch.autograd.grad(objective, weights)[0]
    reward = 2 * xy.mean(1) - 2 * xx.mean(1)
    torch.testing.assert_close(gradient, -reward)
    # The kernel is the one of the project: exp(-distance squared / (2 bandwidth squared))
    torch.testing.assert_close(kernel_matrix(x, y, (0.5,)), torch.exp(-torch.cdist(x, y).square() / 0.5))


def test_categorical_kl_first_variation_includes_smoothing(setup):
    cfg, _, _, features, _, data = setup
    # Centering subtracts an O(1) constant from a small derivative. Check the
    # analytic identity in float64 rather than measuring float32 cancellation.
    features = features.double()
    target, current = data["target_x"].double(), data["target_holdout_x"].double()
    reward = build_reward("catkl", features, target, cfg, None)
    reward.refresh(current)
    probabilities = features.logits(current).softmax(1).detach()
    weights = torch.full(
        (len(probabilities),), 1 / len(probabilities), dtype=torch.float64, requires_grad=True
    )
    p = reward.smooth((weights[:, None] * probabilities).sum(0))
    objective = (p * (p.log() - reward.target_probabilities.log())).sum()
    gradient = torch.autograd.grad(objective, weights)[0]
    values = reward.raw(current)
    torch.testing.assert_close(gradient - gradient.mean(), -(values - values.mean()), atol=1e-10, rtol=1e-8)
    # The target is the target class alone, smoothed
    assert reward.target_probabilities[TARGET] == float(reward.target_probabilities.max())


@pytest.mark.parametrize("kind", ["class", "catkl", "gkl", "mmd", "disc"])
def test_reward_gradients_reach_images_and_not_frozen_weights(setup, kind):
    cfg, _, _, features, _, data = setup
    discriminator = toy_discriminator()
    reward = build_reward(kind, features, data["target_x"], cfg, discriminator)
    reward.refresh(data["target_holdout_x"])
    images = data["target_x"][:3].clone().requires_grad_(True)
    gradient = torch.autograd.grad(reward(images, data["target_y"][:3]).sum(), images)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert all(parameter.grad is None for parameter in features.parameters())
    assert all(parameter.grad is None for parameter in discriminator.parameters())
    assert not reward.current_z.requires_grad


def test_class_reward_is_the_log_probability_of_the_target_class(setup):
    cfg, _, _, features, _, data = setup
    reward = build_reward("class", features, data["target_x"], cfg, None)
    images, labels = data["target_x"][:3], data["target_y"][:3]
    expected = features.logits(images).log_softmax(1)[:, TARGET]
    torch.testing.assert_close(reward(images, labels), expected)
    with pytest.raises(ValueError):
        reward(images)
    with pytest.raises(ValueError):
        reward(images, labels[:2])


def test_grpo_and_am_update_only_policy(setup):
    cfg, base, sampler, features, _, data = setup
    base_hash, feature_hash = model_hash(base), model_hash(features)
    for kind, update in [("gkl", grpo_update), ("mmd", am_update)]:
        net = copy.deepcopy(base).requires_grad_(True)
        reward = build_reward(kind, features, data["target_x"], cfg, None)
        labels = condition_labels(cfg, 8, sampler.device)
        reward.refresh(sampler.sample(base, base, 8, 4, labels=labels))
        rollout = sampler.sample(net, base, 4, 4, True, labels=condition_labels(cfg, 4, sampler.device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0)
        report = update(net, base, sampler, rollout, reward, optimizer, cfg, 2)
        assert np.isfinite(report["loss"])
        assert model_hash(net) != base_hash
        assert model_hash(base) == base_hash
        assert model_hash(features) == feature_hash


def test_three_rewards_reach_the_policy_through_labels(setup):
    cfg, base, sampler, features, _, data = setup
    base_hash = model_hash(base)
    discriminator = toy_discriminator()
    for kind in ("mmd", "disc", "class"):
        net = copy.deepcopy(base).requires_grad_(True)
        reward = build_reward(kind, features, data["target_x"], cfg, discriminator)
        reward.refresh(sampler.sample(base, base, 8, 4, labels=condition_labels(cfg, 8, sampler.device)))
        rollout = sampler.sample(net, base, 4, 4, True, labels=condition_labels(cfg, 4, sampler.device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
        policy = am_update(net, base, sampler, rollout, reward, optimizer, cfg, 2)
        assert np.isfinite(policy["loss"]) and policy["optimizer_updates"] == 1
        assert model_hash(net) != base_hash and model_hash(base) == base_hash
        assert not torch.equal(net.embedding.weight, base.embedding.weight)
        report = grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, 2)
        assert np.isfinite(report["loss"])


def test_sft_update_takes_the_labels_of_the_train_images(setup):
    cfg, base, sampler, _, _, data = setup
    net = copy.deepcopy(base).requires_grad_(True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
    report = sft_update(net, sampler, data["target_x"], optimizer, 4, 2, cfg.max_grad_norm, data["target_y"])
    assert np.isfinite(report["loss"]) and report["optimizer_updates"] == 1
    assert model_hash(net) != model_hash(base)


def test_lean_adjoint_with_labels_matches_the_explicit_chain(setup):
    cfg, base, sampler, _, _, _ = setup
    labels = condition_labels(cfg, 2, sampler.device)
    rollout = sampler.sample(base, base, 2, 2, True, labels=labels)
    adjoints, reference = lean_adjoints(base, sampler, rollout, LabelledReward(), 0.1, 2)
    x = rollout["states"][:, 0].clone().requires_grad_(True)
    current = x
    for k in range(sampler.num_actions):
        original_mean = sampler.mean_std(base, rollout["states"][:, k], k, labels)[0].detach()
        innovation = rollout["states"][:, k + 1] - original_mean
        current = sampler.mean_std(base, current, k, labels)[0] + innovation
    loss = -LabelledReward()(sampler.decode(base, current, labels), labels).sum() / 0.1
    expected = torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(adjoints[:, 0], expected, atol=1e-5, rtol=2e-4)
    assert not adjoints.requires_grad and not reference.requires_grad


def test_batch_means_matches_the_single_state_transitions(setup):
    _, base, sampler, _, _, _ = setup
    net = copy.deepcopy(base).requires_grad_(True)
    labels = torch.full((4,), TARGET, dtype=torch.long)
    mixed_states = torch.randn(4, *SHAPE)
    mixed_times = torch.tensor([0, 2, 1, 0])
    actual_mean, actual_std = batch_means(net, sampler, mixed_states, mixed_times, labels)
    for index, step in enumerate(mixed_times):
        mean, std = sampler.mean_std(
            net, mixed_states[index : index + 1], int(step), labels[index : index + 1]
        )
        torch.testing.assert_close(actual_mean[index : index + 1], mean, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual_std[index].flatten(), std.flatten())


def test_evaluation_reports_the_target_share_and_the_distances(setup, tmp_path):
    cfg, base, sampler, features, evaluator, data = setup
    report = evaluate(base, base, sampler, evaluator, data, cfg, 4, tmp_path, 0, 0)
    assert 0 <= report["target_class_rate"] <= 1 and 0 <= report["conditioning_accuracy"] <= 1
    assert report["target_class_rate"] == report["conditioning_accuracy"]
    assert report["sample_count"] == cfg.eval_size and report["mmd_generated_count"] == cfg.eval_size
    assert report["mmd_reference_count"] == 12 and report["mmd_reference_seed"] == 20261204
    for key in [
        "gaussian_feature_kl",
        "mmd2_unbiased",
        "mean_target_probability",
        "mean_classifier_confidence",
        "feature_variance_trace",
        "nearest_train_feature_distance",
        "nearest_holdout_feature_distance",
    ]:
        assert np.isfinite(report[key]), key
    # The trace is absent when fewer than two generated images are of the target class
    assert report["target_class_feature_variance_trace"] is None or np.isfinite(
        report["target_class_feature_variance_trace"]
    )
    assert (tmp_path / "eval_00000.png").exists() and (tmp_path / "eval_00000.json").exists()
    assert torch.load(tmp_path / "eval_00000_samples.pt", weights_only=True).shape == (cfg.eval_size, *SHAPE)
    # The share is that of the target class: with another class the evaluator gives another number
    cfg.target_class = 8
    other = evaluate(base, base, sampler, evaluator, data, cfg, 4, tmp_path, 1, 0)
    assert 0 <= other["target_class_rate"] <= 1


def test_protocol_change_is_rejected(tmp_path):
    path = tmp_path / "protocol.json"
    check_manifest(path, {"seed": 0, "steps": 100})
    with pytest.raises(ValueError, match="Protocol changed"):
        check_manifest(path, {"seed": 0, "steps": 250})


def test_rules_of_the_configuration():
    validate_config(fixture_config(runs=("am_mmd", "am_disc", "am_class")))
    assert {"am_disc", "am_class", "am_gkl", "grpo_disc", "sft"} <= ALLOWED_RUNS
    for changes in [
        {"target_class": 1000},
        {"target_class": -1},
        {"mmd_bandwidths": (0.0,)},
        {"sampler_steps": 1001},
        {"runs": ("am_unknown",)},
        {"runs": ("am_mmd", "am_mmd")},
        {"iterations": 0},
    ]:
        with pytest.raises(ValueError):
            validate_config(fixture_config(**changes))


def write_class_set(root, names, split, shard_size=4, seed=0, target_class=TARGET):
    """A split of the class set in the layout of the repository: shards, metadata and a manifest."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (len(names), 3, 64, 64), dtype=np.uint8)
    cache = root / "uint8_cache" / split
    cache.mkdir(parents=True)
    for start in range(0, len(names), shard_size):
        np.save(
            cache / f"shard_{start // shard_size:06d}.npy",
            pixels[start : start + shard_size],
            allow_pickle=False,
        )
    (cache / "metadata.json").write_text(json.dumps({"count": len(names), "shard_size": shard_size}))
    (root / "manifests").mkdir(exist_ok=True)
    rows = [
        {
            "class_id": target_class,
            "path": f"{split}/n01877812/{name}",
            "split": split,
            "wnid": "n01877812",
            "source_filename": name,
            "sha256": "0" * 64,
            "processed_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        }
        for name, image in zip(names, pixels)
    ]
    (root / "manifests" / f"real_{split}_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


@pytest.fixture
def class_set(tmp_path, monkeypatch):
    names = [f"n01877812_{number}.JPEG" for number in [1, 10, 100, 1000, 10000, 2, 20, 200, 2000, 20000]]
    root = tmp_path / "canonical_real"
    write_class_set(root, names, "train")
    write_class_set(root, names[:4], "val", seed=1)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": names[:6], "holdout": names[6:]}))
    checkpoint = tmp_path / "uvit.pt"
    torch.save(TinyUViT().state_dict(), checkpoint)
    monkeypatch.setattr(frozen_networks, "load_uvit", lambda **kwargs: TinyUViT())
    cfg = fixture_config(
        data_root=str(root), split_file=str(split), checkpoint=str(checkpoint), target_class=TARGET
    )
    return cfg, names, root, split


def test_class_set_is_read_with_its_split(class_set):
    cfg, names, root, _ = class_set
    pixels, read = read_split(root, "train", TARGET)
    assert read == names and pixels.shape == (10, 3, 64, 64) and pixels.dtype == np.uint8
    base, schedule, data, provenance = load_inputs(cfg, torch.device("cpu"))
    assert not base.training and all(not parameter.requires_grad for parameter in base.parameters())
    assert schedule["schedule"] == "vp" and schedule["image_shape"] == [3, 64, 64]
    assert len(data["target_x"]) == 6 and len(data["target_holdout_x"]) == 4
    assert data["target_y"].tolist() == [TARGET] * 6 and data["target_holdout_y"].tolist() == [TARGET] * 4
    assert -1 <= float(data["target_x"].min()) and float(data["target_x"].max()) <= 1
    # The images come out of the set by name, whatever their position in the manifest is
    position = names.index(names[6])
    torch.testing.assert_close(
        data["target_holdout_x"][0].cpu(), torch.from_numpy(pixels[position].copy()).float() / 127.5 - 1
    )
    assert provenance["train_names"] == names[:6] and provenance["reward_holdout_names"] == names[6:]
    assert provenance["class_set_train_count"] == 10 and provenance["class_set_val_count"] == 4
    assert provenance["target_train_count"] == 6 and provenance["target_holdout_count"] == 4
    assert provenance["target_class"] == TARGET and provenance["source_checkpoint"] == "uvit.pt"
    assert provenance["source_model_sha256"] == model_hash(base)


def test_class_set_rejects_a_wrong_split_and_changed_pixels(class_set):
    cfg, names, root, split = class_set
    broken = split.with_name("broken.json")
    broken.write_text(json.dumps({"train": names[:6] + [names[7]], "holdout": names[8:]}))
    with pytest.raises(ValueError, match="exactly once"):
        load_inputs(cfg.__class__(**{**asdict(cfg), "split_file": str(broken)}), torch.device("cpu"))
    shard = root / "uint8_cache/train/shard_000000.npy"
    pixels = np.load(shard)
    pixels[0, 0, 0, 0] = (int(pixels[0, 0, 0, 0]) + 1) % 256
    np.save(shard, pixels)
    with pytest.raises(ValueError, match="Pixels differ"):
        read_split(root, "train", TARGET)


def test_discriminator_loads_frozen_and_validates(tmp_path):
    head = frozen_networks.ProjectionDiscriminator(6, 1000, 16)
    path = tmp_path / "head.pt"
    torch.save(
        {"kind": "dino", "features": 6, "classes": 1000, "hidden": 16, "model": head.state_dict()}, path
    )
    cfg = fixture_config(discriminator_head=str(path), target_class=TARGET, feature_microbatch=3)
    features = freeze(ToyBackbone())
    discriminator, report = load_discriminator(cfg, features, torch.device("cpu"))
    assert (
        report["frozen"]
        and report["complete"]
        and report["classes"] == 1000
        and report["source"] == "head.pt"
    )
    assert report["sha256"] == file_hash(path) and report["parameters"] == sum(
        p.numel() for p in head.parameters()
    )
    assert all(not parameter.requires_grad for parameter in discriminator.parameters())
    assert not discriminator.training and discriminator.microbatch == 3
    images, labels = torch.rand(5, *SHAPE) * 2 - 1, torch.full((5,), TARGET, dtype=torch.long)
    logits = discriminator(images, labels)
    torch.testing.assert_close(logits, head(features.encoder(images), labels))
    validation = validate_discriminator(discriminator, images[:2], images[2:], TARGET)
    assert validation["holdout_real_count"] == 2 and validation["fresh_fake_count"] == 3
    assert np.isfinite(validation["balanced_accuracy"]) and np.isfinite(validation["balanced_bce"])
    assert np.isfinite(validation["mean_logit_real"]) and np.isfinite(validation["mean_logit_fake"])


def test_frozen_report_names_the_classifier_and_its_rate_on_real_images(setup):
    cfg, _, _, features, evaluator, data = setup
    features = copy.copy(features)
    features.net = freeze(TinyUViT())
    features.net.name, features.net.size = "toy_classifier", 8
    report = frozen_report(features, TARGET, data)
    assert (
        report["classifier"] == "toy_classifier"
        and report["input_size"] == 8
        and report["trained_here"] is False
    )
    assert (
        0 <= report["target_class_rate_on_real_train"] <= 1
        and 0 <= report["target_class_rate_on_real_holdout"] <= 1
    )


def test_full_checkpoint_resume_matches_uninterrupted_run(setup, tmp_path, monkeypatch):
    cfg, base, sampler, features, evaluator, data = setup
    cfg.runs = ("grpo_gkl",)
    cfg.distribution = "gkl"
    labels = condition_labels(cfg, 8, sampler.device)
    base_statistics = sampler.sample(base, base, 8, 4, labels=labels)
    calibration = sampler.sample(base, base, 8, 4, labels=labels)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir()
    resumed.mkdir()
    args = ("grpo_gkl", 0, base, sampler, features, evaluator, None, data, cfg)
    run_method(*args, full, base_statistics, calibration, 4)
    assert (full / "grpo_gkl_seed0" / "uvit.pt").exists()
    manifest = json.loads((full / "grpo_gkl_seed0" / "sampler_manifest.json").read_text())
    assert manifest["target_class"] == TARGET and manifest["source_checkpoint"] == cfg.checkpoint
    original_update = grpo_update
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("synthetic interruption")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(trainer, "grpo_update", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_method(*args, resumed, base_statistics, calibration, 4)
    interrupted_report = json.loads((resumed / "grpo_gkl_seed0" / "report.json").read_text())
    assert not interrupted_report["complete"] and interrupted_report["last_saved_iteration"] == 1
    monkeypatch.setattr(trainer, "grpo_update", original_update)
    result = run_method(*args, resumed, base_statistics, calibration, 4)
    assert result["complete"] and result["optimizer_updates"] == 4
    one = torch.load(full / "grpo_gkl_seed0" / "checkpoint.pt", weights_only=False)
    two = torch.load(resumed / "grpo_gkl_seed0" / "checkpoint.pt", weights_only=False)
    for key in one["model"]:
        torch.testing.assert_close(one["model"][key], two["model"][key], atol=0, rtol=0)
    torch.testing.assert_close(one["rng"]["torch"], two["rng"]["torch"])


def test_dino_encoder_resizes_normalizes_and_keeps_the_graph():
    """The real `DinoV2RewardEncoder.forward` around a stand-in network, no weights."""
    seen = {}

    class Net(nn.Module):
        def forward(self, pixels):
            seen["pixels"] = pixels
            return torch.cat([pixels.mean((1, 2, 3))[:, None], torch.zeros(len(pixels), 3)], 1)

    encoder = frozen_networks.DinoV2RewardEncoder.__new__(frozen_networks.DinoV2RewardEncoder)
    nn.Module.__init__(encoder)
    encoder.net = Net()
    encoder.size, encoder.dtype = 16, torch.bfloat16
    encoder.mean, encoder.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    torch.manual_seed(4)
    images = (torch.rand(2, 3, 64, 64) * 4 - 2).requires_grad_(True)
    features = encoder(images)
    assert features.shape == (2, 4) and tuple(seen["pixels"].shape) == (2, 3, 16, 16)
    # Pixels are in [0, 1] up to the overshoot of the bicubic resize, then go through the mean and the spread
    assert -4.6 <= float(seen["pixels"].detach().min()) and float(seen["pixels"].detach().max()) <= 5.0
    # Off the [-1, 1] range the image is clamped before it is stretched
    with torch.no_grad():
        torch.testing.assert_close(
            encoder(torch.full((2, 3, 64, 64), 5.0)), encoder(torch.ones(2, 3, 64, 64))
        )
    gradient = torch.autograd.grad(features[:, 0].sum(), images)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_timm_classifier_preprocesses_and_keeps_the_graph():
    """The real `ClassClassifier.forward` around a stand-in network, no `timm` model."""
    seen = {}

    class Net(nn.Module):
        def forward(self, pixels):
            seen["pixels"] = pixels
            return pixels.mean((2, 3))

    classifier = frozen_networks.ClassClassifier.__new__(frozen_networks.ClassClassifier)
    nn.Module.__init__(classifier)
    classifier.net = Net()
    classifier.size, classifier.interpolation = 8, "bicubic"
    classifier.register_buffer("mean", torch.full((1, 3, 1, 1), 0.5))
    classifier.register_buffer("std", torch.full((1, 3, 1, 1), 0.25))
    torch.manual_seed(6)
    images = (torch.rand(2, 3, 64, 64) * 2 - 1).requires_grad_(True)
    logits = classifier(images)
    assert logits.shape == (2, 3) and tuple(seen["pixels"].shape) == (2, 3, 8, 8)
    # Pixels go to [0, 1], then through the mean and the standard deviation
    assert -3.5 <= float(seen["pixels"].detach().min()) and float(seen["pixels"].detach().max()) <= 3.5
    with torch.no_grad():
        torch.testing.assert_close(
            classifier(torch.full((2, 3, 64, 64), -5.0)), classifier(-torch.ones(2, 3, 64, 64))
        )
    gradient = torch.autograd.grad(logits.sum(), images)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_uvit_loader_strips_the_module_prefix_and_freezes(tmp_path):
    architecture = dict(
        fixture_config().architecture, img_size=8, patch_size=4, depth=2, embed_dim=16, num_heads=2
    )
    original = uvit.UViT(**architecture, use_checkpoint=False)
    path = tmp_path / "uvit.pt"
    torch.save({"state_dict": {f"module.{key}": value for key, value in original.state_dict().items()}}, path)
    for trainable in (False, True):
        loaded = frozen_networks.load_uvit(
            architecture=architecture, checkpoint=path, device="cpu", trainable=trainable
        )
        assert not loaded.training and all(p.requires_grad == trainable for p in loaded.parameters())
        assert model_hash(loaded) == model_hash(original)


def test_weighted_class_mmd_uses_separately_calibrated_terms(setup):
    cfg, _, _, features, _, data = setup
    cfg.task_weight, cfg.distribution_weight = 1.0, 0.5
    images, labels = data["target_holdout_x"], data["target_holdout_y"]
    objective = build_objective(cfg, features, None, data["target_x"], images, images, labels, 4)
    assert objective.needs_refresh and set(objective.scales) == {"class", "mmd"}
    pieces = dict((component.kind, component) for _, component in objective.components)
    query = images.clone().requires_grad_()
    expected = pieces["class"].raw(query, labels) / objective.scales["class"]
    expected = expected + 0.5 * pieces["mmd"].raw(query, labels) / objective.scales["mmd"]
    actual = objective(query, labels)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), query)[0], torch.autograd.grad(expected.sum(), query)[0]
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Public ImageNet entry points run on the CUDA server"
)
@pytest.mark.parametrize("method", ["grpo", "am"])
def test_wallaby_public_training_and_evaluation(tmp_path, monkeypatch, method):
    from distributional_rl.training import imagenet_runner as runner

    class Encoder(nn.Module):
        feature_dim = 4

        def forward(self, images):
            channels = images.mean(dim=(2, 3))
            return torch.cat((channels, images.square().mean(dim=(1, 2, 3))[:, None]), dim=1)

    class Classifier(nn.Module):
        size = 64

        def __init__(self, name):
            super().__init__()
            self.name = name
            self.register_buffer("directions", torch.arange(1000).float().div(1000))

        def forward(self, images):
            return images.mean((1, 2, 3))[:, None] * self.directions

    monkeypatch.setattr(frozen_networks, "DinoV2RewardEncoder", lambda **kwargs: Encoder())
    monkeypatch.setattr(frozen_networks, "ClassClassifier", Classifier)
    root = tmp_path / "canonical_real"
    names = [f"wallaby_{i}.JPEG" for i in range(12)]
    write_class_set(root, names, "train", target_class=104)
    write_class_set(root, [f"validation_{i}.JPEG" for i in range(4)], "val", target_class=104, seed=1)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": names[:8], "holdout": names[8:]}))

    recipe = compose_recipe(f"train_midtrain_imagenet_{method}_class_mmd")
    recipe["data"].update(path=str(root), split_file=str(split))
    recipe["backbone"]["architecture"].update(patch_size=16, depth=2, embed_dim=16, num_heads=2)
    checkpoint = tmp_path / "uvit.pt"
    policy = uvit.UViT(**recipe["backbone"]["architecture"], use_checkpoint=False)
    torch.save(policy.state_dict(), checkpoint)
    recipe["backbone"]["checkpoint"] = str(checkpoint)
    recipe["run"]["output"] = str(tmp_path / "results")
    recipe["training"].update(iterations=1, rollout_size=4, save_every=1)
    recipe["sampler"].update(steps=4, clip_x0=True)
    recipe["evaluation"].update(eval_size=4, eval_every=1)
    recipe["statistics"].update(stats_size=4, calibration_size=4)
    recipe["hardware"]["max_microbatch"] = 4
    recipe["method"]["training_times"] = 2
    if method == "grpo":
        recipe["method"].update(group_size=2, ppo_epochs=1)

    summary = runner.train(recipe)
    report = summary["runs"][0]
    assert summary["complete"] and report["optimizer_updates"] == 1
    repeated = runner.evaluate(recipe)
    from distributional_rl.metrics.saved import score

    folder = Path(recipe["run"]["output"]) / report["method"] / f"{report['method']}_seed0"
    rescored = score(recipe, folder / "eval_00001_samples.pt")
    for name in ("target_class_rate", "gaussian_feature_kl", "mmd2_unbiased"):
        assert rescored[name] == pytest.approx(report["final_evaluation"][name])
        assert repeated["pretrained"][name] == pytest.approx(summary["baseline"][name])
        assert repeated[report["method"]][name] == pytest.approx(report["final_evaluation"][name])
    if method == "grpo":
        output = Path(recipe["run"]["output"]) / report["method"]
        first_summary = output / f"{report['method']}_seed0/summary.json"
        earlier = first_summary.read_bytes()
        recipe["run"]["seed"] = 1
        updated = runner.train(recipe)
        assert updated["runs"][0]["seed"] == 1
        assert first_summary.read_bytes() == earlier
        assert (output / f"{report['method']}_seed1/summary.json").is_file()
        recipe["run"]["seed"] = 0
    recipe["objective"]["distribution_weight"] = 0.3
    with pytest.raises(ValueError, match="objective differs"):
        runner.evaluate(recipe)


def test_pure_reward_loads_notebook_checkpoint(setup):
    cfg, _, _, features, _, data = setup
    cfg.task_weight, cfg.distribution_weight = 0, 1
    images, labels = data["target_holdout_x"], data["target_holdout_y"]
    previous = build_reward("mmd", features, data["target_x"], cfg, None)
    previous.refresh(images)
    previous.scale = 0.25
    objective = build_objective(cfg, features, None, data["target_x"], images, images, labels, 4)
    objective.load_state_dict(previous.state_dict())
    assert objective.scales == {"mmd": 0.25}
    assert objective.state_dict().keys() == previous.state_dict().keys()
    torch.testing.assert_close(objective(images, labels), previous(images, labels))
