"""CPU correctness tests. No MNIST training, dataset download or GPU jobs."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks" / "mnist_distributional_rl"))
import mnist_distributional_rl as rl

torch.set_num_threads(2)


SCHEDULE = {
    "beta_start": 0.0001, "beta_end": 0.02, "num_train_timesteps": 1000,
    "beta_schedule": "linear", "prediction_type": "epsilon", "variance_type": "fixed_small"
}


class TinyEpsilon(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.tensor(0.02))

    def forward(self, x, t, return_dict=False):
        return (self.weight * x + self.bias,)


class LinearReward:
    scale = 1.0

    def __call__(self, x):
        return x.flatten(1).mean(1)


@pytest.fixture
def setup():
    rl.seed_all(5)
    cfg = rl.Config(rollout_size=4, group_size=2, sampler_steps=4, training_times=3,
                    feature_dim=4, stats_size=8, eval_size=8, iterations=2,
                    eval_every=1, save_every=1, max_microbatch=4)
    device = torch.device("cpu")
    base = rl.freeze(TinyEpsilon())
    sampler = rl.DDPMSampler(SCHEDULE, cfg.sampler_steps, device)
    images = torch.randn(24, 1, 28, 28).clamp(-1, 1)
    features = rl.FeatureMap(rl.DigitNet(cfg.feature_dim), images)
    data = {"target_x": images[:12], "target_holdout_x": images[12:],
            "train_x": images, "train_y": torch.arange(24) % 10,
            "holdout_x": images[12:], "holdout_y": torch.arange(12) % 10}
    return cfg, base, sampler, features, data


def test_native_ddpm_transition_and_log_probability(setup):
    from diffusers import DDPMScheduler
    cfg, base, sampler, _, _ = setup
    native = DDPMScheduler(**SCHEDULE, clip_sample=True)
    native.set_timesteps(timesteps=sampler.times.tolist())
    x = torch.randn(3, 1, 28, 28)
    for k in range(sampler.num_actions):
        mean, std = sampler.mean_std(base, x, k)
        epsilon = base(x, sampler.times[k])[0]
        rng = torch.Generator().manual_seed(971)
        actual = native.step(epsilon, int(sampler.times[k]), x, generator=rng).prev_sample
        noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(971))
        torch.testing.assert_close(actual, mean + std * noise, rtol=2e-5, atol=2e-5)
        expected = torch.distributions.Normal(mean, torch.ones_like(mean) * std).log_prob(actual).flatten(1).sum(1)
        torch.testing.assert_close(rl.normal_log_prob(actual, mean, std), expected, atol=0.001, rtol=1e-6)
        x = actual
    native_last = native.step(base(x, sampler.times[-1])[0], int(sampler.times[-1]), x).prev_sample
    torch.testing.assert_close(native_last, sampler.decode(base, x))


def test_sampling_is_microbatch_invariant_and_ratios_are_one(setup):
    cfg, base, sampler, _, _ = setup
    with rl.isolated_rng(100):
        first = sampler.sample(base, base, 4, 1, True)
    with rl.isolated_rng(100):
        second = sampler.sample(base, base, 4, 4, True)
    for key in first:
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
    for k in range(sampler.num_actions):
        mean, std = sampler.mean_std(base, first["states"][:, k], k)
        logps = rl.normal_log_prob(first["states"][:, k + 1], mean, std)
        torch.testing.assert_close((logps - first["old_logps"][:, k]).exp(), torch.ones(4))
        torch.testing.assert_close(rl.transition_kl(mean, mean, std), torch.zeros(4))


def test_gaussian_kl_directional_first_variation_with_ridge():
    torch.manual_seed(9)
    x, y = torch.randn(11, 3, dtype=torch.float64), torch.randn(9, 3, dtype=torch.float64) + 1
    weights = torch.full((len(x),), 1 / len(x), dtype=torch.float64, requires_grad=True)
    mean = (weights[:, None] * x).sum(0)
    covariance = (x - mean).T @ ((x - mean) * weights[:, None]) + 0.05 * torch.eye(3)
    p = {"mean": mean, "covariance": covariance, "logdet": torch.linalg.slogdet(covariance)[1]}
    q = rl.fit_gaussian(y, 0.05)
    derivative = torch.autograd.grad(rl.gaussian_kl(p, q), weights)[0]
    fitted_p = rl.fit_gaussian(x, 0.05)
    reward = rl.gaussian_log_density(x, q) - rl.gaussian_log_density(x, fitted_p)
    # Constants cancel for zero-mass perturbations of a probability distribution.
    torch.testing.assert_close(derivative - derivative.mean(), -(reward - reward.mean()).double(),
                               atol=2e-6, rtol=2e-6)


def test_mmd_first_variation():
    torch.manual_seed(11)
    x, y = torch.randn(8, 3), torch.randn(9, 3)
    weights = torch.full((len(x),), 1 / len(x), requires_grad=True)
    xx = rl.kernel_matrix(x, x, (0.5, 1.0))
    xy = rl.kernel_matrix(x, y, (0.5, 1.0))
    objective = weights @ xx @ weights - 2 * (weights[:, None] * xy).sum() / len(y)
    gradient = torch.autograd.grad(objective, weights)[0]
    reward = 2 * xy.mean(1) - 2 * xx.mean(1)
    torch.testing.assert_close(gradient, -reward)


def test_categorical_kl_first_variation_includes_smoothing(setup):
    cfg, _, _, features, data = setup
    # Centering subtracts an O(1) constant from a small derivative. Check the
    # analytic identity in float64 rather than measuring float32 cancellation.
    features = features.double()
    target, current = data["target_x"].double(), data["target_holdout_x"].double()
    reward = rl.Reward("catkl", features, target, cfg)
    reward.refresh(current)
    probabilities = features.encoder(current)[0].softmax(1).detach()
    weights = torch.full((len(probabilities),), 1 / len(probabilities), dtype=torch.float64, requires_grad=True)
    p = reward.smooth((weights[:, None] * probabilities).sum(0))
    objective = (p * (p.log() - reward.target_probabilities.log())).sum()
    gradient = torch.autograd.grad(objective, weights)[0]
    values = reward.raw(current)
    torch.testing.assert_close(gradient - gradient.mean(), -(values - values.mean()), atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("kind", ["class", "catkl", "gkl", "mmd", "disc"])
def test_reward_gradients_reach_images_and_not_frozen_weights(setup, kind):
    cfg, _, _, features, data = setup
    discriminator = rl.freeze(nn.Linear(cfg.feature_dim + 4, 1))
    reward = rl.Reward(kind, features, data["target_x"], cfg, discriminator)
    reward.refresh(data["target_holdout_x"])
    images = data["target_x"][:3].clone().requires_grad_(True)
    gradient = torch.autograd.grad(reward(images).sum(), images)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert all(parameter.grad is None for parameter in features.parameters())
    assert not reward.current_z.requires_grad


def test_grpo_and_am_update_only_policy(setup):
    cfg, base, sampler, features, data = setup
    base_hash, feature_hash = rl.model_hash(base), rl.model_hash(features)
    for kind, update in [("gkl", rl.grpo_update), ("mmd", rl.am_update)]:
        net = copy.deepcopy(base).requires_grad_(True)
        reward = rl.Reward(kind, features, data["target_x"], cfg)
        reward.refresh(sampler.sample(base, base, 8, 4))
        rollout = sampler.sample(net, base, 4, 4, True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0)
        report = update(net, base, sampler, rollout, reward, optimizer, cfg, 2)
        assert np.isfinite(report["loss"])
        assert rl.model_hash(net) != base_hash
        assert rl.model_hash(base) == base_hash
        assert rl.model_hash(features) == feature_hash


def test_lean_adjoint_matches_explicit_frozen_base_jacobian_chain(setup):
    _, base, sampler, _, _ = setup
    rollout = sampler.sample(base, base, 2, 2, True)
    reward = LinearReward()
    adjoints, reference = rl.lean_adjoints(base, sampler, rollout, reward, 0.1, 2)
    x = rollout["states"][:, 0].clone().requires_grad_(True)
    current = x
    # Replay with fixed additive innovations, differentiating the reference means.
    for k in range(sampler.num_actions):
        original_mean = sampler.mean_std(base, rollout["states"][:, k], k)[0].detach()
        innovation = rollout["states"][:, k + 1] - original_mean
        current = sampler.mean_std(base, current, k)[0] + innovation
    loss = -reward(sampler.decode(base, current)).sum() / 0.1
    expected = torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(adjoints[:, 0], expected, atol=1e-5, rtol=2e-4)
    assert not adjoints.requires_grad and not reference.requires_grad


def test_actual_diffusers_unet_policy_steps(setup):
    from diffusers import UNet2DModel
    cfg, _, sampler, features, data = setup
    net = UNet2DModel(sample_size=28, in_channels=1, out_channels=1,
                      layers_per_block=1, block_out_channels=(8, 16),
                      down_block_types=("DownBlock2D", "DownBlock2D"),
                      up_block_types=("UpBlock2D", "UpBlock2D"), norm_num_groups=4,
                      add_attention=False)
    base = rl.freeze(copy.deepcopy(net))
    mixed_states = torch.randn(4, 1, 28, 28)
    mixed_times = torch.tensor([0, 1, 2, 0])
    actual_mean, actual_std = rl.batch_means(net, sampler, mixed_states, mixed_times)
    for index, step in enumerate(mixed_times):
        mean, std = sampler.mean_std(net, mixed_states[index:index + 1], int(step))
        # Float32 convolution rounding is amplified by the epsilon-to-x0 conversion.
        torch.testing.assert_close(actual_mean[index:index + 1], mean, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(actual_std[index, 0, 0, 0], std)
    reward = rl.Reward("gkl", features, data["target_x"], cfg)
    reward.refresh(sampler.sample(base, base, 4, 4))
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5)
    rollout = sampler.sample(net, base, 4, 4, True)
    sample_ids, step_ids = rl.select_transitions(rollout, sampler, sampler.num_actions)
    mean, std = rl.batch_means(net, sampler, rollout["states"][sample_ids, step_ids], step_ids)
    logps = rl.normal_log_prob(rollout["states"][sample_ids, step_ids + 1], mean, std)
    assert (logps - rollout["old_logps"][sample_ids, step_ids]).abs().max() < 0.01
    assert np.isfinite(rl.grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, 4)["loss"])
    rollout = sampler.sample(net, base, 4, 4, True)
    assert np.isfinite(rl.am_update(net, base, sampler, rollout, reward, optimizer, cfg, 4)["loss"])


def test_full_checkpoint_resume_matches_uninterrupted_run(setup, tmp_path, monkeypatch):
    cfg, base, sampler, features, data = setup
    cfg.runs = ("grpo_gkl",)
    base_statistics = sampler.sample(base, base, 8, 4)
    calibration = sampler.sample(base, base, 8, 4)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir()
    resumed.mkdir()
    args = ("grpo_gkl", 0, base, sampler, features, features, None, data, cfg)
    rl.run_method(*args, full, base_statistics, calibration, 4)
    original_update = rl.grpo_update
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("synthetic interruption")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(rl, "grpo_update", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rl.run_method(*args, resumed, base_statistics, calibration, 4)
    interrupted_report = json.loads((resumed / "grpo_gkl_seed0" / "report.json").read_text())
    assert not interrupted_report["complete"] and interrupted_report["last_saved_iteration"] == 1
    monkeypatch.setattr(rl, "grpo_update", original_update)
    result = rl.run_method(*args, resumed, base_statistics, calibration, 4)
    assert result["complete"] and result["optimizer_updates"] == 4
    one = torch.load(full / "grpo_gkl_seed0" / "checkpoint.pt", weights_only=False)
    two = torch.load(resumed / "grpo_gkl_seed0" / "checkpoint.pt", weights_only=False)
    for key in one["model"]:
        torch.testing.assert_close(one["model"][key], two["model"][key], atol=0, rtol=0)
    torch.testing.assert_close(one["rng"]["torch"], two["rng"]["torch"])


def test_protocol_change_is_rejected(tmp_path):
    path = tmp_path / "protocol.json"
    rl.check_manifest(path, {"seed": 0, "epochs": 12})
    with pytest.raises(ValueError, match="Protocol changed"):
        rl.check_manifest(path, {"seed": 0, "epochs": 13})


def test_zero_variance_groups_produce_finite_zero_advantage():
    actual = rl.group_advantages(torch.ones(8), 4, "group_std")
    torch.testing.assert_close(actual, torch.zeros(8))


def test_source_loader_preserves_clean_subset_and_provenance(tmp_path):
    from diffusers import UNet2DModel, DDPMScheduler
    cfg = rl.Config(source_root=str(tmp_path), download_shared_if_missing=False)
    run = tmp_path / cfg.source_run
    net = UNet2DModel(sample_size=28, in_channels=1, out_channels=1,
                      layers_per_block=1, block_out_channels=(8,),
                      down_block_types=("DownBlock2D",), up_block_types=("UpBlock2D",),
                      norm_num_groups=4, add_attention=False)
    net.save_pretrained(run / "pipeline" / "unet")
    DDPMScheduler(**SCHEDULE).save_pretrained(run / "pipeline" / "scheduler")
    rng = np.random.default_rng(42)
    clean = rng.integers(0, 256, (200, 28, 28), dtype=np.uint8)
    labels = np.arange(200) % 10
    corrupted = (np.arange(200) // 10) % 2 == 0
    observed = clean.copy()
    observed[corrupted] = 0
    dataset_path = tmp_path / cfg.dataset_name
    np.savez(dataset_path, clean=clean, observed=observed, labels=labels,
             is_corrupted=corrupted, metadata_json=np.array(json.dumps({"synthetic_test": True})))
    rl.atomic_json(run / "dataset_metadata.json", {"sha256": rl.file_hash(dataset_path)})
    loaded, schedule, data, provenance = rl.load_inputs(cfg, torch.device("cpu"))
    assert rl.model_hash(loaded) == rl.model_hash(net)
    assert schedule["prediction_type"] == "epsilon"
    ids = provenance["train_ids"] + provenance["reward_holdout_ids"]
    assert len(set(ids)) == 100 and not corrupted[ids].any()
    assert data["target_y"].eq(8).all() and len(data["target_x"]) == 8
    assert len(data["target_holdout_x"]) == 2


def test_auxiliary_models_finish_and_reload_from_cache(setup, tmp_path):
    cfg, base, sampler, _, data = setup
    cfg.classifier_epochs = 1
    cfg.discriminator_updates = 2
    net, report = rl.train_classifier(cfg, data, tmp_path / "classifier.pt", 101, torch.device("cpu"))
    assert report["complete"] and report["epochs"] == 1 and report["optimizer_updates"] == 1
    cached, cached_report = rl.train_classifier(cfg, data, tmp_path / "classifier.pt", 101, torch.device("cpu"))
    assert rl.model_hash(net) == rl.model_hash(cached) and report == cached_report
    features = rl.FeatureMap(net, data["train_x"])
    fake = sampler.sample(base, base, 8, 4)
    disc, disc_report = rl.train_discriminator(cfg, features, data["target_x"], fake,
                                              tmp_path / "discriminator.pt", torch.device("cpu"))
    validation = rl.validate_discriminator(disc, features, data["target_holdout_x"], fake, 4)
    assert disc_report["complete"] and disc_report["optimizer_updates"] == 2
    assert np.isfinite(validation["balanced_bce"])
    assert all(not parameter.requires_grad for parameter in disc.parameters())


class TinyConditional(nn.Module):
    """Noise prediction that depends on the class label through an embedding."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.tensor(0.02))
        self.embedding = nn.Embedding(10, 1)

    def forward(self, x, t, class_labels=None, return_dict=False):
        shift = 0 if class_labels is None else self.embedding(class_labels).view(-1, 1, 1, 1)
        return (self.weight * x + self.bias + shift,)


class LabelledReward:
    """A reward that reads the requested label, as the classifier reward of a conditional run does."""
    scale = 1.0

    def __call__(self, x, labels=None):
        if labels is None:
            raise AssertionError("The requested labels are missing")
        return x.flatten(1).mean(1) * (labels.float() - 4.5)


@pytest.fixture
def conditional():
    rl.seed_all(5)
    cfg = rl.Config(conditional=True, target_digit=None, target_digits=(5, 6, 7, 8, 9), rollout_size=4,
                    group_size=2, sampler_steps=4, training_times=3, feature_dim=4, stats_size=8,
                    eval_size=8, iterations=2, eval_every=1, save_every=1, max_microbatch=4)
    device = torch.device("cpu")
    base = rl.freeze(TinyConditional())
    sampler = rl.DDPMSampler(SCHEDULE, cfg.sampler_steps, device)
    images = torch.randn(24, 1, 28, 28).clamp(-1, 1)
    features = rl.FeatureMap(rl.DigitNet(cfg.feature_dim), images)
    data = {"target_x": images[:12], "target_holdout_x": images[12:], "target_y": torch.arange(12) % 5 + 5,
            "train_x": images, "train_y": torch.arange(24) % 10,
            "holdout_x": images[12:], "holdout_y": torch.arange(12) % 10}
    return cfg, base, sampler, features, data


def test_condition_labels_cycle_through_the_target_classes(conditional):
    cfg, _, _, _, _ = conditional
    assert rl.condition_labels(cfg, 7, torch.device("cpu")).tolist() == [5, 6, 7, 8, 9, 5, 6]
    assert rl.condition_labels(cfg, 1, torch.device("cpu")).tolist() == [5]
    cfg.conditional = False
    assert rl.condition_labels(cfg, 7, torch.device("cpu")) is None


def test_conditional_sampler_carries_the_labels_of_every_image(conditional):
    cfg, base, sampler, _, _ = conditional
    labels = rl.condition_labels(cfg, 4, torch.device("cpu"))
    with rl.isolated_rng(100):
        first = sampler.sample(base, base, 4, 1, True, labels=labels)
    with rl.isolated_rng(100):
        second = sampler.sample(base, base, 4, 4, True, labels=labels)
    for key in first:
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
    assert first["labels"].tolist() == [5, 6, 7, 8]
    with rl.isolated_rng(100):
        other = sampler.sample(base, base, 4, 4, True, labels=labels.flip(0))
        plain = sampler.sample(base, base, 4, 4)
    assert not torch.equal(first["images"], other["images"])
    assert not torch.equal(first["images"], plain)
    with pytest.raises(ValueError):
        sampler.sample(base, base, 4, 4, labels=labels[:3])


def test_classifier_reward_is_the_log_probability_of_the_requested_class(conditional):
    cfg, _, _, features, data = conditional
    reward = rl.Reward("class", features, data["target_x"], cfg)
    images, labels = data["target_x"][:3], torch.tensor([5, 6, 7])
    expected = features.encoder(images)[0].log_softmax(1)[torch.arange(3), labels]
    torch.testing.assert_close(reward(images, labels), expected)
    with pytest.raises(ValueError):
        reward(images)


def test_three_rewards_reach_the_policy_through_labels(conditional):
    cfg, base, sampler, features, data = conditional
    base_hash = rl.model_hash(base)
    discriminator = rl.freeze(nn.Linear(cfg.feature_dim + 4, 1))
    for kind in ("mmd", "disc", "class"):
        net = copy.deepcopy(base).requires_grad_(True)
        reward = rl.Reward(kind, features, data["target_x"], cfg, discriminator)
        reward.refresh(sampler.sample(base, base, 8, 4, labels=rl.condition_labels(cfg, 8, sampler.device)))
        rollout = sampler.sample(net, base, 4, 4, True, labels=rl.condition_labels(cfg, 4, sampler.device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
        policy = rl.am_update(net, base, sampler, rollout, reward, optimizer, cfg, 2)
        assert np.isfinite(policy["loss"]) and policy["optimizer_updates"] == 1
        assert rl.model_hash(net) != base_hash and rl.model_hash(base) == base_hash
        assert not torch.equal(net.embedding.weight, base.embedding.weight)
        report = rl.grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, 2)
        assert np.isfinite(report["loss"])


def test_lean_adjoint_with_labels_matches_the_explicit_chain(conditional):
    cfg, base, sampler, _, _ = conditional
    labels = rl.condition_labels(cfg, 2, sampler.device)
    rollout = sampler.sample(base, base, 2, 2, True, labels=labels)
    reward = LabelledReward()
    adjoints, reference = rl.lean_adjoints(base, sampler, rollout, reward, 0.1, 2)
    x = rollout["states"][:, 0].clone().requires_grad_(True)
    current = x
    for k in range(sampler.num_actions):
        original_mean = sampler.mean_std(base, rollout["states"][:, k], k, labels)[0].detach()
        innovation = rollout["states"][:, k + 1] - original_mean
        current = sampler.mean_std(base, current, k, labels)[0] + innovation
    loss = -reward(sampler.decode(base, current, labels), labels).sum() / 0.1
    expected = torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(adjoints[:, 0], expected, atol=1e-5, rtol=2e-4)
    assert not adjoints.requires_grad and not reference.requires_grad


def test_conditional_evaluation_reports_the_target_share_and_the_conditioning(conditional, tmp_path):
    cfg, base, sampler, features, data = conditional
    report = rl.evaluate(base, base, sampler, features, data, cfg, 4, tmp_path, 0, 0)
    assert 0 <= report["target_class_rate"] <= 1 and 0 <= report["conditioning_accuracy"] <= 1
    assert len(report["class_frequencies"]) == 10 and report["sample_count"] == cfg.eval_size
    assert (tmp_path / "eval_00000.png").exists()


def test_conditional_rules_of_the_configuration():
    good = rl.Config(conditional=True, target_digit=None, runs=("am_mmd", "am_disc", "am_class"))
    rl.validate_config(good)
    assert {"am_disc", "am_class"} <= rl.ALLOWED_RUNS
    with pytest.raises(ValueError):
        rl.validate_config(rl.Config(conditional=True, target_digit=8))
    with pytest.raises(ValueError):
        rl.validate_config(rl.Config(conditional=False, target_digit=None, runs=("am_class",)))


def test_conditional_source_loader_takes_the_target_from_the_digits(tmp_path):
    from diffusers import UNet2DModel, DDPMScheduler
    cfg = rl.Config(source_root=str(tmp_path), download_shared_if_missing=False, conditional=True,
                    target_digit=None, target_digits=(5, 6, 7, 8, 9))
    run = tmp_path / cfg.source_run
    net = UNet2DModel(sample_size=28, in_channels=1, out_channels=1, layers_per_block=1,
                      block_out_channels=(8,), down_block_types=("DownBlock2D",),
                      up_block_types=("UpBlock2D",), norm_num_groups=4, add_attention=False,
                      num_class_embeds=10)
    net.save_pretrained(run / "pipeline" / "unet")
    DDPMScheduler(**SCHEDULE).save_pretrained(run / "pipeline" / "scheduler")
    rng = np.random.default_rng(42)
    clean = rng.integers(0, 256, (200, 28, 28), dtype=np.uint8)
    labels = np.arange(200) % 10
    corrupted = (np.arange(200) // 10) % 2 == 0
    observed = clean.copy()
    observed[corrupted] = 0
    dataset_path = tmp_path / cfg.dataset_name
    np.savez(dataset_path, clean=clean, observed=observed, labels=labels, is_corrupted=corrupted,
             metadata_json=np.array(json.dumps({"synthetic_test": True})))
    rl.atomic_json(run / "dataset_metadata.json", {"sha256": rl.file_hash(dataset_path)})
    loaded, _, data, provenance = rl.load_inputs(cfg, torch.device("cpu"))
    assert loaded.config.num_class_embeds == 10 and provenance["conditional"] is True
    assert provenance["target_digits"] == [5, 6, 7, 8, 9]
    assert set(data["target_y"].tolist()) == {5, 6, 7, 8, 9} and len(data["target_x"]) == len(data["target_y"])
    plain = rl.Config(source_root=str(tmp_path), download_shared_if_missing=False)
    with pytest.raises(ValueError):
        rl.load_inputs(plain, torch.device("cpu"))
