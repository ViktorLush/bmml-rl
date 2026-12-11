import pytest
import torch

from distributional_rl.metrics.mnist import fit_gaussian, gaussian_kl, gaussian_log_density, kernel_matrix
from distributional_rl.models.mnist import ConditionalDiscriminator, DigitNet, FeatureMap, noise_features
from distributional_rl.rewards.mnist import ConditionalReward, RewardWeights, classification_reward
from distributional_rl.runtime.mnist import freeze, model_hash


@pytest.fixture
def reward_fixture(smoke_config):
    torch.manual_seed(0)
    training = torch.rand(50, 1, 28, 28) * 1.5 - 0.75
    features = FeatureMap(DigitNet(feature_dim=smoke_config.classifier["feature_dim"]), training)
    disc = freeze(
        ConditionalDiscriminator(
            feature_dim=smoke_config.discriminator["feature_dim"],
            hidden_dim=smoke_config.discriminator["hidden_dim"],
            num_classes=smoke_config.model["num_classes"],
        )
    )
    with torch.no_grad():
        target = features(training)
    labels = torch.arange(50) % 5 + 5
    reward = ConditionalReward(
        features,
        disc,
        target,
        labels,
        {"class": 2.0, "disc": 3.0, "mmd": 0.5, "gkl": 4.0},
        RewardWeights(1, 0.1, "mmd"),
        bandwidths=smoke_config.rewards["mmd_bandwidths"],
        ridge=smoke_config.statistics["covariance_ridge"],
    )
    reward.refresh(training.flip(0), labels, iteration=0, microbatch=smoke_config.hardware["cpu_microbatch"])
    return reward, training, labels


def test_digitnet_noise_features_and_log_probability(reward_fixture):
    reward, x, labels = reward_fixture
    assert reward.features.raw(x).shape == (50, 36)
    expected = reward.features.encoder(x)[0].log_softmax(1).gather(1, labels[:, None]).flatten()
    torch.testing.assert_close(classification_reward(reward.features.encoder, x, labels), expected)
    with pytest.raises(ValueError):
        classification_reward(reward.features.encoder, x, None)
    n = noise_features(x)
    assert n.shape == (50, 4) and (n[:, 1] >= 0).all()


@pytest.mark.parametrize("kind", ["none", "disc", "mmd", "gkl"])
def test_fixed_calibration_and_differentiable_input_frozen_parameters(reward_fixture, kind):
    reward, x, labels = reward_fixture
    reward.weights = RewardWeights(1 if kind == "none" else 0, 0 if kind == "none" else 1, kind)
    before = [model_hash(m) for m in (reward.features, reward.discriminator)]
    image = x[:10].detach().clone().requires_grad_()
    value = reward(image, labels[:10])
    value.sum().backward()
    assert torch.isfinite(image.grad).all() and image.grad.abs().max() > 0
    assert [model_hash(m) for m in (reward.features, reward.discriminator)] == before
    assert all(p.grad is None for m in (reward.features, reward.discriminator) for p in m.parameters())
    with torch.no_grad():
        detached = reward(image, labels[:10])
    assert not detached.requires_grad


def test_zero_lambda_and_distribution_only_objective(reward_fixture):
    reward, x, labels = reward_fixture
    reward.weights = RewardWeights(1, 0, "disc")
    expected = classification_reward(reward.features.encoder, x, labels) / 2.0
    torch.testing.assert_close(reward(x, labels), expected)
    reward.weights = RewardWeights(0, 1, "disc")
    expected = reward.discriminator(reward.features(x), labels) / 3.0
    torch.testing.assert_close(reward(x, labels), expected)
    # Changing the classification head affects log probabilities but not the D objective.
    before = reward(x, labels).detach()
    with torch.no_grad():
        reward.features.encoder.head.weight.add_(100)
    torch.testing.assert_close(reward(x, labels), before)


def test_mmd_and_gkl_are_strictly_same_class(reward_fixture):
    reward, x, labels = reward_fixture
    for kind in ("mmd", "gkl"):
        before = reward.distribution(x[labels == 5], labels[labels == 5], kind).detach()
        altered = reward.current_z.clone()
        altered[reward.current_labels == 9] += 1000
        reward.refresh_features(altered, reward.current_labels)
        after = reward.distribution(x[labels == 5], labels[labels == 5], kind)
        torch.testing.assert_close(before, after)


def test_gaussian_ridge_first_variation_and_input_gradient():
    torch.manual_seed(9)
    x = torch.randn(11, 3, dtype=torch.float64)
    y = torch.randn(9, 3, dtype=torch.float64) + 1
    weights = torch.full((len(x),), 1 / len(x), dtype=torch.float64, requires_grad=True)
    mean = (weights[:, None] * x).sum(0)
    cov = (x - mean).T @ ((x - mean) * weights[:, None]) + 0.05 * torch.eye(3)
    p = {"mean": mean, "covariance": cov, "logdet": torch.linalg.slogdet(cov)[1]}
    q = fit_gaussian(y, 0.05)
    derivative = torch.autograd.grad(gaussian_kl(p, q), weights)[0]
    reward = gaussian_log_density(x, q) - gaussian_log_density(x, fit_gaussian(x, 0.05))
    torch.testing.assert_close(
        derivative - derivative.mean(), -(reward - reward.mean()).double(), atol=2e-6, rtol=2e-6
    )
    z = x.clone().requires_grad_()
    p = fit_gaussian(x, 0.05)
    gradient = torch.autograd.grad((gaussian_log_density(z, q) - gaussian_log_density(z, p)).sum(), z)[0]
    analytic = -(x - q["mean"]) @ q["precision"] + (x - p["mean"]) @ p["precision"]
    torch.testing.assert_close(gradient, analytic, atol=1e-7, rtol=1e-7)


def test_mmd_first_variation():
    torch.manual_seed(11)
    x = torch.randn(8, 3)
    y = torch.randn(9, 3)
    weights = torch.full((len(x),), 1 / len(x), requires_grad=True)
    xx = kernel_matrix(x, x, (0.5, 1.0, 2.0))
    xy = kernel_matrix(x, y, (0.5, 1.0, 2.0))
    objective = weights @ xx @ weights - 2 * (weights[:, None] * xy).sum() / len(y)
    gradient = torch.autograd.grad(objective, weights)[0]
    torch.testing.assert_close(gradient, -(2 * xy.mean(1) - 2 * xx.mean(1)))
