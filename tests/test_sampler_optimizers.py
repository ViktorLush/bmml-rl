"""Preserved AM-source numerical tests, adapted to the canonical conditional pipeline."""

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from distributional_rl.methods.adjoint_matching import am_update, lean_adjoints
from distributional_rl.methods.grpo import group_advantages, grpo_update
from distributional_rl.runtime.mnist import freeze, isolated_rng, model_hash
from distributional_rl.samplers.mnist import DDPMSampler, normal_log_prob, rollout_labels
from distributional_rl.training.mnist_profiling import optimizer_config

SCHEDULE = {
    "num_train_timesteps": 20,
    "beta_start": 0.0001,
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "prediction_type": "epsilon",
    "variance_type": "fixed_small",
}


class TinyConditional(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.tensor(0.02))
        self.embedding = nn.Embedding(10, 1)
        nn.init.constant_(self.embedding.weight, 0.001)

    def forward(self, x, t, class_labels=None, return_dict=False):
        shift = self.embedding(class_labels).view(-1, 1, 1, 1) if class_labels is not None else 0
        return (self.weight * x + self.bias + shift,)


class LabelReward:
    def __call__(self, x, labels=None):
        return x.flatten(1).mean(1) * (labels.float() - 4.5)


@pytest.fixture
def numerical(config):
    base = freeze(TinyConditional())
    sampler = DDPMSampler(
        SCHEDULE, config.sampler["steps"], torch.device("cpu"), clip_x0=config.sampler["clip_x0"]
    )
    labels = rollout_labels(config, 1, sampler.device)
    with isolated_rng(100):
        rollout = sampler.sample(base, base, len(labels), 4, True, labels=labels)
    return base, sampler, labels, rollout


def test_five_iteration_group_balance(config):
    config.training.update(groups=4, group_size=16)
    config.training["rollout_size"] = 64
    counts = torch.zeros(10, dtype=torch.long)
    for i in range(1, 6):
        labels = rollout_labels(config, i, torch.device("cpu")).reshape(4, 16)
        assert (labels == labels[:, :1]).all()
        counts += torch.bincount(labels[:, 0], minlength=10)
    assert counts[5:].tolist() == [4] * 5


def test_native_transitions_and_microbatch_random_inputs(numerical):
    from diffusers import DDPMScheduler

    base, sampler, labels, rollout = numerical
    native = DDPMScheduler(**SCHEDULE)
    native.set_timesteps(timesteps=sampler.times.tolist())
    x = torch.randn(len(labels), 1, 28, 28)
    for k in range(sampler.num_actions):
        mean, std = sampler.mean_std(base, x, k, labels)
        eps = base(x, sampler.times[k], class_labels=labels)[0]
        rng = torch.Generator().manual_seed(971)
        expected = native.step(eps, int(sampler.times[k]), x, generator=rng).prev_sample
        actual = mean + std * torch.randn(x.shape, generator=torch.Generator().manual_seed(971))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        logps = normal_log_prob(
            rollout["states"][:, k + 1], *sampler.mean_std(base, rollout["states"][:, k], k, labels)
        )
        torch.testing.assert_close(
            (logps - rollout["old_logps"][:, k]).exp(), torch.ones(len(labels)), atol=0.002, rtol=0.002
        )
        x = actual
    with isolated_rng(100):
        other = sampler.sample(base, base, len(labels), 1, True, labels=labels)
    for key in rollout:
        torch.testing.assert_close(rollout[key], other[key], atol=0, rtol=0)
    assert sampler.times.tolist() == [19, 13, 6, 0]


def test_frozen_decoder_and_input_gradients(numerical):
    base, sampler, labels, rollout = numerical
    terminal = rollout["states"][:, -1].detach().requires_grad_()
    output = sampler.decode(base, terminal, labels)
    gradient = torch.autograd.grad(output.sum(), terminal)[0]
    assert gradient.abs().max() > 0
    assert all(p.grad is None for p in base.parameters())
    assert torch.equal(output.detach(), rollout["images"])


@pytest.mark.parametrize("kind", ["grpo", "am"])
def test_optimizer_updates_only_policy_and_correct_count(config, numerical, kind):
    base, sampler, labels, rollout = numerical
    net = copy.deepcopy(base).requires_grad_(True)
    before = model_hash(base)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0)
    cfg = optimizer_config(config, config.specs[kind + "_class"])
    update = grpo_update if kind == "grpo" else am_update
    with isolated_rng(300):
        report = update(net, base, sampler, rollout, LabelReward(), optimizer, cfg, 4)
    assert report["optimizer_updates"] == (2 if kind == "grpo" else 1)
    assert report["selected_transitions"] == len(labels) * 2
    assert np.isfinite(report["loss"]) and model_hash(net) != before and model_hash(base) == before
    assert all(p.grad is None for p in base.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def test_lean_adjoint_matches_explicit_frozen_jacobian_chain(numerical):
    base, sampler, labels, rollout = numerical
    reward = LabelReward()
    adjoints, reference = lean_adjoints(base, sampler, rollout, reward, 0.1, 4)
    x = rollout["states"][:, 0].detach().clone().requires_grad_()
    current = x
    for k in range(sampler.num_actions):
        old = sampler.mean_std(base, rollout["states"][:, k], k, labels)[0].detach()
        innovation = rollout["states"][:, k + 1] - old
        current = sampler.mean_std(base, current, k, labels)[0] + innovation
    gradient = torch.autograd.grad(-reward(sampler.decode(base, current, labels), labels).sum() / 0.1, x)[0]
    torch.testing.assert_close(adjoints[:, 0], gradient, atol=1e-5, rtol=2e-4)
    assert not adjoints.requires_grad and not reference.requires_grad


def test_mixed_conditions_inside_grpo_group_rejected(config, numerical):
    base, sampler, labels, rollout = numerical
    rollout["labels"] = torch.arange(len(labels)) % 5 + 5
    net = copy.deepcopy(base).requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5)
    with pytest.raises(ValueError, match="Every GRPO group"):
        grpo_update(
            net,
            base,
            sampler,
            rollout,
            LabelReward(),
            opt,
            optimizer_config(config, config.specs["grpo_class"]),
            4,
        )
    assert torch.equal(group_advantages(torch.ones(8), 4, "group_std"), torch.zeros(8))


def test_numerical_parity_with_archived_am_source(config, numerical):
    path = Path(__file__).resolve().parents[1] / "archive/am_poc/mnist_distributional_rl.py"
    spec = importlib.util.spec_from_file_location("archived_am_reference", path)
    source = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = source
    spec.loader.exec_module(source)
    base, sampler, labels, rollout = numerical
    old_sampler = source.DDPMSampler(SCHEDULE, 4, torch.device("cpu"))
    with isolated_rng(100):
        old = old_sampler.sample(base, base, len(labels), 4, True, labels=labels)
    for key in rollout:
        torch.testing.assert_close(rollout[key], old[key], atol=0, rtol=0)
    for kind in ("grpo", "am"):
        net = copy.deepcopy(base).requires_grad_(True)
        reference = copy.deepcopy(net)
        cfg = optimizer_config(config, config.specs[kind + "_class"])
        a = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0)
        b = torch.optim.AdamW(reference.parameters(), lr=1e-5, weight_decay=0)
        with isolated_rng(300):
            getattr(source, kind + "_update")(reference, base, sampler, rollout, LabelReward(), b, cfg, 4)
        with isolated_rng(300):
            (grpo_update if kind == "grpo" else am_update)(
                net, base, sampler, rollout, LabelReward(), a, cfg, 4
            )
        for key in net.state_dict():
            torch.testing.assert_close(net.state_dict()[key], reference.state_dict()[key], atol=0, rtol=0)
