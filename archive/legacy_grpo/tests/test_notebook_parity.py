"""Numerical regression against actual supplied code, not rewritten expected formulas."""

import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from mnist_ft.diffusion import build_model, build_scheduler, ddpm_posterior, sample_ddpm
from mnist_ft.grpo import group_advantages, policy_update
from mnist_ft.networks import MNISTClassifier, OnlineDiscriminator
from mnist_ft.utils import stream_seed


@pytest.fixture
def original(config):
    notebook = Path(__file__).resolve().parents[1] / "context/notebook926290d9c3-2.ipynb"
    names = {
        "amp_context",
        "model_epsilon",
        "ddpm_posterior",
        "transition_log_prob",
        "group_advantages",
        "grpo_policy_update",
        "MNISTClassifier",
        "OnlineDiscriminator",
    }
    nodes = []
    for cell in json.loads(notebook.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or "%pip" in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                nodes.append(node)
    import contextlib

    ns = dict(
        torch=torch,
        nn=nn,
        np=np,
        pd=pd,
        contextlib=contextlib,
        GRPO=SimpleNamespace(**config["rl"]),
        BUDGET=SimpleNamespace(**config["rl"]),
        stream_seed=lambda i: stream_seed(config["seed"], i),
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(notebook), "exec"), ns)
    return ns


def test_unchanged_networks(original):
    for name, cls in [("MNISTClassifier", MNISTClassifier), ("OnlineDiscriminator", OnlineDiscriminator)]:
        torch.manual_seed(9)
        a = cls().eval()
        torch.manual_seed(9)
        b = original[name]().eval()
        x = torch.randn(4, 1, 28, 28)
        assert torch.equal(a(x), b(x))


def test_group_reward_parity(config, original):
    rewards = torch.tensor([0.0, 1.0, 1.0, 1.0])
    actual = group_advantages(rewards, 2, 2)
    expected = original["group_advantages"](rewards, 2, 2)
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)
    assert torch.equal(actual[0][2:], torch.zeros(2))


def test_posterior_and_policy_update_parity(config, original):
    config["model"]["conditional"] = False
    model, scheduler = build_model(config), build_scheduler(config)
    x = torch.randn(3, 1, 28, 28)
    t, prev = torch.tensor([15, 10, 5]), torch.tensor([10, 5, 0])
    actual = ddpm_posterior(model, scheduler, x, t, prev, torch.device("cpu"), False)
    expected = original["ddpm_posterior"](model, scheduler, x, t, prev, torch.device("cpu"), False)
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)
    _, traj = sample_ddpm(
        model, scheduler, 4, 4, torch.device("cpu"), 45, record_trajectory=True, use_amp=False
    )
    clone = copy.deepcopy(model)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-5, weight_decay=1e-4) for m in (model, clone)]
    scalers = [torch.amp.GradScaler("cuda", enabled=False) for _ in range(2)]
    advantages = torch.tensor([-1.0, 1.0, -1.0, 1.0])
    policy_update(
        model, scheduler, optimizers[0], scalers[0], traj, advantages, torch.device("cpu"), 1, config
    )
    original["grpo_policy_update"](
        clone, scheduler, optimizers[1], scalers[1], traj, advantages, torch.device("cpu"), 1
    )
    for key, value in model.state_dict().items():
        assert torch.equal(value, clone.state_dict()[key]), key
