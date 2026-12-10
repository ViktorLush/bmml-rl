import numpy as np
import torch
from mnist_ft.grpo import combined_reward
from mnist_ft.discriminator import step
from mnist_ft.networks import OnlineDiscriminator
from mnist_ft.metrics import feature_frechet, mmd_rbf, manifold_metrics, duplicate_metrics
from mnist_ft.utils import atomic_json


def test_reward_and_discriminator_detach():
    task, logits = torch.tensor([0.0, 1.0]), torch.tensor([-2.0, 3.0])
    assert torch.allclose(combined_reward(task, logits, 0.1), torch.tensor([-0.2, 1.3]))
    assert torch.equal(combined_reward(task, logits, 0.0), task)
    fake = torch.randn(4, 1, 28, 28, requires_grad=True)
    model = OnlineDiscriminator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    row = step(model, optimizer, fake, torch.randn_like(fake), torch.device("cpu"))
    assert fake.grad is None
    assert row["discriminator_gradient_norm"] > 0


def test_metric_edge_cases_and_json(tmp_path):
    x = torch.randn(30, 8)
    assert feature_frechet(x, x) < 1e-8
    assert abs(mmd_rbf(x, x)) < 1e-6
    assert mmd_rbf(torch.zeros(5, 8), torch.zeros(5, 8)) == 0
    assert all(np.isnan(x) for x in manifold_metrics(x, x[:2]))
    images = torch.zeros(30, 1, 28, 28)
    result = duplicate_metrics(x, images, x)
    assert result["exact_duplicate_fraction"] > 0.9
    p = tmp_path / "finite.json"
    atomic_json({"undefined": float("nan"), "infinite": float("inf")}, p)
    assert p.read_text().count("null") == 2


def test_empty_target_evaluation_is_undefined(tmp_path):
    import json
    from torch import nn
    from mnist_ft.evaluation import evaluate_generated

    class ConstantClassifier(nn.Module):
        def forward(self, x, return_features=False):
            logits = torch.zeros(len(x), 10)
            features = torch.zeros(len(x), 4)
            return (logits, features) if return_features else logits

    images = torch.zeros(8, 1, 28, 28)
    refs = dict(
        data_images=images,
        data_features=torch.randn(8, 4),
        data_labels=torch.arange(8),
        target_features=torch.randn(3, 4),
        target_labels=torch.tensor([5, 6, 7]),
    )
    metrics, _, _, _ = evaluate_generated(
        images * 2 - 1,
        ConstantClassifier(),
        ConstantClassifier(),
        refs,
        torch.device("cpu"),
        tmp_path,
        "empty",
        noise_calibration={"clean": {"background_std_mean": 0.0}},
    )
    assert np.isnan(metrics["fid_target_conditional"])
    assert np.isnan(metrics["target_class_tv"])
    assert metrics["evaluation_task_success"] == 0
    saved = json.loads((tmp_path / "empty_metrics.json").read_text())
    assert saved["fid_target_conditional"] is None


def test_matched_reward_uses_full_metrics():
    import pandas as pd
    from mnist_ft.evaluation import matched_reward_table

    history = pd.DataFrame(
        [
            {"method": "baseline", "iteration": 10, "evaluation_task_success": 0.81},
            {"method": "discriminator", "iteration": 20, "evaluation_task_success": 0.805},
        ]
    )
    rows = matched_reward_table(history)
    assert rows.iloc[1]["status"] == "matched_on_full_evaluation"
    assert rows.iloc[1]["baseline_iteration"] == 10
    assert rows.iloc[-1]["status"] == "no_comparable_evaluated_checkpoints"
