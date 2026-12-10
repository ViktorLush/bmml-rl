"""The discriminator head of the repository: it loads strictly and scores feature vectors and class ids."""

import importlib.util
from pathlib import Path

import pytest
import torch

torch = pytest.importorskip("torch")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "author_replay" / "discriminator_dino.py"
HEAD = Path(__file__).resolve().parents[1] / "checkpoints" / "discriminator_dino_r1_step_1000.pt"
MODULE = importlib.util.spec_from_file_location("discriminator_dino", SCRIPT)
discriminator = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(discriminator)


def test_the_head_loads_strictly_and_scores_every_class():
    head = discriminator.load_head(HEAD, torch.device("cpu"))
    assert not head.training and all(not parameter.requires_grad for parameter in head.parameters())
    assert sum(parameter.numel() for parameter in head.parameters()) == 907241
    assert head.class_embedding.weight.shape == (1000, 512) and head.hidden.weight.shape == (512, 768)
    torch.manual_seed(0)
    features = torch.randn(6, 768)
    labels = torch.tensor([0, 104, 999, 104, 104, 0])
    logits = head(features, labels)
    assert logits.shape == (6,) and torch.isfinite(logits).all()
    # The same feature with the same class gives the same logit, with another class another logit
    again = head(features[:1].expand(2, -1), torch.tensor([104, 0]))
    assert again[0] != again[1]
    torch.testing.assert_close(head(features[:1], torch.tensor([104])), again[:1])


def test_the_reward_passes_the_uint8_grid_and_the_labels():
    head = discriminator.load_head(HEAD, torch.device("cpu"))
    calls = []

    class Encoder(torch.nn.Module):
        def forward(self, images):
            calls.append(images.detach().clone())
            return images.mean((1, 2, 3))[:, None].expand(-1, 768)

    reward = discriminator.DiscriminatorReward(Encoder(), head)
    images = torch.rand(5, 3, 64, 64) * 2 - 1
    labels = torch.tensor([104, 104, 3, 3, 104])
    logits = reward(images, labels, microbatch=2)
    assert logits.shape == (5,) and len(calls) == 3
    # Images off the uint8 grid are rounded onto it before they reach the encoder
    assert torch.equal(calls[0], discriminator.quantize_like_training(images[:2]))
    assert torch.equal(calls[1], discriminator.quantize_like_training(images[2:4]))
