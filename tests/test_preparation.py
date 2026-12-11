import json
from pathlib import Path

import pytest
import torch

from distributional_rl.runtime.mnist import load_checkpoint, model_hash
from distributional_rl.training.mnist_preparation import (
    load_shared,
    matched_real,
    prepare_experiment_suite,
    verify_shared,
)


def test_shared_preparation_cache_and_frozen_models(prepared):
    c = prepared
    shared = load_shared(c, torch.device("cpu"))
    root = Path(c.output) / "shared"
    before = model_hash(shared.discriminator)
    assert all(
        not p.requires_grad
        for model in (shared.base, shared.features, shared.evaluator, shared.discriminator)
        for p in model.parameters()
    )
    assert len(shared.calibration) == 4 and min(shared.calibration.values()) >= 0.001
    assert len(shared.base_statistics["features"]) == c.statistics["buffer_size"]
    assert shared.features.center.shape == (36,) and shared.features.scale.min() >= 0.05
    assert model_hash(shared.features.encoder) != model_hash(shared.evaluator.encoder)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    assert manifest["official_test_used_for_training"] is False
    sums = verify_shared(c)["files"].copy()
    prepare_experiment_suite(c)
    assert verify_shared(c)["files"] == sums
    assert model_hash(load_shared(c, torch.device("cpu")).discriminator) == before
    tensors = load_checkpoint(root / "training_data.pt")
    with torch.no_grad():
        raw = shared.features.raw(tensors["train_x"])
    torch.testing.assert_close(shared.features.center, raw.mean(0))
    torch.testing.assert_close(shared.features.scale, raw.std(0).clamp_min(0.05))


def test_class_matched_real_sampling():
    z = torch.arange(40).view(10, 4).float()
    y = torch.tensor([5, 6, 7, 8, 9] * 2)
    requested = torch.tensor([9, 9, 5, 8, 6, 6, 7])
    real, conditions = matched_real(z, y, requested)
    assert torch.equal(conditions, requested)
    for i, cl in enumerate(requested):
        assert any(torch.equal(real[i], v) for v in z[y == cl])


def test_unconditional_checkpoint_rejected(config):
    from diffusers import UNet2DModel

    from distributional_rl.samplers.mnist import load_reference

    net = UNet2DModel(
        sample_size=28,
        in_channels=1,
        out_channels=1,
        layers_per_block=1,
        block_out_channels=(8,),
        down_block_types=("DownBlock2D",),
        up_block_types=("UpBlock2D",),
        norm_num_groups=4,
        add_attention=False,
    )
    net.save_pretrained(Path(config.model["pretrained_path"]) / "unet")
    with pytest.raises(ValueError, match="conditional DDPM"):
        load_reference(config.model["pretrained_path"], torch.device("cpu"))
