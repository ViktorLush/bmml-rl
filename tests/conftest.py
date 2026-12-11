import json
from copy import deepcopy

import numpy as np
import pytest
import torch
from diffusers import DDPMScheduler, UNet2DModel

from distributional_rl.config.mnist import load_config
from distributional_rl.training.mnist_preparation import prepare_experiment_suite

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def smoke_config():
    from configs import recipe_names

    names = [
        name.removeprefix("train_midtrain_mnist_")
        for name in recipe_names()
        if name.startswith(
            ("train_midtrain_mnist_grpo_", "train_midtrain_mnist_am_", "train_midtrain_mnist_sft")
        )
    ]
    return load_config("smoke_mnist_grpo_class", experiments=names)


@pytest.fixture
def config(tmp_path, smoke_config):
    c = deepcopy(smoke_config)
    n = 1000
    rng = np.random.default_rng(42)
    clean = rng.integers(0, 256, (n, 28, 28), dtype=np.uint8)
    labels = np.arange(n) % 10
    corrupted = (np.arange(n) // 10) % 5 != 0
    observed = clean.copy()
    observed[corrupted] = rng.integers(0, 256, (int(corrupted.sum()), 28, 28), dtype=np.uint8)
    path = tmp_path / "data.npz"
    np.savez_compressed(
        path,
        clean=clean,
        observed=observed,
        labels=labels,
        is_corrupted=corrupted,
        source_is_test=np.arange(n) >= 800,
        metadata_json=np.array(
            json.dumps({"corruption_fraction": 0.8, "corruption_sigma": 0.35, "synthetic": True})
        ),
    )
    source = tmp_path / "pipeline"
    torch.manual_seed(0)
    net = UNet2DModel(
        sample_size=28,
        in_channels=1,
        out_channels=1,
        num_class_embeds=10,
        layers_per_block=1,
        block_out_channels=(8,),
        down_block_types=("DownBlock2D",),
        up_block_types=("UpBlock2D",),
        norm_num_groups=4,
        add_attention=False,
    )
    net.save_pretrained(source / "unet")
    DDPMScheduler(num_train_timesteps=20).save_pretrained(source / "scheduler")
    c.data["path"] = str(path)
    c.model["pretrained_path"] = str(source)
    c.output = str(tmp_path / "results")
    c.experiments = ["grpo_class", "am_mmd"]
    c.plotting["formats"] = ["png"]
    c.plotting["dpi"] = 60
    return c


@pytest.fixture
def prepared(config):
    prepare_experiment_suite(config)
    return config
