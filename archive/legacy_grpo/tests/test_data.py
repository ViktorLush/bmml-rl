import numpy as np
import pytest
from mnist_ft.data import corrupt, load_data, splits, Images
from mnist_ft.config import load_config


def test_exact_corruption_and_split(config):
    data = load_data(config["data"]["path"])
    assert data["is_corrupted"].sum() == 240
    assert np.array_equal(data["observed"][~data["is_corrupted"]], data["clean"][~data["is_corrupted"]])
    again = corrupt(data["clean"], data["labels"], data["source_is_test"])
    assert np.array_equal(again["observed"], data["observed"])
    split = splits(data, 42)
    assert not np.intersect1d(
        np.r_[split["reward_train"], split["reward_val"]],
        np.r_[split["evaluation_train"], split["evaluation_val"]],
    ).size
    for name in (
        "reward_train",
        "reward_val",
        "evaluation_train",
        "evaluation_val",
        "discriminator_train",
        "discriminator_val",
    ):
        assert not data["source_is_test"][split[name]].any()
    x, y = Images(data, split["train"], "observed", True)[0]
    assert x.min() >= -1 and x.max() <= 1 and x.shape == (1, 28, 28)


def test_gaussian_sigma_in_unclipped_domain():
    # Midgray minimizes saturation; expected std includes small known clipping effect.
    clean = np.full((1000, 28, 28), 128, np.uint8)
    result = corrupt(clean, np.zeros(1000), np.arange(1000) > 800, sigma=0.1)
    noise = (result["observed"][result["is_corrupted"]].astype(float) - 128) / 255
    assert abs(noise.std() - 0.1) < 0.001
    assert abs(noise.mean()) < 0.001


def test_invalid_config_and_archive(config, tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        load_config([], ["rl.typo=1"])
    with pytest.raises(ValueError, match="at least"):
        load_config([], ["rl.training_steps=1"])
    p = tmp_path / "bad.npz"
    np.savez(p, clean=np.zeros((1, 28, 28)))
    with pytest.raises(ValueError, match="Missing NPZ"):
        load_data(p)
