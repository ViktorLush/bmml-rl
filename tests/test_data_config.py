import numpy as np
import pytest
from mnist_ft.config import load_config, experiment_spec
from mnist_ft.data import load_data, make_splits, validate_dataset


def test_permission_boundary_and_splits(config):
    data = load_data(config.data["path"])
    validate_dataset(config, data)
    parts = make_splits(data)
    allowed = ~data["is_corrupted"] & ~data["source_is_test"]
    for key in ("train", "validation", "target_train", "target_validation"):
        assert allowed[parts[key]].all()
        assert not data["source_is_test"][parts[key]].any()
    assert np.array_equal(parts["test"], np.flatnonzero(data["source_is_test"]))
    assert set(data["labels"][parts["train"]]) == set(range(10))
    assert set(data["labels"][parts["target_train"]]) == set(range(5, 10))
    assert not np.intersect1d(parts["train"], parts["validation"]).size
    for key, value in make_splits(data).items():
        assert np.array_equal(value, parts[key])


def test_strict_configuration_and_registry():
    c = load_config()
    assert c.seed == 0 and c.split_seed == 2026
    assert c.training["iterations"] == 500 and c.sampler["steps"] == 100
    assert c.grpo["ppo_epochs"] == 2 and c.statistics["buffer_size"] == 512
    for override in (
        "seed=42",
        "training.typo=1",
        "hardware.accelerator=mps",
        "sampler.terminal_decoder=policy",
        "discriminator.type=online",
        "rewards.task_type=binary",
        "training.precision=fp16",
    ):
        with pytest.raises(ValueError):
            load_config([], [override])
    for name in c.experiments:
        assert experiment_spec(name)["id"] == name
    with pytest.raises(ValueError):
        experiment_spec("../secret")
    d = experiment_spec("grpo_disc")
    assert d["task_weight"] == 0 and d["distribution_weight"] == 1
    assert experiment_spec("grpo_class_disc_003")["distribution_weight"] == 0.03
