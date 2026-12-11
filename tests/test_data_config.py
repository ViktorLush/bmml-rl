import numpy as np
import pytest

from distributional_rl.config.mnist import load_config
from distributional_rl.data.mnist import load_data, make_splits, validate_dataset


def test_permission_boundary_and_splits(config):
    data = load_data(config.data["path"])
    validate_dataset(config, data)
    parts = make_splits(data, config.split_seed, config.data["validation_fraction"])
    allowed = ~data["is_corrupted"] & ~data["source_is_test"]
    for key in ("train", "validation", "target_train", "target_validation"):
        assert allowed[parts[key]].all()
        assert not data["source_is_test"][parts[key]].any()
    assert np.array_equal(parts["test"], np.flatnonzero(data["source_is_test"]))
    assert set(data["labels"][parts["train"]]) == set(range(10))
    assert set(data["labels"][parts["target_train"]]) == set(range(5, 10))
    assert not np.intersect1d(parts["train"], parts["validation"]).size
    for key, value in make_splits(data, config.split_seed, config.data["validation_fraction"]).items():
        assert np.array_equal(value, parts[key])


def test_strict_configuration_and_registry():
    recipe = "train_mnist_grpo_class"
    c = load_config(recipe, all_experiments=True)
    assert c.seed == 0 and c.split_seed == 2026
    assert c.training["iterations"] == 500 and c.sampler["steps"] == 100
    assert c.methods["grpo_class"]["ppo_epochs"] == 2 and c.statistics["buffer_size"] == 512
    for override in (
        "run.seed=42",
        "training.typo=1",
        "hardware.accelerator=mps",
        "sampler.terminal_decoder=policy",
        "discriminator.type=online",
        "rewards.task_type=binary",
        "training.precision=fp16",
    ):
        with pytest.raises(ValueError):
            load_config(recipe, [override])
    for name in c.experiments:
        assert c.specs[name]["id"] == name
    with pytest.raises(ValueError):
        c.for_experiment("../secret")
    d = c.specs["grpo_disc"]
    assert d["task_weight"] == 0 and d["distribution_weight"] == 1
    assert c.specs["grpo_class_disc_003"]["distribution_weight"] == 0.03


@pytest.mark.parametrize("audited", [False, True])
def test_saved_protocol_remains_compatible(audited):
    import json
    from copy import deepcopy
    from pathlib import Path

    from distributional_rl.mnist_cli import _snapshot
    from distributional_rl.runtime.provenance import verify_protocol

    root = Path(__file__).resolve().parents[1]
    examples = json.loads((root / "reports/configuration_examples.json").read_text())["examples"]
    for entry in examples.values():
        values = deepcopy(entry["resolved_config"])
        if not audited:
            del values["model"]["provenance_policy"]
        config = _snapshot(deepcopy(values))
        # The exact fields hashed by v0.2, including both optimizer sections.
        for key in ("output", "experiments", "experiment", "runner", "plotting"):
            del values[key]
        del values["data"]["path"], values["model"]["pretrained_path"], values["classifier"]["artifacts"]
        values["hardware"] = {"precision": values["training"]["precision"]}
        manifest = {
            "implementation_sha256": (
                "4c0bf9d4a3e69eeefadb1368ba7ef28665853cd1942c73135df56c015ae3091c"
                if audited
                else "d034f97e70b9305df2721bab296f01a34e8ecb7aa209c97d8be629c29da16329"
            ),
            "scientific_config": values,
        }
        verify_protocol(config, manifest)
        config.methods[config.experiment]["training_times"] += 1
        with pytest.raises(ValueError, match="optimizer configuration"):
            verify_protocol(config, manifest)


def test_published_composed_protocol_survives_recipe_rename(config):
    from distributional_rl.runtime.mnist import scientific_config
    from distributional_rl.runtime.provenance import verify_protocol

    manifest = {
        # Implementation recorded by the published db5f243 training package.
        "implementation_sha256": "56e7cbb33c55149e8efdac76b13dd71bda124174f1dafd5b21ec951da35307fa",
        "scientific_config": scientific_config(config),
    }
    verify_protocol(config, manifest)
    with pytest.raises(ValueError, match="implementation changed"):
        verify_protocol(config, {**manifest, "implementation_sha256": "0" * 64})
    config.training["reference_strength"] *= 2
    with pytest.raises(ValueError, match="scientific configuration changed"):
        verify_protocol(config, manifest)
