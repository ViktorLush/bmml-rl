"""Contract for the public Hydra recipe names and packaged configuration files."""

from importlib.resources import files

import pytest
import yaml
from omegaconf import OmegaConf

from configs import compose_recipe, dump_config, recipe_names
from distributional_rl.config.imagenet import build_config as build_imagenet_config
from distributional_rl.config.mnist import build_config as build_mnist_config


def test_training_matrix_covers_task_only_distribution_only_and_regularization():
    public = set(recipe_names())
    for dataset in ("mnist", "imagenet"):
        for method in ("grpo", "am"):
            for objective in ("class", "disc", "mmd", "gkl", "class_disc", "class_mmd", "class_gkl"):
                assert f"train_midtrain_{dataset}_{method}_{objective}" in public
        assert f"train_midtrain_{dataset}_sft" in public
    assert "train_midtrain_imagenet_grpo_catkl" in public
    assert "train_midtrain_mnist_grpo_class_disc_003" in public
    assert "train_midtrain_mnist_grpo_class_disc_010" in public
    assert "train_midtrain_mnist_am_class_disc_003" in public
    assert "train_midtrain_mnist_am_class_disc_010" in public
    assert all(not name.startswith("smoke_") for name in public)


def test_training_components_use_capitalized_yaml_booleans():
    root = files("configs")
    for group in root.iterdir():
        if not group.is_dir():
            continue
        for component in group.iterdir():
            if not component.name.endswith(".yaml"):
                continue
            for token in yaml.scan(component.read_text()):
                if isinstance(token, yaml.ScalarToken) and token.style is None:
                    if token.value.lower() in {"true", "false", "yes", "no", "on", "off"}:
                        assert token.value in {"True", "False"}, component.name


@pytest.mark.parametrize("name", recipe_names(include_fixtures=True))
def test_entry_composes_its_named_dataset_method_and_objective(name):
    entry = yaml.safe_load(files("configs").joinpath(f"{name}.yaml").read_text())
    assert set(entry) == {"defaults"}
    assert all("override " not in str(choice) for choice in entry["defaults"])
    assert any(isinstance(choice, dict) and "backbone" in choice for choice in entry["defaults"])
    cfg = compose_recipe(name)
    dataset, identifier = name.removeprefix("train_midtrain_").removeprefix("smoke_").split("_", 1)
    assert cfg["data"]["name"] == dataset
    assert cfg["backbone"]["name"] == {"mnist": "conditional_ddpm", "imagenet": "uvit_m4"}[dataset]
    method = cfg["method"]["name"]
    objective = cfg["objective"]
    expected_id = "sft" if method == "sft" else f"{method}_{objective['name']}"
    assert identifier.removeprefix("prepared_classifiers_").removeprefix("train_only_") == expected_id
    assert objective["distribution_weight"] >= 0
    assert objective["task_weight"] >= 0
    assert (objective["distribution"] == "none") == (objective["distribution_weight"] == 0)
    if method != "sft":
        assert objective["task_weight"] + objective["distribution_weight"] > 0
    if method != "grpo":
        assert "ppo_epochs" not in cfg["method"]
        assert "grpo" not in cfg
    if dataset == "mnist":
        assert build_mnist_config(cfg).experiment == expected_id
    else:
        assert build_imagenet_config(cfg).runs == (expected_id,)


def test_mnist_provenance_policy_and_overnight_defaults():
    default = compose_recipe("train_midtrain_mnist_grpo_class")
    verified = compose_recipe("train_midtrain_mnist_train_only_grpo_class")
    assert verified["backbone"].pop("provenance_policy") == "require_train_only"
    assert default["backbone"].pop("provenance_policy") == "report"
    assert verified == default
    assert default["runner"] == {
        "resume": True,
        "continue_on_error": True,
        "oom_retries": 2,
        "min_free_gb": 1.0,
    }


def test_prepared_classifiers_match_the_production_training_signature():
    baseline = compose_recipe("train_midtrain_mnist_am_mmd")
    reuse = compose_recipe("train_midtrain_mnist_prepared_classifiers_am_mmd")
    assert reuse["classifier"].pop("artifacts") == f"{baseline['run']['output']}/shared"
    assert baseline["classifier"].pop("artifacts") is None
    assert baseline["classifier"] == reuse["classifier"]
    assert baseline["run"]["output"] != reuse["run"]["output"]


def test_overrides_are_scoped_to_one_composition():
    name = "train_midtrain_mnist_am_mmd"
    custom = compose_recipe(name, ["data.path=/mnt/mnist.npz", "training.iterations=37"])
    assert custom["data"]["path"] == "/mnt/mnist.npz"
    assert custom["training"]["iterations"] == 37
    snapshot = dump_config(custom)
    assert "smoke: False\n" in snapshot
    assert yaml.safe_load(snapshot) == custom
    assert compose_recipe(name)["training"]["iterations"] == 500
    assert (
        compose_recipe("train_midtrain_mnist_grpo_class_disc_003")["objective"]["distribution_weight"] == 0.03
    )
    for invalid in ("training.unknown=3", "+training.unknown=3", "override objective=mmd"):
        with pytest.raises(ValueError):
            compose_recipe(name, [invalid])


def test_main_arithmetic_resolver():
    compose_recipe("train_midtrain_mnist_grpo_class")
    scalar = OmegaConf.create({"n": 5, "value": "${arithmetic:'((${n} + 1) * 2 ** 3 - 1) // 2 % 7 / 4'}"})
    assert scalar.value == ((5 + 1) * 2**3 - 1) // 2 % 7 / 4
    with pytest.raises(ValueError):
        compose_recipe("not_an_entry")
