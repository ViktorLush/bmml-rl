"""One strict, serializable configuration and YAML-backed experiment registry."""

from copy import deepcopy
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any
import yaml


@dataclass
class Config:
    seed: int
    split_seed: int
    output: str
    smoke: bool
    experiment: str
    experiments: list[str]
    data: dict[str, Any]
    model: dict[str, Any]
    classifier: dict[str, Any]
    discriminator: dict[str, Any]
    training: dict[str, Any]
    sampler: dict[str, Any]
    grpo: dict[str, Any]
    am: dict[str, Any]
    statistics: dict[str, Any]
    rewards: dict[str, Any]
    evaluation: dict[str, Any]
    checkpoint: dict[str, Any]
    hardware: dict[str, Any]
    runner: dict[str, Any]
    plotting: dict[str, Any]

    def to_dict(self) -> dict:
        return asdict(self)

    def for_experiment(self, name: str) -> "Config":
        experiment_spec(name)
        return replace(deepcopy(self), experiment=name)


def merge(base: dict, update: dict, prefix: str = "") -> dict:
    result = deepcopy(base)
    if not isinstance(update, dict):
        raise ValueError(f"Expected mapping at {prefix}")
    for key, value in update.items():
        if key not in result:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        result[key] = merge(result[key], value, f"{prefix}{key}.") if isinstance(result[key], dict) else value
    return result


def experiment_spec(name: str) -> dict:
    if not isinstance(name, str) or "/" in name or ".." in name:
        raise ValueError("Invalid experiment identifier")
    path = Path(__file__).with_name("experiment_configs") / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"Unknown experiment: {name}")
    spec = yaml.safe_load(path.read_text())
    if set(spec) != {"id", "optimizer", "distribution", "task_weight", "distribution_weight"}:
        raise ValueError("Invalid experiment schema")
    if (
        spec["id"] != name
        or spec["optimizer"] not in ("grpo", "am", "sft")
        or spec["distribution"] not in ("none", "disc", "mmd", "gkl")
    ):
        raise ValueError("Invalid optimizer/reward combination")
    if min(spec["task_weight"], spec["distribution_weight"]) < 0:
        raise ValueError("Reward weights must be nonnegative")
    if spec["optimizer"] != "sft" and spec["task_weight"] + spec["distribution_weight"] <= 0:
        raise ValueError("An RL experiment needs a nonzero reward")
    if (spec["distribution"] == "none") != (spec["distribution_weight"] == 0):
        raise ValueError("Distribution reward and weight disagree")
    return spec


def load_config(paths=(), overrides=()) -> Config:
    values = yaml.safe_load(Path(__file__).with_name("defaults.yaml").read_text())
    for path in paths:
        overlay = yaml.safe_load(Path(path).read_text()) or {}
        # An experiment overlay selects an entry in the canonical registry.
        if "id" in overlay:
            if overlay != experiment_spec(overlay["id"]):
                raise ValueError("Experiment overlay disagrees with registry")
            overlay = {"experiment": overlay["id"]}
        values = merge(values, overlay)
    for expression in overrides:
        key, value = expression.split("=", 1)
        update = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            update = {part: update}
        values = merge(values, update)
    c = Config(**values)
    validate(c)
    return c


def validate(c: Config) -> None:
    if c.model["provenance_policy"] not in ("report", "require_train_only"):
        raise ValueError("model.provenance_policy must be report or require_train_only")
    if (
        not isinstance(c.runner["oom_retries"], int)
        or c.runner["oom_retries"] < 0
        or c.runner["min_free_gb"] < 0
    ):
        raise ValueError("Operational retry/reserve settings must be nonnegative")
    if not 0 < c.hardware["memory_fraction"] <= 1:
        raise ValueError("hardware.memory_fraction must be in (0,1]")
    if c.model["pretraining_exposure"] not in ("unknown", "train_only", "train_test"):
        raise ValueError("Declare model.pretraining_exposure as unknown, train_only or train_test")
    if c.seed != 0:
        raise ValueError("The canonical protocol fixes the experimental seed to 0; no multi-seed sweep")
    if (
        c.model["conditional"] is not True
        or c.model["num_classes"] != 10
        or c.model["target_classes"] != [5, 6, 7, 8, 9]
    ):
        raise ValueError("The canonical conditional protocol requires ten embeddings and target classes 5–9")
    if c.sampler["terminal_decoder"] != "frozen_reference" or c.sampler["timestep_spacing"] != "linspace":
        raise ValueError("The canonical sampler requires linspace and the frozen reference decoder")
    if c.sampler["prediction_type"] != "epsilon" or c.sampler["variance_type"] != "fixed_small":
        raise ValueError("Sampler requires epsilon/fixed_small")
    if c.training["precision"] != "float32" or c.sampler["precision"] != "float32":
        raise ValueError("GRPO and AM share float32; AMP is not part of this protocol")
    if c.hardware["accelerator"] not in ("cpu", "cuda") or (
        c.hardware["accelerator"] == "cpu" and not c.smoke
    ):
        raise ValueError("CUDA is required; CPU is permitted only for synthetic smoke tests")
    if (
        c.discriminator["type"] != "frozen"
        or c.discriminator["negative_source"] != "pretrained"
        or not c.discriminator["conditional"]
    ):
        raise ValueError("Only the shared frozen conditional pretrained-negative discriminator is supported")
    if c.classifier["feature_dim"] != 32 or c.discriminator["feature_dim"] != 36:
        raise ValueError("The shared representation has 32 DigitNet + 4 noise features")
    if c.training["rollout_size"] != c.grpo["groups"] * c.grpo["group_size"]:
        raise ValueError("GRPO rollout must contain complete single-condition groups")
    if c.grpo["advantage_normalization"] not in ("group_std", "center"):
        raise ValueError("Unknown advantage normalization")
    if c.discriminator["real_batch_size"] != c.discriminator["fake_batch_size"]:
        raise ValueError("Discriminator BCE needs balanced real/fake batches")
    if c.rewards["task_type"] != "log_probability":
        raise ValueError("The canonical classifier objective is requested-class log probability")
    if c.training["reference_strength"] <= 0 or c.statistics["covariance_ridge"] <= 0:
        raise ValueError("AM strength and covariance ridge must be positive")
    if not 0 < c.data["validation_fraction"] < 0.5:
        raise ValueError("Internal validation must be a nonempty clean-train subset")
    if len(c.experiments) != len(set(c.experiments)) or not c.experiments:
        raise ValueError("Choose unique experiment IDs")
    for name in [c.experiment, *c.experiments]:
        experiment_spec(name)
    positive = {
        "training": ["iterations", "rollout_size"],
        "classifier": ["epochs", "batch_size"],
        "sampler": ["steps"],
        "grpo": ["groups", "group_size", "training_times", "ppo_epochs"],
        "am": ["training_times"],
        "statistics": ["buffer_size", "refresh_every"],
        "evaluation": ["samples", "every", "reference_limit_per_class", "kid_subsets"],
        "checkpoint": ["every"],
        "hardware": ["max_microbatch", "cpu_microbatch", "threads"],
        "discriminator": ["updates", "real_batch_size", "fake_pool_size", "validation_fake_size"],
        "rewards": ["calibration_size", "calibration_floor"],
    }
    for section, keys in positive.items():
        for key in keys:
            value = getattr(c, section)[key]
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{section}.{key} must be positive")
    if c.sampler["steps"] < 2 or c.evaluation["samples"] < 10 or c.statistics["buffer_size"] < 10:
        raise ValueError("Too few transitions or conditional samples")
    if not c.rewards["mmd_bandwidths"] or min(c.rewards["mmd_bandwidths"]) <= 0:
        raise ValueError("Kernel bandwidths must be fixed positive values")
