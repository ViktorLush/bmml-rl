"""Resolved settings shared by MNIST training, evaluation and checkpoint workers."""

import re
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

from configs import compose_recipe


@dataclass
class Config:
    seed: int
    split_seed: int
    output: str
    smoke: bool
    experiment: str
    experiments: list[str]
    specs: dict[str, dict]
    data: dict[str, Any]
    model: dict[str, Any]
    classifier: dict[str, Any]
    discriminator: dict[str, Any]
    training: dict[str, Any]
    sampler: dict[str, Any]
    methods: dict[str, dict]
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
        if name not in self.specs:
            raise ValueError(f"No resolved objective for {name}")
        return deepcopy(
            replace(
                self,
                experiment=name,
                experiments=[name],
                specs={name: self.specs[name]},
                methods={name: self.methods[name]},
            )
        )


def validate_spec(name: str, spec: dict) -> None:
    if (
        not re.fullmatch(r"[a-z0-9_]+", name)
        or spec["id"] != name
        or spec["optimizer"] not in ("grpo", "am", "sft")
        or spec["distribution"] not in ("none", "disc", "mmd", "gkl")
    ):
        raise ValueError(f"Invalid optimizer/reward combination for {name}")
    if min(spec["task_weight"], spec["distribution_weight"]) < 0:
        raise ValueError("Reward weights must be nonnegative")
    if spec["optimizer"] != "sft" and spec["task_weight"] + spec["distribution_weight"] <= 0:
        raise ValueError("An RL experiment needs a nonzero reward")
    if (spec["distribution"] == "none") != (spec["distribution_weight"] == 0):
        raise ValueError("Distribution reward and weight disagree")


def experiment_spec(values: dict) -> dict:
    objective = values["objective"]
    method = values["method"]["name"]
    name = "sft" if method == "sft" else f"{method}_{objective['name']}"
    return {
        "id": name,
        "optimizer": method,
        "distribution": objective["distribution"],
        "task_weight": objective["task_weight"],
        "distribution_weight": objective["distribution_weight"],
    }


def build_config(values: dict) -> Config:
    """Bind one fully resolved recipe to the MNIST research pipeline."""
    spec = experiment_spec(values)
    name = spec["id"]
    run = values["run"]
    c = Config(
        seed=run["seed"],
        split_seed=run["split_seed"],
        output=run["output"],
        smoke=run["smoke"],
        experiment=name,
        experiments=[name],
        specs={name: spec},
        data=values["data"],
        model=values["backbone"],
        classifier=values["classifier"],
        discriminator=values["discriminator"],
        training=values["training"],
        sampler=values["sampler"],
        methods={name: values["method"]},
        statistics=values["statistics"],
        rewards=values["rewards"],
        evaluation=values["evaluation"],
        checkpoint=values["checkpoint"],
        hardware=values["hardware"],
        runner=values["runner"],
        plotting=values["plotting"],
    )
    validate(c)
    return c


def load_config(recipe: str, overrides=(), *, experiments=None, all_experiments=False) -> Config:
    """Compose the requested recipes once, before preparation or worker launch."""
    values = compose_recipe(recipe, overrides)
    c = build_config(values)
    if experiments is None:
        experiments = values["run"]["experiments"] if all_experiments else [c.experiment]
    c.experiments = list(experiments)
    fixture_methods = {values["method"]["name"]: values["method"]}
    for name in c.experiments:
        if name == c.experiment:
            continue
        variant = compose_recipe(f"train_midtrain_mnist_{name}", overrides)
        spec = experiment_spec(variant)
        if spec["id"] != name:
            raise ValueError(f"Recipe for {name} selected a different objective")
        # All workers use the suite entry's output, classifier cache and input
        # audit policy. The scientific parts must agree across the cohort.
        variant["run"]["output"] = values["run"]["output"]
        variant["classifier"]["artifacts"] = values["classifier"]["artifacts"]
        variant["backbone"]["provenance_policy"] = values["backbone"]["provenance_policy"]
        if not c.smoke and any(
            variant[key] != value for key, value in values.items() if key not in ("method", "objective")
        ):
            raise ValueError(f"{name} requires its own run and output directory")
        method = variant["method"]
        if c.smoke and method["name"] != "sft":
            kind = method["name"]
            if kind not in fixture_methods:
                entry = values["run"]["fixture_methods"][kind]
                fixture_methods[kind] = compose_recipe(entry, overrides)["method"]
            method = fixture_methods[kind]
        c.specs[name] = spec
        c.methods[name] = method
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
    if c.model["num_classes"] != 10 or c.model["target_classes"] != [5, 6, 7, 8, 9]:
        raise ValueError("The canonical conditional protocol requires ten embeddings and target classes 5–9")
    if c.sampler["type"] != "stochastic_ddpm":
        raise ValueError("MNIST requires the stochastic DDPM sampler")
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
        or c.discriminator["output"] != "raw_logit"
    ):
        raise ValueError("Only the shared frozen conditional pretrained-negative discriminator is supported")
    if c.classifier["feature_dim"] != 32 or c.discriminator["feature_dim"] != 36:
        raise ValueError("The shared representation has 32 DigitNet + 4 noise features")
    if c.training["rollout_size"] != c.training["groups"] * c.training["group_size"]:
        raise ValueError("GRPO rollout must contain complete single-condition groups")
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
        if name not in c.specs:
            raise ValueError(f"No resolved objective for {name}")
        validate_spec(name, c.specs[name])
        method = c.methods[name]
        if method["name"] != c.specs[name]["optimizer"]:
            raise ValueError("Objective and optimizer disagree")
        if method["name"] != "sft" and method["training_times"] < 1:
            raise ValueError("method.training_times must be positive")
        if method["name"] == "grpo":
            if method["advantage_normalization"] not in ("group_std", "center"):
                raise ValueError("Unknown advantage normalization")
            if method["ppo_epochs"] < 1 or not 0 < method["clip_ratio"] < 1:
                raise ValueError("Invalid GRPO epochs or clip ratio")
    if c.data["name"] != "mnist" or c.model["name"] != "conditional_ddpm":
        raise ValueError("MNIST recipes require the conditional DDPM backbone")
    devices = c.hardware["devices"]
    if c.hardware["accelerator"] == "cuda" and (
        not devices or len(set(devices)) != len(devices) or any(type(i) is not int or i < 0 for i in devices)
    ):
        raise ValueError("Choose distinct nonnegative CUDA device indices")
    positive = {
        "training": ["iterations", "rollout_size", "groups", "group_size"],
        "classifier": ["epochs", "batch_size"],
        "sampler": ["steps"],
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
