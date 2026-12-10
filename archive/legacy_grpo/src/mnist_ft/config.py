"""Explicit deep-merged YAML configuration, with strict unknown-key checking."""

from copy import deepcopy
from pathlib import Path
import json
import yaml


def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if key not in result:
            raise ValueError(f"Unknown configuration key: {key}")
        result[key] = merge(result[key], value) if isinstance(value, dict) else value
    return result


def load_config(paths, overrides=()):
    default = Path(__file__).with_name("defaults.yaml")
    config = yaml.safe_load(default.read_text())
    for path in paths:
        config = merge(config, yaml.safe_load(Path(path).read_text()) or {})
    for expression in overrides:
        key, value = expression.split("=", 1)
        update = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            update = {part: update}
        config = merge(config, update)
    validate(config)
    # Normalizes YAML tuples etc. to portable JSON.
    return json.loads(json.dumps(config))


def validate(c):
    if not 0 <= c["data"]["corruption_fraction"] <= 1 or c["data"]["sigma"] < 0:
        raise ValueError("Invalid corruption settings")
    if c["data"]["pretrain_split"] not in ("train", "train_test"):
        raise ValueError("pretrain_split must be train or train_test")
    if c["model"]["conditional"] and c["model"]["num_classes"] != 10:
        raise ValueError("MNIST requires ten class embeddings")
    if c["scheduler"]["prediction_type"] != "epsilon" or c["scheduler"]["variance_type"] != "fixed_small":
        raise ValueError("GRPO likelihood requires epsilon/fixed_small")
    if c["scheduler"]["timestep_spacing"] != "leading":
        raise ValueError("Sampler requires leading spacing ending at zero")
    r = c["rl"]
    if r["groups"] < 1 or r["group_size"] < 2 or r["lambda_dist"] < 0:
        raise ValueError("Invalid GRPO group or reward settings")
    for name in ("training_steps",):
        if not 2 <= r[name] <= c["scheduler"]["num_train_timesteps"]:
            raise ValueError("GRPO needs at least one stochastic reverse transition")
    if not 2 <= c["evaluation"]["steps"] <= c["scheduler"]["num_train_timesteps"]:
        raise ValueError("Invalid evaluation step count")
    if c["evaluation"]["samples"] < 2:
        raise ValueError("Evaluation needs at least two samples")
    if not c["model"]["condition_classes"] or any(
        x not in range(10) for x in c["model"]["condition_classes"]
    ):
        raise ValueError("condition_classes must contain MNIST labels")
    if c["model"]["dropout"] != 0:
        raise ValueError("Policy sampler/update consistency requires dropout=0")

    for section, keys in {
        "pretrain": ("epochs", "batch_size"),
        "classifiers": ("epochs", "batch_size"),
        "rl": (
            "iterations",
            "policy_epochs",
            "transition_minibatch",
            "transitions_per_epoch",
            "checkpoint_every",
            "monitor_every",
            "monitor_samples",
            "discriminator_warmup_steps",
            "discriminator_steps",
            "discriminator_batch_size",
        ),
        "evaluation": ("batch_size", "reference_limit"),
    }.items():
        for key in keys:
            if c[section][key] <= 0:
                raise ValueError(f"{section}.{key} must be positive")
