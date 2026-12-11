"""Read the original MNIST registry IDs and YAML overlay arguments using current recipes."""

import json
from pathlib import Path

import yaml

from configs import compose_recipe
from distributional_rl.config.mnist import Config, build_config, validate, validate_spec
from distributional_rl.config.mnist import experiment_spec as _spec
from distributional_rl.config.mnist import load_config as _load
from distributional_rl.mnist_cli import _fields, _legacy_key, _snapshot

__all__ = ["Config", "build_config", "experiment_spec", "load_config", "validate", "validate_spec"]


def experiment_spec(name: str) -> dict:
    if isinstance(name, dict):
        return _spec(name)
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid experiment identifier")
    spec = _spec(compose_recipe(f"train_midtrain_mnist_{name}"))
    validate_spec(name, spec)
    return spec


def load_config(paths=(), overrides=(), **recipe_options) -> Config:
    """Accept legacy lists of YAML overlays or a modern named training recipe."""
    if isinstance(paths, str) and paths.startswith(("train_midtrain_", "smoke_mnist_")):
        return _load(paths, overrides, **recipe_options)
    if isinstance(paths, (str, Path)):
        paths = [paths]
    fields = {}
    recipe = "train_midtrain_mnist_grpo_class"
    saved = None
    for filename in paths:
        path = Path(filename)
        if path.parts[-2:] == ("configs", "common.yaml"):
            continue
        if path.parts[-2:] == ("configs", "smoke.yaml"):
            recipe = "smoke_mnist_grpo_class"
        elif path.parts[-2:] == ("configs", "kaggle.yaml"):
            fields["run.output"] = "/kaggle/working/results"
        elif path.parent.name == "experiments" and not path.is_file():
            fields["experiment"] = path.stem
        else:
            overlay = yaml.safe_load(path.read_text()) or {}
            if "specs" in overlay or {"model", "grpo", "am", "experiment", "runner"} <= overlay.keys():
                saved = _snapshot(overlay)
            elif "id" in overlay:
                if overlay != experiment_spec(overlay["id"]):
                    raise ValueError("Experiment overlay disagrees with registry")
                fields["experiment"] = overlay["id"]
            else:
                for assignment in _fields(overlay):
                    key, raw = assignment.split("=", 1)
                    fields[key] = json.loads(raw)
    for assignment in overrides:
        key, raw = assignment.split("=", 1)
        fields[_legacy_key(key)] = yaml.safe_load(raw)

    selected = fields.pop("experiment", None)
    if selected and not recipe.startswith("smoke_"):
        recipe = f"train_midtrain_mnist_{selected}"
    methods = {}
    args = []
    for key, value in fields.items():
        group, _, field = key.partition(".")
        if group == "grpo" and field in ("groups", "group_size"):
            key = f"training.{field}"
        elif group in ("grpo", "am"):
            methods.setdefault(group, {})[field] = value
            continue
        args.append(f"{key}={json.dumps(value)}")

    if saved is not None:
        for assignment in args:
            key, raw = assignment.split("=", 1)
            key = key.removeprefix("run.")
            group, dot, field = key.partition(".")
            group = "model" if group == "backbone" else group
            if dot:
                target = getattr(saved, group)
                if field not in target:
                    raise ValueError(f"Unknown configuration key: {key}")
                target[field] = json.loads(raw)
            else:
                if not hasattr(saved, group):
                    raise ValueError(f"Unknown configuration key: {key}")
                setattr(saved, group, json.loads(raw))
        config = saved
    else:
        config = _load(recipe, args, all_experiments=True, **recipe_options)
    if selected and selected not in config.specs:
        variant = _load(recipe, args, experiments=[selected])
        config.methods[selected] = variant.methods[selected]
        config.specs[selected] = variant.specs[selected]
    if selected:
        config.experiment = selected
    for method in config.methods.values():
        for key, value in methods.get(method["name"], {}).items():
            if key not in method or key == "name":
                raise ValueError(f"Unknown {method['name']} option: {key}")
            method[key] = value
    validate(config)
    return config
