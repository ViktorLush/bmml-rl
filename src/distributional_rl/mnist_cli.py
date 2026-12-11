"""Prepare, train, evaluate and export the conditional MNIST experiment suite."""

import argparse
import json
from pathlib import Path

import yaml

from distributional_rl.config.mnist import Config, build_config, load_config, validate


def run_stage(stage: str, values: dict):
    """Run one dataset-specific stage with a fully resolved public recipe."""
    config = build_config(values)
    if stage == "train":
        from distributional_rl.training.mnist_preparation import prepare_experiment_suite

        prepare_experiment_suite(config)
    if stage == "evaluate":
        checkpoint = Path(config.output) / "runs" / config.experiment / "checkpoints" / "latest.pt"
        if not checkpoint.is_file() and not checkpoint.with_name("previous.pt").is_file():
            raise FileNotFoundError(f"Missing MNIST training checkpoint: {checkpoint}")
    return _run(stage, config)


def _run(stage, config, *, extended=False, compact=False):
    if stage == "audit":
        from distributional_rl.data.mnist_audit import inspect_inputs

        return inspect_inputs(config, Path(config.output) / "input_audit.json")
    if stage == "prepare":
        from distributional_rl.training.mnist_preparation import prepare_experiment_suite

        return prepare_experiment_suite(config)
    if stage == "train":
        from distributional_rl.training.mnist_runner import run_experiments

        return run_experiments(config)
    if stage == "evaluate":
        from distributional_rl.evaluation.mnist import evaluate_experiments

        return evaluate_experiments(config, extended)
    if stage == "report":
        from distributional_rl.reporting.mnist import generate_report

        return generate_report(config)
    if stage == "export":
        from distributional_rl.reporting.artifacts import export_artifacts

        return export_artifacts(config, compact)
    raise ValueError(f"Unknown MNIST stage: {stage}")


def _legacy_key(key):
    # Previous CLI input files used flat run fields and the name 'model'.
    head, dot, tail = key.partition(".")
    if head == "model":
        return "backbone" + dot + tail
    if head in ("output", "smoke", "seed", "split_seed", "experiments"):
        return "run." + key
    return key


def _fields(mapping, prefix=""):
    for key, value in mapping.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _fields(value, name + ".")
        else:
            yield f"{_legacy_key(name)}={json.dumps(value)}"


def _snapshot(values):
    if "specs" in values:
        if (
            "provenance_policy" not in values["model"]
            or "matched_task_accuracy_tolerance" not in values["plotting"]
        ):
            # Migrate older worker snapshots using the operational and reporting
            # settings of their recipe. Preserve all saved science fields.
            recipe = (
                "smoke_mnist_grpo_class"
                if values["smoke"]
                else f"train_midtrain_mnist_{values['experiment']}"
            )
            policy = load_config(recipe)
            values["model"].setdefault("provenance_policy", policy.model["provenance_policy"])
            values["runner"] = {**policy.runner, **values["runner"]}
            values["plotting"] = {**policy.plotting, **values["plotting"]}
        return Config(**values)

    # v0.2 snapshots stored the method name and scientifically relevant numeric
    # settings, with the frozen conditional architecture represented by flags.
    selected = values["experiment"]
    recipe = "smoke_mnist_grpo_class" if values["smoke"] else f"train_midtrain_mnist_{selected}"
    if not values["model"].pop("conditional") or not values["discriminator"].pop("conditional"):
        raise ValueError("Unsupported unconditional MNIST snapshot")
    values["hardware"].pop("require_two_gpus")
    values["runner"].pop("evaluate_checkpoints")
    values["runner"].pop("poll_seconds")
    methods = {"grpo": values.pop("grpo"), "am": values.pop("am"), "sft": {}}
    for key in ("groups", "group_size"):
        values["training"][key] = methods["grpo"].pop(key)
    values.pop("experiment")
    names = values.pop("experiments")
    requested = list(dict.fromkeys([selected, *names]))
    config = load_config(recipe, list(_fields(values)), experiments=requested)
    for method in config.methods.values():
        method.update(methods[method["name"]])
    config.experiment, config.experiments = selected, names
    validate(config)
    return config


def _configuration(args):
    recipe = args.config_name
    overrides = []
    selected = args.experiment
    saved = None
    for filename in args.config:
        path = Path(filename)
        if path.parts[-2:] == ("configs", "common.yaml"):
            continue
        if path.parts[-2:] == ("configs", "kaggle.yaml"):
            overrides.append("run.output=/kaggle/working/results")
        elif path.parts[-2:] == ("configs", "smoke.yaml"):
            recipe = "smoke_mnist_grpo_class"
        elif path.parent.name == "experiments":
            selected = path.stem
        elif path.stem.startswith(("train_midtrain_", "smoke_mnist_")):
            recipe = path.stem
        else:
            values = yaml.safe_load(path.read_text())
            if "experiment" in values:
                saved = _snapshot(values)
            else:
                overrides.extend(_fields(values))

    for expression in args.overrides:
        key, value = expression.split("=", 1)
        overrides.append(f"{_legacy_key(key)}={value}")
    if saved is not None:
        # Worker and archive snapshots contain every previously bound objective.
        # Apply path changes without looking up a contemporary training recipe.
        for expression in overrides:
            key, raw = expression.split("=", 1)
            key = key.removeprefix("run.")
            key = "model." + key[9:] if key.startswith("backbone.") else key
            value = yaml.safe_load(raw)
            if "." in key:
                section, field = key.split(".", 1)
                target = getattr(saved, section)
                if field not in target:
                    raise ValueError(f"Unknown configuration key: {key}")
                target[field] = value
            elif hasattr(saved, key):
                setattr(saved, key, value)
            else:
                raise ValueError(f"Unknown configuration key: {key}")
        validate(saved)
        return saved if args.all else saved.for_experiment(selected or saved.experiment)

    if selected and not args.all and not recipe.startswith("smoke_mnist_"):
        recipe = f"train_midtrain_mnist_{selected}"
    config = load_config(
        recipe,
        overrides,
        experiments=[selected] if selected and not args.all else None,
        all_experiments=args.all,
    )
    if selected and not args.all:
        return config.for_experiment(selected)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["audit", "prepare", "train", "evaluate", "report", "export", "worker"]
    )
    parser.add_argument("-cn", "--config-name", default="train_midtrain_mnist_grpo_class")
    parser.add_argument("--config", action="append", default=[], help="Legacy input file or saved snapshot")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--experiment")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extended", action="store_true", help="Evaluate every saved policy snapshot")
    export_mode = parser.add_mutually_exclusive_group()
    export_mode.add_argument("--compact", action="store_true")
    export_mode.add_argument(
        "--both", action="store_true", help="Export compact and complete archives independently"
    )
    parser.add_argument("--worker-config")
    args = parser.parse_args(argv)
    if args.stage == "worker":
        if not args.worker_config:
            parser.error("worker requires --worker-config")
        c = _snapshot(json.loads(Path(args.worker_config).read_text()))
        validate(c)
        import signal

        import torch

        from distributional_rl.runtime.mnist import setup_device
        from distributional_rl.training.mnist import run

        def terminate(signum, frame):
            raise KeyboardInterrupt("Worker terminated; resume from last committed checkpoint")

        signal.signal(signal.SIGTERM, terminate)
        try:
            run(c, setup_device(c, logical_device=0))
        except torch.cuda.OutOfMemoryError:
            raise SystemExit(75)
        return

    config = _configuration(args)
    if args.resume:
        config.runner["resume"] = True
    if args.stage == "export" and args.both:
        from distributional_rl.reporting.artifacts import export_suite

        print(json.dumps(export_suite(config), indent=2))
        return
    result = _run(args.stage, config, extended=args.extended, compact=args.compact)
    if args.stage == "audit":
        print(json.dumps(result, indent=2))
    if args.stage == "export":
        print(result)


if __name__ == "__main__":
    main()
