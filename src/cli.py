"""Compose one recipe and dispatch to its dataset's training or evaluation pipeline."""

import argparse
import json
from pathlib import Path

from configs import compose_recipe, dump_config, recipe_names


def _run(stage, argv):
    descriptions = {
        "train": "Fine-tune a diffusion policy on MNIST or ImageNet64.",
        "evaluate": "Generate and evaluate samples with a saved policy.",
        "metrics": "Score exported samples against the real data for a recipe.",
    }
    parser = argparse.ArgumentParser(description=descriptions[stage])
    recipe = parser.add_mutually_exclusive_group(required=True)
    recipe.add_argument("-cn", "--config-name", help="Entry recipe under src/configs, with or without .yaml")
    recipe.add_argument("--list", action="store_true", help="List training recipes")
    parser.add_argument("--print-config", action="store_true", help="Print the resolved YAML and exit")
    if stage == "metrics":
        parser.add_argument("--samples", type=Path, help="MNIST samples directory or ImageNet *_samples.pt")
    parser.add_argument(
        "overrides", nargs="*", metavar="field=value", help="Set a component field for this run"
    )
    args = parser.parse_intermixed_args(argv)
    if args.list:
        print("\n".join(recipe_names()))
        return

    try:
        cfg = compose_recipe(args.config_name.removesuffix(".yaml"), args.overrides)
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_config:
        print(dump_config(cfg), end="")
        return

    if stage == "metrics":
        if args.samples is None:
            parser.error("--samples is required to score saved images")
        from distributional_rl.metrics.saved import score

        print(json.dumps(score(cfg, args.samples), indent=2, allow_nan=False))
        return

    dataset = cfg["data"]["name"]
    if dataset == "mnist":
        from distributional_rl.mnist_cli import run_stage

        run_stage(stage, cfg)
    elif dataset == "imagenet":
        from distributional_rl.training import imagenet_runner as runner

        if stage == "train":
            runner.train(cfg)
        else:
            runner.evaluate(cfg)
    else:
        parser.error(f"Unknown dataset {dataset!r}")


def train(argv=None):
    _run("train", argv)


def evaluate(argv=None):
    _run("evaluate", argv)


def metrics(argv=None):
    _run("metrics", argv)
