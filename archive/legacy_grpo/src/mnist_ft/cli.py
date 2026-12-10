"""All stages are separately callable; no implicit expensive training on import."""

import argparse
from .config import load_config
from .utils import setup


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "pretrain", "classifiers", "rl", "evaluate", "compare"])
    parser.add_argument("--config", action="append", default=[], help="YAML overlays, in order")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key.subkey=YAML_value")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Stop at a completed epoch/iteration without changing the run signature",
    )
    parser.add_argument("--experiment", choices=["baseline", "discriminator"])
    parser.add_argument("--method", choices=["pretrained", "baseline", "discriminator", "all"], default="all")
    parser.add_argument("--checkpoint", help="Evaluate a trusted RL snapshot (one --method required)")
    parser.add_argument(
        "--all-checkpoints", action="store_true", help="Full evaluation of all saved RL snapshots (expensive)"
    )
    args = parser.parse_args(argv)
    c = load_config(args.config, args.overrides)
    device = setup(c)
    if args.stage == "prepare":
        from .data import prepare

        prepare(c)
    elif args.stage == "pretrain":
        from .pretrain import run

        run(c, device, args.resume, args.stop_after)
    elif args.stage == "classifiers":
        from .classifiers import run

        run(c, device, args.resume, args.stop_after)
    elif args.stage == "rl":
        if args.experiment is None:
            parser.error("rl requires --experiment")
        from .trainer import run

        run(c, device, args.experiment, args.resume, args.stop_after)
    elif args.stage == "evaluate":
        if args.checkpoint and args.method == "all":
            parser.error("--checkpoint requires one --method")
        from .evaluation import run, evaluate_saved

        for method in ("pretrained", "baseline", "discriminator") if args.method == "all" else [args.method]:
            run(c, device, method, args.checkpoint)
            if args.all_checkpoints and method != "pretrained":
                evaluate_saved(c, device, method)
    else:
        from .evaluation import compare

        compare(c)


if __name__ == "__main__":
    main()
