"""Canonical suite: prepare once, train selected workers, evaluate, regenerate figures, export."""

import argparse
import json
from pathlib import Path
from .config import Config, load_config, validate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["audit", "prepare", "train", "evaluate", "report", "export", "worker"]
    )
    parser.add_argument("--config", action="append", default=[])
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--experiment")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--extended", action="store_true", help="Evaluate every saved policy snapshot; never retrains"
    )
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--worker-config")
    args = parser.parse_args(argv)
    if args.stage == "worker":
        if not args.worker_config:
            parser.error("worker requires --worker-config")
        c = Config(**json.loads(Path(args.worker_config).read_text()))
        validate(c)
        from .utils import setup_device
        from .trainer import run

        import torch
        import signal

        def terminate(signum, frame):
            raise KeyboardInterrupt("Worker terminated; resume from last committed checkpoint")

        signal.signal(signal.SIGTERM, terminate)
        try:
            run(c, setup_device(c))
        except torch.cuda.OutOfMemoryError:
            raise SystemExit(75)
        return
    c = load_config(args.config, args.overrides)
    if args.resume:
        c.runner["resume"] = True
    if args.experiment:
        c = c.for_experiment(args.experiment)
    if not args.all:
        c.experiments = [c.experiment]
    if args.stage == "audit":
        from .input_audit import inspect_inputs

        report = inspect_inputs(c, Path(c.output) / "input_audit.json")
        print(json.dumps(report, indent=2))
    elif args.stage == "prepare":
        from .auxiliary import prepare_experiment_suite

        prepare_experiment_suite(c)
    elif args.stage == "train":
        from .runner import run_experiments

        run_experiments(c)
    elif args.stage == "evaluate":
        from .evaluation import evaluate_experiments

        evaluate_experiments(c, args.extended)
    elif args.stage == "report":
        from .reporting import generate_report

        generate_report(c)
    else:
        from .artifacts import export_artifacts

        print(export_artifacts(c, args.compact))


if __name__ == "__main__":
    main()
