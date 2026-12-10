"""Independent experiment processes, one visible CUDA device per worker; no DDP."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from .config import Config, experiment_spec, load_config, validate
from .utils import atomic_json, file_lock


def make_config(
    repo_path,
    dataset_path,
    pretrained_path,
    output_dir,
    experiments=None,
    resume=True,
    classifier_artifacts=None,
):
    repo_path = Path(repo_path)
    if not (repo_path / "src/mnist_ft").is_dir():
        raise ValueError("REPO_PATH must point to the cloned research repository")
    c = load_config([repo_path / "configs/common.yaml", repo_path / "configs/kaggle.yaml"])
    c.data["path"] = str(Path(dataset_path).resolve())
    c.model["pretrained_path"] = str(Path(pretrained_path).resolve())
    c.output = str(Path(output_dir).resolve())
    c.runner["resume"] = bool(resume)
    if experiments is not None:
        c.experiments = list(experiments)
    if classifier_artifacts:
        c.classifier["artifacts"] = str(Path(classifier_artifacts).resolve())
    validate(c)
    return c


def assign_queues(experiments, devices):
    if len(set(devices)) != len(devices) or not devices:
        raise ValueError("GPU assignments must be unique")
    if len(set(experiments)) != len(experiments):
        raise ValueError("Duplicate experiment IDs would collide")
    queues = {device: [] for device in devices}
    for i, name in enumerate(experiments):
        experiment_spec(name)
        queues[devices[i % len(devices)]].append(name)
    return queues


def _device_queue(c, physical_device, names, launcher=None):
    if launcher is None:
        launcher = subprocess.run
    results = []
    lock = Path(tempfile.gettempdir()) / f"bmml-rl-gpu-{physical_device}.lock"
    with file_lock(lock):
        for name in names:
            folder = Path(c.output) / "runs" / name
            logs = folder / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            resolved = c.for_experiment(name)
            config_file = folder / "worker_config.json"
            atomic_json(resolved.to_dict(), config_file)
            environment = dict(os.environ)
            if physical_device != "cpu":
                environment["CUDA_VISIBLE_DEVICES"] = str(physical_device)
            environment["BMML_PHYSICAL_GPU"] = str(physical_device)
            environment.setdefault("MPLCONFIGDIR", str(Path(c.output) / ".matplotlib" / str(physical_device)))
            with (logs / "worker.log").open("a") as log:
                completed = launcher(
                    [sys.executable, "-m", "mnist_ft", "worker", "--worker-config", str(config_file)],
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            results.append(
                {"experiment": name, "physical_device": physical_device, "returncode": completed.returncode}
            )
    return results


def run_experiments(c: Config):
    validate(c)
    from .auxiliary import verify_shared

    verify_shared(c)
    if c.hardware["accelerator"] == "cuda":
        import torch

        devices = c.hardware["devices"]
        if len(devices) != 2 or torch.cuda.device_count() <= max(devices):
            raise RuntimeError("The suite requires two distinct visible CUDA GPUs (Kaggle T4 × 2)")
    else:
        if not c.smoke:
            raise RuntimeError("CPU workers are for synthetic fixtures only")
        devices = ["cpu"]
    root = Path(c.output)
    root.mkdir(parents=True, exist_ok=True)
    queues = assign_queues(c.experiments, devices)
    with file_lock(root / ".suite.lock"):
        atomic_json(
            {"status": "running", "assignments": {str(k): v for k, v in queues.items()}},
            root / "suite_status.json",
        )
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [
                pool.submit(_device_queue, c, device, names) for device, names in queues.items() if names
            ]
            results = [item for future in futures for item in future.result()]
        failures = [row for row in results if row["returncode"] != 0]
        atomic_json(
            {"status": "failed" if failures else "complete", "workers": results}, root / "suite_status.json"
        )
        if failures:
            raise RuntimeError(
                f"Experiment workers failed: {failures}; see runs/<id>/logs/worker.log. Resume preserves successful runs."
            )
    return results
