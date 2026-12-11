"""Independent experiment processes, one visible CUDA device per worker; no DDP."""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from distributional_rl.config.mnist import Config, load_config, validate
from distributional_rl.runtime.mnist import atomic_json, file_lock, physical_device_token
from distributional_rl.training.mnist_operations import require_disk


def make_config(
    recipe,
    dataset_path,
    pretrained_path,
    output_dir,
    experiments=None,
    resume=None,
    classifier_artifacts=None,
):
    # Notebooks from v0.2 supplied the repository root as the first argument.
    if (Path(recipe) / "src/distributional_rl").is_dir():
        recipe = "train_midtrain_mnist_grpo_class"
    c = load_config(recipe, experiments=experiments, all_experiments=True)
    c.data["path"] = str(Path(dataset_path).resolve())
    c.model["pretrained_path"] = str(Path(pretrained_path).resolve())
    c.output = str(Path(output_dir).resolve())
    if resume is not None:
        c.runner["resume"] = bool(resume)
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
        queues[devices[i % len(devices)]].append(name)
    return queues


def _device_queue(c, physical_device, names, launcher=None):
    if launcher is None:
        launcher = subprocess.run
    results = []
    lock = Path(tempfile.gettempdir()) / f"bmml-rl-gpu-{physical_device}.lock"
    if c.hardware["accelerator"] == "cpu":
        lock = Path(c.output) / f".cpu-worker-{physical_device}.lock"
    with file_lock(lock):
        for name in names:
            folder = Path(c.output) / "runs" / name
            logs = folder / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            resolved = c.for_experiment(name)
            environment = dict(os.environ)
            if physical_device != "cpu":
                environment["CUDA_VISIBLE_DEVICES"] = str(physical_device)
            environment["BMML_PHYSICAL_GPU"] = str(physical_device)
            environment["PYTHONUNBUFFERED"] = "1"
            environment["MPLCONFIGDIR"] = str(Path(c.output) / ".matplotlib" / str(physical_device))
            config_file = folder / "worker_config.json"
            attempts_path = logs / "worker_attempts.json"
            attempts = json.loads(attempts_path.read_text())["attempts"] if attempts_path.exists() else []
            for attempt in range(c.runner["oom_retries"] + 1):
                atomic_json(resolved.to_dict(), config_file)
                began = time.perf_counter()
                print(
                    f"Starting {name} on GPU {physical_device}, attempt {attempt + 1}; {logs / 'worker.log'}",
                    flush=True,
                )
                try:
                    require_disk(c, folder, purpose="worker launch")
                    with (logs / "worker.log").open("a") as log:
                        completed = launcher(
                            [
                                sys.executable,
                                "-m",
                                "distributional_rl.mnist_cli",
                                "worker",
                                "--worker-config",
                                str(config_file),
                            ],
                            env=environment,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                    code, error = completed.returncode, None
                except Exception as exc:
                    code, error = 1, repr(exc)
                row = {
                    "attempt": len(attempts) + 1,
                    "session_attempt": attempt + 1,
                    "returncode": code,
                    "error": error,
                    "microbatch_cap": resolved.hardware["max_microbatch"],
                    "seconds": time.perf_counter() - began,
                }
                attempts.append(row)
                atomic_json(
                    {"experiment": name, "physical_device": physical_device, "attempts": attempts},
                    logs / "worker_attempts.json",
                )
                if code != 75 or attempt == c.runner["oom_retries"]:
                    break
                status_path = folder / "status.json"
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                used = min(
                    status.get("physical_microbatch", resolved.hardware["max_microbatch"]),
                    status.get("sampling_microbatch", resolved.hardware["max_microbatch"]),
                    resolved.hardware["max_microbatch"],
                )
                if used <= 1:
                    break
                resolved.hardware["max_microbatch"] = max(1, used // 2)
                resolved.runner["resume"] = True
            result = {
                "experiment": name,
                "physical_device": physical_device,
                "returncode": code,
                "attempts": attempts,
            }
            atomic_json(result, folder / "worker_result.json")
            print(f"Finished {name}: exit {code}; continuing queue", flush=True)
            results.append(result)
    return results


def run_experiments(c: Config):
    validate(c)
    from distributional_rl.training.mnist_preparation import verify_shared

    verify_shared(c)
    if c.hardware["accelerator"] == "cuda":
        import torch

        devices = c.hardware["devices"]
        if torch.cuda.device_count() <= max(devices):
            raise RuntimeError(f"Configured CUDA devices {devices} are not all visible")
        devices = [physical_device_token(index) for index in devices]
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
        if failures and not c.runner["continue_on_error"]:
            raise RuntimeError(
                f"Experiment workers failed: {failures}; see runs/<id>/logs/worker.log. Resume preserves successful runs."
            )
    if failures:
        print(
            f"PARTIAL SUITE: {len(failures)} worker(s) failed. Successful results are retained; evaluation/report/export can proceed. Resume reruns incomplete jobs.",
            flush=True,
        )
    return results
