import copy
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from distributional_rl.runtime.mnist import load_checkpoint
from distributional_rl.training.mnist import run
from distributional_rl.training.mnist_preparation import verify_shared
from distributional_rl.training.mnist_runner import _device_queue, assign_queues


@pytest.mark.parametrize("name", ["grpo_class", "am_mmd"])
def test_exact_resume_and_skip(prepared, name, tmp_path):
    c = prepared.for_experiment(name)
    root = Path(c.output)
    resumed = copy.deepcopy(c)
    resumed.output = str(tmp_path / "resumed")
    shutil.copytree(root, Path(resumed.output))
    full = run(c, torch.device("cpu"))
    assert full["status"] == "complete"
    interrupted = run(resumed, torch.device("cpu"), stop_after=1)
    assert interrupted["status"] == "interrupted"
    result = run(resumed, torch.device("cpu"))
    assert result["status"] == "complete"
    first = load_checkpoint(root / "runs" / name / "checkpoints/latest.pt")
    second = load_checkpoint(Path(resumed.output) / "runs" / name / "checkpoints/latest.pt")
    for key in first["model"]:
        torch.testing.assert_close(first["model"][key], second["model"][key], atol=0, rtol=0)
    assert first["histories"]["reward_samples"] == second["histories"]["reward_samples"]
    assert first["optimizer_updates"] == (4 if name.startswith("grpo") else 2)
    assert "current_z" in first["reward"] and "reference_model_hash" in first
    assert run(c, torch.device("cpu"))["status"] == "skipped_completed"
    assert (root / "runs" / name / "logs/training.jsonl").is_file()
    assert (root / "runs" / name / "evaluation/iteration_00002/samples/condition_labels.npy").exists()


def test_failed_update_recovers_without_retraining_shared(prepared, monkeypatch):
    import distributional_rl.training.mnist as module

    c = prepared
    original = module.grpo_update
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "grpo_update", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        run(c, torch.device("cpu"))
    status = json.loads((Path(c.output) / "runs/grpo_class/status.json").read_text())
    assert status["status"] == "failed" and status["last_saved_iteration"] == 1
    hashes = verify_shared(c)["files"].copy()
    monkeypatch.setattr(module, "grpo_update", original)
    assert run(c, torch.device("cpu"))["status"] == "complete"
    assert verify_shared(c)["files"] == hashes


def test_shared_mutation_and_protocol_change_are_rejected(prepared):
    c = prepared
    changed = copy.deepcopy(c)
    changed.training["reference_strength"] = 0.2
    with pytest.raises(ValueError, match="configuration"):
        verify_shared(changed)
    p = Path(c.output) / "shared/reward_classifier.pt"
    with p.open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_shared(c)


def test_parallel_assignment_and_process_isolation(config):
    first = config.for_experiment("grpo_class")
    second = config.for_experiment("grpo_class")
    first.specs["grpo_class"]["task_weight"] = 0
    first.methods["grpo_class"]["ppo_epochs"] = 99
    for other in (config, second):
        assert other.specs["grpo_class"]["task_weight"] == 1
        assert other.methods["grpo_class"]["ppo_epochs"] == 2

    names = ["grpo_class", "grpo_disc", "am_class", "am_mmd"]
    queues = assign_queues(names, [98, 99])
    assert set(sum(queues.values(), [])) == set(names)
    active = {98: 0, 99: 0}
    maximum = active.copy()
    mutex = threading.Lock()
    seen = []

    def launch(args, env, **kwargs):
        gpu = int(env["CUDA_VISIBLE_DEVICES"])
        with mutex:
            active[gpu] += 1
            maximum[gpu] = max(maximum[gpu], active[gpu])
            seen.append((gpu, args[-1]))
        worker = json.loads(Path(args[-1]).read_text())
        assert worker["experiment"] in names
        time.sleep(0.02)
        with mutex:
            active[gpu] -= 1
        return SimpleNamespace(returncode=0)

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_device_queue, config, gpu, values, launch) for gpu, values in queues.items()]
        results = [r for f in futures for r in f.result()]
    assert len(results) == 4 and maximum == {98: 1, 99: 1}
    assert len({path for _, path in seen}) == 4
    with pytest.raises(ValueError):
        assign_queues(names, [0, 0])
    with pytest.raises(ValueError):
        assign_queues(["grpo_class", "grpo_class"], [0, 1])


def test_required_matrix_and_additional_objectives_smoke(prepared):
    c = prepared
    names = [
        "grpo_class",
        "grpo_disc",
        "grpo_class_disc_003",
        "grpo_class_disc_010",
        "am_class",
        "am_disc",
        "am_class_disc_003",
        "am_class_disc_010",
        "am_mmd",
        "grpo_mmd",
        "grpo_gkl",
        "am_gkl",
        "sft",
        "am_class_disc",
        "grpo_class_mmd",
        "am_class_gkl",
    ]
    shared_hashes = verify_shared(c)["files"].copy()
    for name in names:
        result = run(c.for_experiment(name), torch.device("cpu"))
        expected = c.training["iterations"] * (2 if c.specs[name]["optimizer"] == "grpo" else 1)
        assert result["status"] == "complete" and result["optimizer_updates"] == expected
        assert (Path(c.output) / "runs" / name / "final_model/sampler_manifest.json").exists()
    assert verify_shared(c)["files"] == shared_hashes
