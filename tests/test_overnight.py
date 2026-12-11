import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from distributional_rl.runtime.mnist import atomic_json
from distributional_rl.training.mnist import run
from distributional_rl.training.mnist_operations import require_disk
from distributional_rl.training.mnist_runner import _device_queue, run_experiments


def test_worker_oom_retry_cap_and_continuation_after_failure(config):
    seen = []

    def launch(args, env, **kwargs):
        c = json.loads(Path(args[-1]).read_text())
        name = c["experiment"]
        seen.append((name, c["hardware"]["max_microbatch"]))
        assert env["CUDA_VISIBLE_DEVICES"] == "97" and env["PYTHONUNBUFFERED"] == "1"
        if len(seen) == 1:
            atomic_json(
                {"physical_microbatch": 4, "sampling_microbatch": 8},
                Path(c["output"]) / "runs" / name / "status.json",
            )
            return SimpleNamespace(returncode=75)
        return SimpleNamespace(returncode=1 if name == "grpo_disc" else 0)

    results = _device_queue(config, 97, ["grpo_class", "grpo_disc", "am_class"], launch)
    assert [r["returncode"] for r in results] == [0, 1, 0]
    assert seen[:2] == [("grpo_class", config.hardware["max_microbatch"]), ("grpo_class", 2)]
    assert len(results[0]["attempts"]) == 2


def test_queue_launch_exception_does_not_drop_later_runs(config):
    calls = []

    def launch(args, **kwargs):
        name = json.loads(Path(args[-1]).read_text())["experiment"]
        calls.append(name)
        if len(calls) == 1:
            raise OSError("synthetic launcher failure")
        return SimpleNamespace(returncode=0)

    results = _device_queue(config, 96, ["grpo_class", "am_class"], launch)
    assert len(results) == 2 and results[0]["returncode"] == 1 and results[1]["returncode"] == 0


def test_suite_returns_partial_status_to_allow_export(prepared, monkeypatch):
    import distributional_rl.training.mnist_runner as module

    monkeypatch.setattr(
        module, "_device_queue", lambda *args: [{"experiment": "grpo_class", "returncode": 1}]
    )
    assert run_experiments(prepared)[0]["returncode"] == 1
    assert json.loads((Path(prepared.output) / "suite_status.json").read_text())["status"] == "failed"
    prepared.runner["continue_on_error"] = False
    with pytest.raises(RuntimeError, match="workers failed"):
        run_experiments(prepared)


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_corrupt_latest_recovers_previous_complete_state(prepared, damage):
    run(prepared, torch.device("cpu"), stop_after=1)
    root = Path(prepared.output) / "runs/grpo_class"
    assert (root / "checkpoints/previous.pt").exists()
    if damage == "corrupt":
        (root / "checkpoints/latest.pt").write_bytes(b"corrupt checkpoint")
    else:
        (root / "checkpoints/latest.pt").unlink()
    result = run(prepared, torch.device("cpu"))
    assert result["status"] == "complete"
    recovery = json.loads((root / "recovery/checkpoint_recovery.json").read_text())
    assert recovery["restored_iteration"] == 0
    if damage == "corrupt":
        assert (root / "recovery/unreadable_latest.pt").read_bytes() == b"corrupt checkpoint"


def test_real_worker_process_roundtrip_on_synthetic_cpu(prepared):
    results = run_experiments(prepared)
    assert len(results) == 2 and all(r["returncode"] == 0 for r in results)
    for name in prepared.experiments:
        assert (Path(prepared.output) / "runs" / name / "completion.json").exists()


def test_live_disk_guard_preserves_existing_artifacts(config, monkeypatch, tmp_path):
    import distributional_rl.training.mnist_operations as module

    existing = tmp_path / "already-saved.txt"
    existing.write_text("retain")
    monkeypatch.setattr(module.shutil, "disk_usage", lambda p: SimpleNamespace(free=100))
    with pytest.raises(OSError, match="Insufficient disk space"):
        require_disk(config, tmp_path, 101, "checkpoint")
    assert existing.read_text() == "retain"


def test_partial_report_and_independent_exports(prepared, monkeypatch):
    import distributional_rl.reporting.artifacts as module
    from distributional_rl.reporting.artifacts import export_suite
    from distributional_rl.reporting.mnist import generate_report

    prepared.experiments = ["grpo_class", "am_mmd"]
    run(prepared.for_experiment("grpo_class"), torch.device("cpu"))
    failed = Path(prepared.output) / "runs/am_mmd/status.json"
    atomic_json({"status": "failed", "error": "synthetic failure"}, failed)
    report = generate_report(prepared)
    assert len(report["final_quantitative_results"]) == 2
    assert report["run_inventory"][1]["status"] == "failed"

    def export(c, compact=False):
        if not compact:
            raise OSError("synthetic disk limit")
        path = Path(c.output) / "compact.zip"
        path.write_bytes(b"existing compact archive")
        return path

    monkeypatch.setattr(module, "export_artifacts", export)
    rows = export_suite(prepared)
    assert [r["status"] for r in rows] == ["complete", "failed"]
    assert Path(rows[0]["path"]).read_bytes() == b"existing compact archive"


def test_profiler_falls_back_below_four_and_restores_state(monkeypatch):
    from distributional_rl.training.mnist_profiling import profile_microbatch

    model = torch.nn.Linear(2, 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(total_memory=100))
    sizes = []

    def probe(size, opt):
        sizes.append(size)
        if size > 2:
            raise torch.cuda.OutOfMemoryError("synthetic OOM")
        model(torch.ones(size, 2)).sum().backward()
        opt.step()

    cap, report = profile_microbatch(
        model,
        probe,
        SimpleNamespace(max_microbatch=8, learning_rate=1e-5, weight_decay=0.0, memory_fraction=0.8),
        torch.device("cuda:0"),
        "synthetic",
    )
    assert cap == 2 and sizes == [4, 2, 4]
    for key in before:
        torch.testing.assert_close(before[key], model.state_dict()[key], atol=0, rtol=0)


def test_parent_cuda_mask_mapping(monkeypatch):
    from distributional_rl.runtime.mnist import physical_device_token

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-AAA,GPU-BBB")
    assert physical_device_token(0) == "GPU-AAA"
    assert physical_device_token(1) == "GPU-BBB"
