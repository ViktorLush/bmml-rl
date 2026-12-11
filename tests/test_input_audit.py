import json
from pathlib import Path
import numpy as np
import pytest
from mnist_ft.config import load_config, experiment_spec
from mnist_ft.data import load_data, make_splits
from mnist_ft.corpus import audit_sources, source_indices, official_sources
from mnist_ft.input_audit import inspect_inputs
from mnist_ft.provenance import audit_pretraining
from mnist_ft.utils import sha256, tree_hash


def test_exact_symmetric_default_matrix_and_notebook():
    import ast
    import nbformat

    c = load_config()
    rewards = [
        ("class", "class"),
        ("disc", "disc"),
        ("class_disc_003", "class_disc_003"),
        ("class_disc_010", "class_disc_010"),
        ("mmd", "mmd"),
    ]
    assert len(c.experiments) == 10
    for left, right in rewards:
        a, b = experiment_spec("grpo_" + left), experiment_spec("am_" + right)
        assert {k: v for k, v in a.items() if k not in ("optimizer", "id")} == {
            k: v for k, v in b.items() if k not in ("optimizer", "id")
        }
    path = Path(__file__).resolve().parents[1] / "notebooks/run_experiments.ipynb"
    notebook = nbformat.read(path, as_version=4)
    assignments = ast.parse(notebook.cells[1].source)
    names = next(
        ast.literal_eval(n.value)
        for n in assignments.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "EXPERIMENTS"
    )
    assert names == c.experiments
    assert len(notebook.cells) == 6
    assert not any(
        "prepare_dataset(" in cell.source or "run_pretraining(" in cell.source for cell in notebook.cells
    )


def test_audit_unknown_provenance_never_promoted_by_yaml(config, tmp_path):
    config.model["pretraining_exposure"] = "train_only"
    report = inspect_inputs(config, tmp_path / "input_audit.json")
    assert report["conditional_embeddings"] == 10 and report["conditioning_effect_detected"]
    assert report["pretraining"]["provenance_status"] == "unverified"
    assert report["pretraining"]["pretraining_independence"] is None
    assert "UNVERIFIED" in report["pretraining"]["notice"]
    assert (tmp_path / "input_source_indices.npz").exists()
    config.model["provenance_policy"] = "require_train_only"
    with pytest.raises(ValueError, match="UNVERIFIED"):
        inspect_inputs(config)


def test_known_test_exposure_is_detected_even_without_metadata(config, monkeypatch):
    import mnist_ft.provenance as module

    known = json.loads(Path(module.__file__).with_name("known_reference.json").read_text())
    monkeypatch.setattr(module, "model_hash", lambda m: known["model_sha256"])
    monkeypatch.setattr(module, "sha256", lambda p: known["dataset_sha256"])
    report = audit_pretraining(config, load_data(config.data["path"]), None)
    assert report["pretraining_exposure"] == "train_test"
    assert report["pretraining_independence"] is False and "DATA LEAKAGE" in report["notice"]
    config.model["provenance_policy"] = "require_train_only"
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        audit_pretraining(config, load_data(config.data["path"]), None)


def test_artifact_bound_provenance_and_invalid_test_uids(config):
    from mnist_ft.diffusion import load_reference
    import torch
    from mnist_ft.utils import model_hash

    root = Path(config.model["pretrained_path"])
    model, _ = load_reference(root, torch.device("cpu"))
    ids = root / "pretraining_source_indices.npy"
    np.save(ids, np.arange(60000))
    p = {
        "pretraining_exposure": "train_only",
        "complete": True,
        "official_test_used": False,
        "model_sha256": model_hash(model),
        "source_indices_sha256": sha256(ids),
        "unet_tree_sha256": tree_hash(root / "unet"),
        "scheduler_tree_sha256": tree_hash(root / "scheduler"),
        "train_payload_sha256": official_sources()["train_payload_sha256"],
    }
    proof = root / "pretraining_provenance.json"
    proof.write_text(json.dumps(p))
    data = load_data(config.data["path"])
    report = audit_pretraining(config, data, model)
    assert report["provenance_status"] == "verified_train_only"
    np.save(ids, np.arange(60000) + 1)
    p["source_indices_sha256"] = sha256(ids)
    proof.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="TRAIN UIDs"):
        audit_pretraining(config, data, model)


def test_source_identity_and_auxiliary_train_test_exclusion(config):
    data = load_data(config.data["path"])
    parts = make_splits(data)
    index, uids = source_indices(data)
    assert audit_sources(data, smoke=True)["train_test_overlap"] == 0
    for role in ("train", "validation", "target_train", "target_validation"):
        assert not np.intersect1d(uids[parts[role]], uids[parts["test"]]).size
        assert not data["is_corrupted"][parts[role]].any()
    data["source_index"] = index.copy()
    data["source_index"][1] = data["source_index"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        audit_sources(data, smoke=True)
    # Correct counts/flags alone cannot certify arbitrary pixels as official MNIST.
    fake = {
        "clean": np.zeros((70000, 28, 28), np.uint8),
        "labels": np.arange(70000) % 10,
        "source_is_test": np.arange(70000) >= 60000,
    }
    with pytest.raises(ValueError, match="pixels/labels"):
        audit_sources(fake)


def test_invalid_scheduler_is_rejected_before_sampling(config):
    from mnist_ft.diffusion import load_reference
    import torch

    path = Path(config.model["pretrained_path"]) / "scheduler/scheduler_config.json"
    value = json.loads(path.read_text())
    value["beta_start"] = -0.1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="betas"):
        load_reference(config.model["pretrained_path"], torch.device("cpu"))


def test_new_generator_cannot_reuse_old_shared_discriminator_or_calibration(prepared):
    import torch
    from mnist_ft.auxiliary import verify_shared, prepare_experiment_suite
    from mnist_ft.diffusion import load_reference

    c = prepared
    calibration = Path(c.output) / "shared/reward_calibration.json"
    old_hash = sha256(calibration)
    net, _ = load_reference(c.model["pretrained_path"], torch.device("cpu"))
    with torch.no_grad():
        net.class_embedding.weight[5].add_(0.1)
    net.save_pretrained(Path(c.model["pretrained_path"]) / "unet")
    with pytest.raises(ValueError, match="pretrained model changed"):
        verify_shared(c)
    with pytest.raises(ValueError, match="pretrained model changed"):
        prepare_experiment_suite(c)
    assert sha256(calibration) == old_hash
