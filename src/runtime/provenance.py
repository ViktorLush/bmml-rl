"""Artifact-bound pretraining evidence: distinguish verified, contaminated and unknown sources."""

import json
from copy import deepcopy
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from distributional_rl.runtime.mnist import model_hash, science_hash, scientific_config, sha256, tree_hash


def audit_pretraining(c, data, model) -> dict:
    root = Path(c.model["pretrained_path"])
    actual = model_hash(model)
    dataset_digest = sha256(c.data["path"])
    known = json.loads(Path(__file__).with_name("known_reference.json").read_text())
    report = {
        "pretraining_exposure": "unknown",
        "provenance_status": "unverified",
        "pretraining_independence": None,
        "official_test_independent_of_rl": True,
        "source_model_sha256": actual,
        "dataset_sha256": dataset_digest,
        "declared_exposure": c.model["pretraining_exposure"],
        "synthetic_fixture": c.smoke,
        "evidence": [],
    }
    evidence = []
    for candidate in [
        root / "pretraining_provenance.json",
        root / "provenance.json",
        root.parent / "provenance.json",
        root.parent / "dataset_metadata.json",
    ]:
        if candidate.is_file():
            p = json.loads(candidate.read_text())
            evidence.append((candidate, p))
            report["evidence"].append({"file": candidate.name, "sha256": sha256(candidate), "metadata": p})
            claimed = p.get(
                "dataset_sha256", p.get("sha256") if candidate.name == "dataset_metadata.json" else None
            )
            train_only_record = (
                p.get("dataset_split") in ("train", "train_only")
                or p.get("pretraining_exposure") == "train_only"
            )
            dataset_meta = json.loads(str(data["metadata_json"]))
            expected = dataset_meta.get("pretraining_dataset_sha256") if train_only_record else dataset_digest
            if claimed and expected and claimed != expected:
                raise ValueError("Pretraining provenance and supplied NPZ checksum disagree")
            if claimed and not expected:
                report["training_npz_hash_binding"] = (
                    "training NPZ not supplied; source membership checked separately"
                )
            if p.get("rl_dataset_sha256") and p["rl_dataset_sha256"] != dataset_digest:
                raise ValueError("RL dataset checksum disagrees with provenance")
            if p.get("model_sha256") and p["model_sha256"] != actual:
                raise ValueError("Pretrained model hash disagrees with provenance")
    if actual == known["model_sha256"]:
        if dataset_digest != known["dataset_sha256"]:
            raise ValueError("Known source checkpoint expects its original corruption-mask dataset")
        report.update(
            pretraining_exposure="train_test",
            provenance_status="known_test_exposure",
            pretraining_independence=False,
            known_source_provenance=known,
        )
    elif any(
        p.get("dataset_split") in ("train+test", "train_test")
        or p.get("pretraining_exposure") == "train_test"
        or p.get("official_test_used") is True
        for _, p in evidence
    ):
        report.update(
            pretraining_exposure="train_test",
            provenance_status="declared_test_exposure",
            pretraining_independence=False,
        )
    else:
        for candidate, p in evidence:
            if p.get("pretraining_exposure") != "train_only" or p.get("complete") is not True:
                continue
            ids_path = candidate.parent / "pretraining_source_indices.npy"
            if not (
                p.get("model_sha256") == actual
                and ids_path.exists()
                and p.get("source_indices_sha256") == sha256(ids_path)
            ):
                continue
            ids = np.load(ids_path, allow_pickle=False)
            if ids.dtype.kind not in "iu" or not np.array_equal(np.sort(ids), np.arange(60000)):
                raise ValueError(
                    "Pretraining indices must contain exactly official TRAIN UIDs, with no test sources"
                )
            for component in ("unet", "scheduler"):
                if p.get(f"{component}_tree_sha256") != tree_hash(root / component):
                    raise ValueError(f"Pretraining {component} checksum mismatch")
            from distributional_rl.data.mnist_corpus import official_sources

            if (
                p.get("train_payload_sha256") != official_sources()["train_payload_sha256"]
                or p.get("official_test_used") is not False
            ):
                raise ValueError("Train-only provenance lacks official source evidence")
            report.update(
                pretraining_exposure="train_only",
                provenance_status="verified_train_only",
                pretraining_independence=True,
            )
            break
    if report["pretraining_independence"] is True:
        report["notice"] = (
            "Artifact-bound train-only pretraining provenance verified; official test is evaluation-only."
        )
    elif report["pretraining_independence"] is False:
        report["notice"] = (
            "DATA LEAKAGE: DDPM pretraining used official test sources. Test is held out from RL/auxiliary fitting, but not DDPM pretraining. Results are contaminated legacy comparisons."
        )
    else:
        report["notice"] = (
            "UNVERIFIED PROVENANCE: DDPM test exposure cannot be confirmed. Do not describe this checkpoint or its results as leakage-free."
        )
    if (
        c.model["provenance_policy"] == "require_train_only"
        and report["pretraining_independence"] is not True
    ):
        raise ValueError(report["notice"])
    return report


@lru_cache(maxsize=1)
def _migration():
    return json.loads(files(__package__).joinpath("v02_compatibility.json").read_text())


def verify_protocol(config, manifest):
    installed = science_hash()
    saved = manifest["implementation_sha256"]
    expected = manifest["scientific_config"]
    if installed != saved:
        migration = _migration()
        supported = (
            migration["source_hash"],
            migration["audited_source_hash"],
            migration["composed_source_hash"],
            *migration["compatible_protocol_hashes"],
        )
        if installed != migration["refactored_hash"] or saved not in supported:
            raise ValueError("Scientific implementation changed; use a fresh results directory")
        expected = deepcopy(expected)
        if saved in (migration["source_hash"], migration["composed_source_hash"]):
            # An archive prepared before the lineage audit can never qualify as verified train-only.
            expected["model"]["provenance_policy"] = "report"
        if saved in (migration["source_hash"], migration["audited_source_hash"]):
            # Original flat snapshots signed both optimizers and hard-coded seeds.
            methods = {"grpo": expected.pop("grpo"), "am": expected.pop("am"), "sft": {}}
            for key in ("groups", "group_size"):
                expected["training"][key] = methods["grpo"].pop(key)
            for method in config.methods.values():
                if method != {"name": method["name"], **methods[method["name"]]}:
                    raise ValueError("Shared legacy optimizer configuration changed")
            for group, fields in migration["implicit_fields"].items():
                expected[group].update(fields)
            for group in ("model", "discriminator"):
                if expected[group].pop("conditional") is not True:
                    raise ValueError("Unsupported unconditional MNIST protocol")
            for key, value in migration["hardware_seeds"].items():
                if config.hardware[key] != value:
                    raise ValueError("Shared profiling seed changed")
    if expected != scientific_config(config):
        raise ValueError("Shared scientific configuration changed")
