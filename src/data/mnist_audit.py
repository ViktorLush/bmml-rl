"""Read-only validation of the two supplied inputs, before auxiliary training or RL."""

import json
from pathlib import Path

import numpy as np
import torch

from distributional_rl.data.mnist import load_data, validate_dataset
from distributional_rl.data.mnist_corpus import audit_sources, source_indices
from distributional_rl.runtime.mnist import atomic_json, isolated_rng, model_hash, sha256, tree_hash
from distributional_rl.runtime.provenance import audit_pretraining
from distributional_rl.samplers.mnist import DDPMSampler, epsilon_prediction, load_reference


def audit_loaded(c, data, model, schedule) -> dict:
    validate_dataset(c, data)
    sources = audit_sources(data, c.smoke)
    # Construct the exact agreed sampler: invalid/nonmonotone schedules fail here.
    sampler = DDPMSampler(schedule, c.sampler["steps"], next(model.parameters()).device, c.sampler["clip_x0"])
    for value in model.state_dict().values():
        if not torch.isfinite(value).all():
            raise ValueError("Pretrained checkpoint contains non-finite parameters")
    with isolated_rng(901), torch.no_grad():
        device = next(model.parameters()).device
        x = torch.randn(1, 1, 28, 28, device=device).expand(2, -1, -1, -1)
        output = epsilon_prediction(model, x, sampler.times[0], torch.tensor([5, 6], device=device))
        if output.shape != x.shape or not torch.isfinite(output).all():
            raise ValueError("Conditional checkpoint forward shapes/values are invalid")
        conditioning_effect = not torch.equal(output[0], output[1])
        if not conditioning_effect:
            raise ValueError("Checkpoint ignores distinct conditioning labels in a fixed-input probe")
    provenance = audit_pretraining(c, data, model)
    return {
        "dataset_sha256": sha256(c.data["path"]),
        "source_tree_sha256": tree_hash(c.model["pretrained_path"]),
        "source_model_sha256": model_hash(model),
        "dataset_metadata": json.loads(str(data["metadata_json"])),
        "dataset_shapes": {
            k: list(data[k].shape) for k in ("clean", "observed", "labels", "is_corrupted", "source_is_test")
        },
        "counts": {
            "total": len(data["labels"]),
            "train": int((~data["source_is_test"]).sum()),
            "test": int(data["source_is_test"].sum()),
            "corrupted": int(data["is_corrupted"].sum()),
            "allowed_clean_train": int((~data["source_is_test"] & ~data["is_corrupted"]).sum()),
        },
        "source_identity_audit": sources,
        "conditional_embeddings": 10,
        "conditioning_effect_detected": conditioning_effect,
        "scheduler": schedule,
        "sampler_timesteps": sampler.times.cpu().tolist(),
        "pretraining": provenance,
        "official_test_usage_in_this_suite": "evaluation_only; excluded from fitting, calibration and checkpoint selection",
    }


def inspect_inputs(c, output_path=None) -> dict:
    if not c.data["path"] or not c.model["pretrained_path"]:
        raise ValueError("Set both DATASET_PATH and PRETRAINED_PATH")
    data = load_data(c.data["path"])
    model, schedule = load_reference(c.model["pretrained_path"], torch.device("cpu"))
    report = audit_loaded(c, data, model, schedule)
    if output_path:
        output_path = Path(output_path)
        atomic_json(report, output_path)
        index, uid = source_indices(data)
        np.savez_compressed(
            output_path.with_name("input_source_indices.npz"),
            source_index=index,
            source_uid=uid,
            source_is_test=data["source_is_test"],
            is_corrupted=data["is_corrupted"],
        )
    return report
