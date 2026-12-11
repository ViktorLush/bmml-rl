"""One-time immutable preparation: clean-only DigitNets, normalization, frozen D and calibration."""

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.nn import functional as F

from distributional_rl.config.mnist import Config, validate
from distributional_rl.data.mnist import (
    images,
    labels,
    load_data,
    make_splits,
    persist_splits,
    validate_dataset,
)
from distributional_rl.data.mnist_audit import audit_loaded
from distributional_rl.data.mnist_corpus import source_indices
from distributional_rl.models.mnist import ConditionalDiscriminator, DigitNet, FeatureMap, noise_features
from distributional_rl.rewards.mnist import ConditionalReward, RewardWeights
from distributional_rl.runtime.mnist import (
    atomic_json,
    atomic_save,
    bind_run,
    chunks,
    environment,
    file_lock,
    freeze,
    isolated_rng,
    load_checkpoint,
    model_hash,
    physical_device_token,
    restore_rng,
    rng_state,
    save_history,
    science_hash,
    scientific_config,
    seed_all,
    setup_device,
    sha256,
    signature,
    synchronize,
    tree_hash,
)
from distributional_rl.samplers.mnist import DDPMSampler, balanced_labels, load_reference, sampler_manifest
from distributional_rl.training.mnist_operations import storage_plan
from distributional_rl.training.mnist_profiling import profile_microbatch


def encode(features, x, microbatch):
    with torch.no_grad():
        return torch.cat([features(x[p]) for p in chunks(len(x), microbatch)])


def matched_real(features, feature_labels, requested):
    """Use exactly the fake requested-label vector; predictions never enter D batches."""
    ids = torch.empty(len(requested), dtype=torch.long, device=requested.device)
    for c in requested.unique().tolist():
        pool = torch.where(feature_labels == c)[0]
        if not len(pool):
            raise ValueError(f"No allowed real training samples for condition {c}")
        mask = requested == c
        ids[mask] = pool[torch.randint(len(pool), (int(mask.sum()),), device=requested.device)]
    return features[ids], feature_labels[ids]


def discriminator_diagnostics(net, real, real_y, fake, fake_y):
    with torch.no_grad():
        r, f = net(real, real_y), net(fake, fake_y)
        truth = torch.cat([torch.ones_like(r), torch.zeros_like(f)])
        scores = torch.cat([r, f])
        y = truth.cpu().numpy()
        s = scores.cpu().numpy()
        report = {
            "bce": float(0.5 * (F.softplus(-r).mean() + F.softplus(f).mean())),
            "accuracy": float(((scores >= 0) == truth.bool()).float().mean()),
            "auc": float(roc_auc_score(y, s)),
            "real_logit_mean": float(r.mean()),
            "real_logit_std": float(r.std(unbiased=False)),
            "fake_logit_mean": float(f.mean()),
            "fake_logit_std": float(f.std(unbiased=False)),
            "saturation": float((scores.abs() > 10).float().mean()),
        }
        per_class = []
        for c in range(5, 10):
            cr, cf = r[real_y == c], f[fake_y == c]
            yy = np.r_[np.ones(len(cr)), np.zeros(len(cf))]
            ss = torch.cat([cr, cf]).cpu().numpy()
            per_class.append(
                {
                    "class": c,
                    "real_count": len(cr),
                    "fake_count": len(cf),
                    "accuracy": float(0.5 * ((cr >= 0).float().mean() + (cf < 0).float().mean()))
                    if min(len(cr), len(cf))
                    else None,
                    "auc": float(roc_auc_score(yy, ss)) if min(len(cr), len(cf)) else None,
                }
            )
        fpr, tpr, thresholds = roc_curve(y, s)
    return (
        report,
        per_class,
        dict(
            real=r.cpu().numpy(),
            fake=f.cpu().numpy(),
            real_labels=real_y.cpu().numpy(),
            fake_labels=fake_y.cpu().numpy(),
            fpr=fpr,
            tpr=tpr,
            thresholds=thresholds,
        ),
    )


def train_classifier(c, x, y, vx, vy, name, seed, folder, device):
    folder = Path(folder)
    reports = folder / "auxiliary_reports"
    reports.mkdir(exist_ok=True)
    cfg = c.classifier
    contract = {
        "name": name,
        "seed": seed,
        "settings": {k: v for k, v in cfg.items() if k != "artifacts"},
        "dataset": json.loads((folder / "dataset_manifest.json").read_text())["dataset_sha256"],
        "splits": sha256(folder / "splits.npz"),
        "architecture": "DigitNet32_AM",
    }
    expected = signature(contract)
    final = folder / f"{name}_classifier.pt"
    seed_all(seed)
    net = DigitNet(feature_dim=cfg["feature_dim"]).to(device)
    if final.exists():
        state = load_checkpoint(final, device)
        if state["signature"] != expected:
            raise ValueError(f"Incompatible cached {name} classifier")
        net.load_state_dict(state["model"])
        return freeze(net)
    profile_cfg = SimpleNamespace(
        max_microbatch=min(c.hardware["max_microbatch"], cfg["batch_size"]),
        memory_fraction=c.hardware["memory_fraction"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    def probe(n, opt):
        ids = torch.arange(n, device=device) % len(x)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(x[ids])[0], y[ids]).backward()
        opt.step()

    microbatch, profile = profile_microbatch(net, probe, profile_cfg, device, name)
    if device.type == "cpu":
        microbatch = c.hardware["cpu_microbatch"]
        profile = {"device": "cpu", "microbatch": microbatch, "cuda_profiled": False}
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    progress = folder / ".preparation" / f"{name}_resume.pt"
    history = []
    start = 0
    if progress.exists():
        state = load_checkpoint(progress, device)
        if state["signature"] != expected:
            raise ValueError("Classifier resume inputs changed")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        start = state["epoch"]
        restore_rng(state["rng"])
    started = time.perf_counter()
    for epoch in range(start, cfg["epochs"]):
        net.train()
        order = torch.randperm(len(x), device=device)
        total = 0.0
        correct = 0
        for part in chunks(len(x), cfg["batch_size"]):
            ids = order[part]
            optimizer.zero_grad(set_to_none=True)
            for inner in chunks(len(ids), microbatch):
                take = ids[inner]
                out = net(x[take])[0]
                loss = F.cross_entropy(out, y[take], reduction="sum") / len(ids)
                loss.backward()
                total += float(loss.detach()) * len(ids)
                correct += int((out.detach().argmax(1) == y[take]).sum())
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["max_grad_norm"])
            optimizer.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(vx[p])[0].argmax(1) for p in chunks(len(vx), microbatch)])
        history.append(
            {
                "epoch": epoch + 1,
                "loss": total / len(x),
                "train_accuracy": correct / len(x),
                "validation_accuracy": float((pred == vy).float().mean()),
            }
        )
        save_history(history, reports / f"{name}_training.csv")
        atomic_save(
            {
                "signature": expected,
                "model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "history": history,
                "rng": rng_state(),
            },
            progress,
        )
        print(name, history[-1], flush=True)
    synchronize(device)
    atomic_save(
        {"signature": expected, "model": net.state_dict(), "seed": seed, "epochs": cfg["epochs"]}, final
    )
    atomic_json(
        {
            "contract": contract,
            "signature": expected,
            "history": history,
            "seconds": time.perf_counter() - started,
            "physical_profile": profile,
            "training_sources": "same allowed clean-training sources for both classifiers",
        },
        reports / f"{name}_training.json",
    )
    return freeze(net)


@torch.no_grad()
def classifier_report(net, x, y, noisy, name, folder, microbatch, corruption_mask=None):
    import pandas as pd

    rows = []
    report = {}
    for source, values in [("clean", x), ("observed", noisy)]:
        logits = torch.cat([net(values[p])[0] for p in chunks(len(values), microbatch)])
        logp = logits.log_softmax(1)
        prob = logp.exp()
        pred = logits.argmax(1)
        target = logp.gather(1, y[:, None]).flatten()
        if source == "observed" and corruption_mask is not None:
            mask = torch.as_tensor(corruption_mask, device=y.device, dtype=torch.bool)
            report["noisy"] = {
                "accuracy": float((pred[mask] == y[mask]).float().mean()),
                "target_probability": float(target[mask].exp().mean()),
                "target_log_probability": float(target[mask].mean()),
                "count": int(mask.sum()),
                "per_class_accuracy": {
                    str(k): float((pred[mask & (y == k)] == k).float().mean())
                    if (mask & (y == k)).any()
                    else None
                    for k in range(10)
                },
            }
            np.save(
                Path(folder) / f"{name}_noisy_confusion.npy",
                confusion_matrix(y[mask].cpu(), pred[mask].cpu(), labels=np.arange(10)),
            )
        report[source] = {
            "accuracy": float((pred == y).float().mean()),
            "target_probability": float(target.exp().mean()),
            "target_log_probability": float(target.mean()),
            "per_class_accuracy": {str(k): float((pred[y == k] == k).float().mean()) for k in range(10)},
        }
        np.save(
            Path(folder) / f"{name}_{source}_confusion.npy",
            confusion_matrix(y.cpu(), pred.cpu(), labels=np.arange(10)),
        )
        for i in range(len(x)):
            rows.append(
                {
                    "source": source,
                    "test_offset": i,
                    "label": int(y[i]),
                    "prediction": int(pred[i]),
                    "confidence": float(prob[i].max()),
                    "target_probability": float(target[i].exp()),
                    "target_log_probability": float(target[i]),
                }
            )
    pd.DataFrame(rows).to_csv(Path(folder) / f"{name}_paired_predictions.csv", index=False)
    atomic_json(report, Path(folder) / f"{name}_test_report.json")


def train_frozen_discriminator(
    c, features, target_x, target_y, val_x, val_y, fake, fake_y, val_fake, val_fake_y, folder, device
):
    folder = Path(folder)
    cfg = c.discriminator
    reports = folder / "auxiliary_reports"
    seed_all(cfg["seed"])
    net = ConditionalDiscriminator(
        feature_dim=cfg["feature_dim"], hidden_dim=cfg["hidden_dim"], num_classes=c.model["num_classes"]
    ).to(device)
    path = folder / "frozen_discriminator.pt"
    expected = signature(
        {
            "config": cfg,
            "classifier": sha256(folder / "reward_classifier.pt"),
            "normalization": sha256(folder / "feature_normalization.pt"),
            "fake": sha256(folder / "discriminator_fake_pool.pt"),
            "source_model": json.loads((folder / "pretrained_manifest.json").read_text())["source_model"],
        }
    )
    if path.exists():
        saved = load_checkpoint(path, device)
        if saved["signature"] != expected:
            raise ValueError("Frozen discriminator inputs changed")
        net.load_state_dict(saved["model"])
        return freeze(net)
    real = encode(features, target_x, 256)
    fake_z = encode(features, fake, 256)
    validation = encode(features, val_x, 256)
    validation_fake = encode(features, val_fake, 256)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    checkpoint = folder / ".preparation/discriminator_resume.pt"
    history = []
    start = 0
    if checkpoint.exists():
        saved = load_checkpoint(checkpoint, device)
        if saved["signature"] != expected:
            raise ValueError("Frozen discriminator resume inputs changed")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
        start = saved["update"]
        restore_rng(saved["rng"])
    began = time.perf_counter()
    for update in range(start, cfg["updates"]):
        ids = torch.randint(len(fake_z), (cfg["fake_batch_size"],), device=device)
        conditions = fake_y[ids]
        real_batch, real_labels = matched_real(real, target_y, conditions)
        assert torch.equal(real_labels, conditions)
        r, f = net(real_batch, real_labels), net(fake_z[ids], conditions)
        opt.zero_grad(set_to_none=True)
        loss = 0.5 * (F.softplus(-r).mean() + F.softplus(f).mean())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["max_grad_norm"])
        opt.step()
        row = {
            "update": update + 1,
            "loss": float(loss.detach()),
            "gradient_norm": float(norm),
            "real_logit_mean": float(r.detach().mean()),
            "fake_logit_mean": float(f.detach().mean()),
            "accuracy": float(0.5 * ((r.detach() >= 0).float().mean() + (f.detach() < 0).float().mean())),
        }
        if update == 0 or (update + 1) % 20 == 0 or update + 1 == cfg["updates"]:
            metrics, _, _ = discriminator_diagnostics(net, validation, val_y, validation_fake, val_fake_y)
            row.update({f"validation_{k}": v for k, v in metrics.items()})
        history.append(row)
        save_history(history, reports / "discriminator_training.csv")
        if (update + 1) % 20 == 0 or update + 1 == cfg["updates"]:
            atomic_save(
                {
                    "signature": expected,
                    "model": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "update": update + 1,
                    "history": history,
                    "rng": rng_state(),
                },
                checkpoint,
            )
    metrics, per_class, arrays = discriminator_diagnostics(
        net, validation, val_y, validation_fake, val_fake_y
    )
    np.savez_compressed(reports / "discriminator_validation.npz", **arrays)
    import pandas as pd

    pd.DataFrame(per_class).to_csv(reports / "discriminator_per_class.csv", index=False)
    synchronize(device)
    atomic_json(
        {
            "training_seconds": time.perf_counter() - began,
            "updates": cfg["updates"],
            "negative_source": "frozen_pretrained",
            "validation": metrics,
            "checkpoint_selection": "fixed final update; no test selection",
        },
        reports / "discriminator_report.json",
    )
    atomic_save({"signature": expected, "model": net.state_dict()}, path)
    return freeze(net)


def sampling_profile(c, base, sampler):
    device = sampler.device
    if device.type == "cpu":
        return c.hardware["cpu_microbatch"], {"device": "cpu", "verified_cuda": False}
    records = []
    with isolated_rng(c.hardware["sampling_profile_seed"]):
        size = min(4, c.hardware["max_microbatch"])
        while size <= c.hardware["max_microbatch"]:
            try:
                torch.cuda.reset_peak_memory_stats(device)
                synchronize(device)
                tick = time.perf_counter()
                sampler.sample(
                    base,
                    base,
                    size,
                    size,
                    labels=balanced_labels(size, classes=c.model["target_classes"], device=device),
                )
                synchronize(device)
                elapsed = time.perf_counter() - tick
                peak = torch.cuda.max_memory_allocated(device)
                if (
                    peak
                    > c.hardware["memory_fraction"] * torch.cuda.get_device_properties(device).total_memory
                ):
                    if not records and size > 1:
                        size = max(1, size // 2)
                        continue
                    break
                records.append(
                    {
                        "microbatch": size,
                        "seconds": elapsed,
                        "samples_per_second": size / elapsed,
                        "peak_bytes": peak,
                    }
                )
                size *= 2
            except torch.cuda.OutOfMemoryError:
                if not records and size > 1:
                    size = max(1, size // 2)
                    continue
                break
            finally:
                torch.cuda.empty_cache()
    if not records:
        raise RuntimeError("No safe sampling microbatch")
    rate = max(r["samples_per_second"] for r in records)
    best = max((r for r in records if r["samples_per_second"] >= 0.9 * rate), key=lambda r: r["microbatch"])
    return best["microbatch"], {"selected": best, "trials": records}


def verify_shared(c):
    root = Path(c.output) / "shared"
    manifest = json.loads((root / "manifest.json").read_text())
    from distributional_rl.runtime.provenance import verify_protocol

    verify_protocol(c, manifest)
    for relative, expected in manifest["files"].items():
        if not (root / relative).is_file() or sha256(root / relative) != expected:
            raise ValueError(f"Shared artifact hash mismatch: {relative}")
    if c.data["path"] and sha256(c.data["path"]) != manifest["dataset_sha256"]:
        raise ValueError("Input dataset changed")
    if c.model["pretrained_path"] and tree_hash(c.model["pretrained_path"]) != manifest["source_tree_sha256"]:
        raise ValueError("Input pretrained model changed")
    if manifest["protocol"] == "conditional_AM_source_v2":
        return manifest  # Signed v2 bundles predate the separate lineage file.
    lineage = json.loads((root / "source_lineage.json").read_text())
    calibration = json.loads((root / "reward_calibration.json").read_text())
    if (
        lineage["source_model_sha256"] != manifest["source_model_sha256"]
        or calibration["source_model_sha256"] != manifest["source_model_sha256"]
    ):
        raise ValueError("Shared discriminator/calibration generator lineage mismatch")
    return manifest


@dataclass
class Shared:
    base: torch.nn.Module
    sampler: DDPMSampler
    schedule: dict
    features: FeatureMap
    evaluator: FeatureMap
    discriminator: ConditionalDiscriminator
    training_data: dict
    target_z: torch.Tensor
    target_y: torch.Tensor
    calibration: dict
    base_statistics: dict
    manifest: dict
    microbatch: int

    def reward(self, spec, c):
        reward = ConditionalReward(
            features=self.features,
            discriminator=self.discriminator,
            target_z=self.target_z,
            target_labels=self.target_y,
            calibration=self.calibration,
            weights=RewardWeights(
                task=spec["task_weight"], distribution=spec["distribution_weight"], kind=spec["distribution"]
            ),
            bandwidths=c.rewards["mmd_bandwidths"],
            ridge=c.statistics["covariance_ridge"],
        )
        reward.refresh_features(self.base_statistics["features"], self.base_statistics["labels"])
        return reward


def load_shared(c, device):
    manifest = verify_shared(c)
    root = Path(c.output) / "shared"
    base, schedule = load_reference(root / "reference_model", device)
    sampler = DDPMSampler(
        config=schedule, steps=c.sampler["steps"], device=device, clip_x0=c.sampler["clip_x0"]
    )
    normalization = load_checkpoint(root / "feature_normalization.pt", device)
    maps = {}
    for name in ("reward", "evaluation"):
        net = DigitNet(feature_dim=c.classifier["feature_dim"]).to(device)
        net.load_state_dict(load_checkpoint(root / f"{name}_classifier.pt", device)["model"])
        maps[name] = freeze(
            FeatureMap(
                encoder=net, center=normalization[f"{name}_center"], scale=normalization[f"{name}_scale"]
            )
        )
    disc = ConditionalDiscriminator(
        feature_dim=c.discriminator["feature_dim"],
        hidden_dim=c.discriminator["hidden_dim"],
        num_classes=c.model["num_classes"],
    ).to(device)
    disc.load_state_dict(load_checkpoint(root / "frozen_discriminator.pt", device)["model"])
    freeze(disc)
    target = load_checkpoint(root / "target_features.pt", device)
    return Shared(
        base=base,
        sampler=sampler,
        schedule=schedule,
        features=maps["reward"],
        evaluator=maps["evaluation"],
        discriminator=disc,
        training_data=load_checkpoint(root / "training_data.pt", device),
        target_z=target["features"],
        target_y=target["labels"],
        calibration=json.loads((root / "reward_calibration.json").read_text())["scales"],
        base_statistics=load_checkpoint(root / "base_statistics.pt", device),
        manifest=manifest,
        microbatch=min(
            int(json.loads((root / "sampling_profile.json").read_text())["microbatch"]),
            c.hardware["max_microbatch"],
        ),
    )


def prepare_experiment_suite(c: Config):
    validate(c)
    device = setup_device(c)
    root = Path(c.output)
    shared = root / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    import tempfile
    from contextlib import nullcontext

    gpu_lock = (
        file_lock(
            Path(tempfile.gettempdir())
            / f"bmml-rl-gpu-{physical_device_token(c.hardware['devices'][0])}.lock"
        )
        if device.type == "cuda"
        else nullcontext()
    )
    with gpu_lock, file_lock(shared / ".prepare.lock"):
        if (shared / "manifest.json").exists():
            verify_shared(c)
        else:
            _prepare(c, device)
        # Pretrained evaluation uses the same sampler and shared weights.
        from distributional_rl.evaluation.mnist import evaluate_pretrained

        evaluate_pretrained(c, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return root


def _prepare(c, device):
    root = Path(c.output) / "shared"
    began = time.perf_counter()
    if not c.data["path"] or not c.model["pretrained_path"]:
        raise ValueError("Provide DATASET_PATH (NPZ) and PRETRAINED_PATH (conditional Diffusers pipeline)")
    data = load_data(c.data["path"])
    validate_dataset(c, data)
    parts = make_splits(data, c.split_seed, c.data["validation_fraction"])
    persist_splits(c, data, parts)
    base, schedule = load_reference(c.model["pretrained_path"], device)
    input_audit = audit_loaded(c, data, base, schedule)
    atomic_json(input_audit, root / "input_audit.json")
    source_index, source_uid = source_indices(data)
    np.savez_compressed(
        root / "input_source_indices.npz",
        source_index=source_index,
        source_uid=source_uid,
        source_is_test=data["source_is_test"],
        is_corrupted=data["is_corrupted"],
    )
    print(input_audit["pretraining"]["notice"], flush=True)
    storage_plan(c, base)
    sampler = DDPMSampler(
        config=schedule, steps=c.sampler["steps"], device=device, clip_x0=c.sampler["clip_x0"]
    )
    inputs = {
        "dataset": sha256(c.data["path"]),
        "source_tree": tree_hash(c.model["pretrained_path"]),
        "source_model": model_hash(base),
        "scientific_config": scientific_config(c),
    }
    bind_run(root / ".preparation", inputs)
    reference = root / "reference_model"
    if not reference.exists():
        shutil.copytree(c.model["pretrained_path"], reference)
    if tree_hash(reference) != inputs["source_tree"]:
        raise ValueError("Copied reference model changed")
    pretrained_meta = {**inputs, **input_audit["pretraining"]}
    atomic_json(pretrained_meta, root / "pretrained_manifest.json")
    atomic_json(
        {
            "source_model_sha256": inputs["source_model"],
            "train_source_uids": source_uid[parts["train"]].tolist(),
            "validation_source_uids": source_uid[parts["validation"]].tolist(),
            "target_train_source_uids": source_uid[parts["target_train"]].tolist(),
            "test_source_uids": source_uid[parts["test"]].tolist(),
            "normalization_and_real_rewards": "allowed clean training sources only",
            "fake_and_calibration_generator": inputs["source_model"],
            "test_used_for_fitting": False,
        },
        root / "source_lineage.json",
    )
    atomic_json(sampler_manifest(sampler, inputs["source_model"], schedule), root / "sampler_manifest.json")
    atomic_json(environment(), root / "environment.json")
    from configs import dump_config

    (root / "resolved_config.yaml").write_text(dump_config(c.to_dict()))
    x, y = images(data, parts["train"], device), labels(data, parts["train"], device)
    vx, vy = images(data, parts["validation"], device), labels(data, parts["validation"], device)
    if c.classifier["artifacts"]:
        source = Path(c.classifier["artifacts"])
        # Imported weights need canonical source/split metadata, never an unverifiable historical checkpoint.
        old = json.loads((source / "classifier_manifest.json").read_text())
        if old["dataset_sha256"] != inputs["dataset"] or old["split_sha256"] != sha256(root / "splits.npz"):
            raise ValueError("Imported classifier source pools do not match the permitted clean split")
        for name in ("reward", "evaluation"):
            if sha256(source / f"{name}_classifier.pt") != old["hashes"][name]:
                raise ValueError("Imported classifier hash mismatch")
            shutil.copyfile(source / f"{name}_classifier.pt", root / f"{name}_classifier.pt")
    reward_net = train_classifier(c, x, y, vx, vy, "reward", c.classifier["reward_seed"], root, device)
    eval_net = train_classifier(c, x, y, vx, vy, "evaluation", c.classifier["evaluation_seed"], root, device)
    atomic_json(
        {
            "dataset_sha256": inputs["dataset"],
            "split_sha256": sha256(root / "splits.npz"),
            "hashes": {n: sha256(root / f"{n}_classifier.pt") for n in ("reward", "evaluation")},
            "sources": "identical allowed clean train subset, independent initializations",
        },
        root / "classifier_manifest.json",
    )
    features = FeatureMap(encoder=reward_net, clean_x=x).to(device)
    evaluator = FeatureMap(encoder=eval_net, clean_x=x).to(device)
    atomic_save(
        {
            f"{name}_{key}": getattr(net, key).cpu()
            for name, net in [("reward", features), ("evaluation", evaluator)]
            for key in ("center", "scale")
        },
        root / "feature_normalization.pt",
    )
    tx, ty = images(data, parts["target_train"], device), labels(data, parts["target_train"], device)
    tvx, tvy = (
        images(data, parts["target_validation"], device),
        labels(data, parts["target_validation"], device),
    )
    atomic_save(
        {"features": encode(features, tx, 256).cpu(), "labels": ty.cpu()}, root / "target_features.pt"
    )
    atomic_save(
        {"train_x": x.cpu(), "train_y": y.cpu(), "target_x": tx.cpu(), "target_y": ty.cpu()},
        root / "training_data.pt",
    )
    microbatch, profile = sampling_profile(c, base, sampler)
    atomic_json({"microbatch": microbatch, "profile": profile}, root / "sampling_profile.json")

    def cached(name, n, seed):
        path = root / f"{name}.pt"
        condition = balanced_labels(n, classes=c.model["target_classes"], device=device)
        if path.exists():
            value = load_checkpoint(path, device)
            if (
                value["seed"] != seed
                or not torch.equal(value["labels"], condition)
                or value.get("source_model_sha256") != inputs["source_model"]
            ):
                raise ValueError("Pretrained sample cache changed")
            return value
        with isolated_rng(seed):
            sample = sampler.sample(base, base, n, microbatch, labels=condition)
        value = {
            "images": sample.cpu(),
            "labels": condition.cpu(),
            "seed": seed,
            "source_model_sha256": inputs["source_model"],
        }
        atomic_save(value, path)
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in value.items()}

    fake = cached(
        "discriminator_fake_pool", c.discriminator["fake_pool_size"], c.discriminator["fake_pool_seed"]
    )
    val_fake = cached(
        "discriminator_validation_fake",
        c.discriminator["validation_fake_size"],
        c.discriminator["validation_fake_seed"],
    )
    discriminator = train_frozen_discriminator(
        c,
        features,
        tx,
        ty,
        tvx,
        tvy,
        fake["images"],
        fake["labels"],
        val_fake["images"],
        val_fake["labels"],
        root,
        device,
    )
    stats = cached("base_statistics_images", c.statistics["buffer_size"], c.statistics["base_seed"])
    stats_z = encode(features, stats["images"], microbatch)
    atomic_save(
        {"features": stats_z.cpu(), "labels": stats["labels"].cpu(), "seed": c.statistics["base_seed"]},
        root / "base_statistics.pt",
    )
    calibration = cached("calibration_images", c.rewards["calibration_size"], c.rewards["calibration_seed"])
    reward = ConditionalReward(
        features=features,
        discriminator=discriminator,
        target_z=encode(features, tx, microbatch),
        target_labels=ty,
        calibration={},
        weights=RewardWeights(task=1, distribution=0, kind="none"),
        bandwidths=c.rewards["mmd_bandwidths"],
        ridge=c.statistics["covariance_ridge"],
    )
    reward.refresh_features(stats_z, stats["labels"])
    scales = {}
    raws = {}
    with torch.no_grad():
        from distributional_rl.rewards.mnist import classification_reward

        raws["class"] = classification_reward(reward_net, calibration["images"], calibration["labels"])
        for kind in ("disc", "mmd", "gkl"):
            raws[kind] = reward.distribution(calibration["images"], calibration["labels"], kind)
        for kind, value in raws.items():
            scales[kind] = max(float(value.std(unbiased=False)), c.rewards["calibration_floor"])
    atomic_json(
        {
            "scales": scales,
            "sample_seed": c.rewards["calibration_seed"],
            "statistics_seed": c.statistics["base_seed"],
            "sample_count": len(calibration["images"]),
            "floor": c.rewards["calibration_floor"],
            "fixed_before_rl": True,
            "source_model_sha256": inputs["source_model"],
            "source_lineage_sha256": sha256(root / "source_lineage.json"),
            "test_used": False,
        },
        root / "reward_calibration.json",
    )
    atomic_save({k: v.cpu() for k, v in raws.items()}, root / "calibration_rewards.pt")
    test_x = images(data, parts["test"], device)
    test_y = labels(data, parts["test"], device)
    noisy_x = images(data, parts["test"], device, "observed")
    for name, net in [("reward", reward_net), ("evaluation", eval_net)]:
        classifier_report(
            net,
            test_x,
            test_y,
            noisy_x,
            name,
            root / "auxiliary_reports",
            microbatch,
            data["is_corrupted"][parts["test"]],
        )
    # Noise threshold uses only internal train validation, never official test.
    clean_noise = noise_features(vx)
    corrupt_ids = np.flatnonzero(data["is_corrupted"] & ~data["source_is_test"])
    # No clean originals of these noisy sources enter training or normalization.
    observed_noise = noise_features(
        images(data, corrupt_ids[: min(1000, len(corrupt_ids))], device, "observed")
    )
    noise_threshold = float(0.5 * (clean_noise[:, 1].median() + observed_noise[:, 1].median()))
    selected = []
    for cl in range(5, 10):
        selected.extend(
            parts["test"][data["labels"][parts["test"]] == cl][
                : c.evaluation["reference_limit_per_class"]
            ].tolist()
        )
    ids = np.asarray(selected, dtype=np.int64)
    reference_x = images(data, ids, device)
    reference_y = labels(data, ids, device)
    mixed = images(data, ids, device, "observed")
    atomic_save(
        {
            "images": reference_x.cpu(),
            "labels": reference_y.cpu(),
            "source_ids": torch.from_numpy(ids),
            "features": encode(evaluator, reference_x, microbatch).cpu(),
            "mixed_features": encode(evaluator, mixed, microbatch).cpu(),
            "noise_threshold": noise_threshold,
        },
        root / "reference_features.pt",
    )
    # Training-only coordinates for the common PCA projection.
    atomic_save(
        {"features": encode(evaluator, tx, microbatch).cpu(), "labels": ty.cpu()},
        root / "evaluation_training_features.pt",
    )
    np.savez_compressed(
        root / "auxiliary_reports/dataset_examples.npz",
        clean=data["clean"][parts["validation"][:25]],
        noisy=data["observed"][corrupt_ids[:25]],
        class_counts=np.bincount(data["labels"][parts["train"]], minlength=10),
    )
    excluded = {"manifest.json", "resolved_config.yaml"}
    files = {
        str(p.relative_to(root)): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and ".preparation" not in p.parts
        and "auxiliary_reports" not in p.parts
        and p.name not in excluded
        and not p.name.startswith(".")
    }
    atomic_json(
        {
            "protocol": "conditional_AM_source_v3_audited",
            "implementation_sha256": science_hash(),
            "scientific_config": scientific_config(c),
            "dataset_sha256": inputs["dataset"],
            "source_tree_sha256": inputs["source_tree"],
            "source_model_sha256": inputs["source_model"],
            "files": files,
            "preparation_seconds": time.perf_counter() - began,
        },
        root / "manifest.json",
    )
