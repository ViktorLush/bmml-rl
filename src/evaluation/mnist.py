"""One official-test protocol for source, GRPO and AM; grouping uses requested conditions."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors

from distributional_rl.metrics.mnist import (
    duplicate_metrics,
    feature_frechet,
    fit_gaussian,
    gaussian_kl,
    kid_polynomial,
    manifold_metrics,
    mmd_squared,
    pairwise_distance,
)
from distributional_rl.models.mnist import noise_features
from distributional_rl.runtime.mnist import (
    atomic_json,
    chunks,
    isolated_rng,
    load_checkpoint,
    model_hash,
    sha256,
    signature,
    synchronize,
)
from distributional_rl.samplers.mnist import balanced_labels


def as_float(value):
    return float(value) if value is not None else None


def common_metrics(c, z, condition, images, reference):
    """Fixed AM kernels; normalization was fitted on permitted training images only."""
    device = z.device
    target = reference["features"].to(device)
    target_y = reference["labels"].to(device)
    target_images = reference["images"].to(device)
    ridge = c.statistics["covariance_ridge"]
    bandwidths = c.rewards["mmd_bandwidths"]
    # The same approximately balanced reference sample for all generated sets.
    rng = np.random.default_rng(c.evaluation["reference_seed"])
    reference_ids = []
    for cl in range(5, 10):
        pool = torch.where(target_y == cl)[0].cpu().numpy()
        count = min(len(pool), int((condition == cl).sum()))
        reference_ids.extend(rng.choice(pool, count, replace=False).tolist())
    ids = torch.tensor(reference_ids, device=device)
    target_subset = target[ids]
    result = {
        "feature_fd": feature_frechet(z, target),
        "mmd2": as_float(mmd_squared(z, target_subset, bandwidths)),
        "gaussian_feature_kl": as_float(gaussian_kl(fit_gaussian(z, ridge), fit_gaussian(target, ridge))),
        "pixel_mmd2": as_float(mmd_squared(images.flatten(1), target_images[ids].flatten(1), bandwidths)),
        "mmd_generated_count": len(z),
        "mmd_reference_count": len(target_subset),
        "mmd_reference_seed": c.evaluation["reference_seed"],
        "feature_space": "independent DigitNet32 + four noise features, train-standardized",
        "mmd_estimator": "unbiased U-statistic; equal-weight AM RBF mixture; squared distances / dimension",
        "mmd_bandwidths": bandwidths,
    }
    precision, recall, coverage = manifold_metrics(
        target_subset.cpu(),
        z.cpu(),
        k=c.evaluation["manifold_k"],
        max_points=c.evaluation["manifold_max_points"],
    )
    result.update(feature_precision=precision, feature_recall=recall, feature_coverage=coverage)
    kid, kid_se = kid_polynomial(
        z.cpu(),
        target_subset.cpu(),
        subsets=c.evaluation["kid_subsets"],
        subset_size=c.evaluation["kid_subset_size"],
        seed_stream=c.evaluation["kid_seed_stream"],
    )
    result.update(kid=kid, kid_subset_standard_error=kid_se)
    result.update(duplicate_metrics(z.cpu(), (images.cpu() + 1) / 2, target.cpu()))
    rows = []
    for cl in range(5, 10):
        generated = z[condition == cl]
        real = target[target_y == cl]
        if min(len(generated), len(real)) < 2:
            row = {
                k: None
                for k in (
                    "feature_fd",
                    "mmd2",
                    "gaussian_feature_kl",
                    "diversity_ratio",
                    "pairwise_distance",
                    "feature_variance",
                )
            }
        else:
            real_distance = pairwise_distance(real)
            row = {
                "feature_fd": feature_frechet(generated, real),
                "mmd2": as_float(mmd_squared(generated, real, bandwidths)),
                "gaussian_feature_kl": as_float(
                    gaussian_kl(fit_gaussian(generated, ridge), fit_gaussian(real, ridge))
                ),
                "pairwise_distance": pairwise_distance(generated),
                "real_pairwise_distance": real_distance,
                "diversity_ratio": pairwise_distance(generated) / real_distance
                if real_distance > 0
                else None,
                "feature_variance": float(generated.var(0, unbiased=False).sum()),
            }
        rows.append({"class": cl, "generated_count": len(generated), "reference_count": len(real), **row})
    frame = pd.DataFrame(rows)
    for key in (
        "feature_fd",
        "mmd2",
        "gaussian_feature_kl",
        "diversity_ratio",
        "pairwise_distance",
        "feature_variance",
    ):
        result["conditional_" + key] = as_float(frame[key].mean())
    return result, frame


@torch.no_grad()
def evaluate_model(c, shared, net, folder, iteration=0, updates=0, reward=None, compute=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    contract = {
        "shared": signature(shared.manifest),
        "model": model_hash(net),
        "sampler": sha256(Path(c.output) / "shared/sampler_manifest.json"),
        "evaluation": shared.manifest["scientific_config"]["evaluation"],
        "iteration": iteration,
        "updates": updates,
    }
    expected = signature(contract)
    complete = folder / "completion.json"
    if complete.exists():
        record = json.loads(complete.read_text())
        if record["signature"] != expected:
            raise ValueError("Evaluation cache protocol changed")
        for name, checksum in record["files"].items():
            if not (folder / name).is_file() or sha256(folder / name) != checksum:
                raise ValueError("Evaluation artifact changed")
        return json.loads((folder / "metrics.json").read_text())
    synchronize(shared.sampler.device)
    began = time.perf_counter()
    device = shared.sampler.device
    requested = balanced_labels(c.evaluation["samples"], classes=c.model["target_classes"], device=device)
    with isolated_rng(c.evaluation["seed"]):
        generated = shared.sampler.sample(
            net, shared.base, len(requested), shared.microbatch, labels=requested
        )
    synchronize(device)
    sampling_seconds = time.perf_counter() - began
    return evaluate_images(
        c,
        shared,
        generated,
        requested,
        folder,
        iteration,
        updates,
        reward,
        compute,
        sampling_seconds,
        began,
        expected,
        contract,
    )


@torch.no_grad()
def evaluate_images(
    c,
    shared,
    generated,
    requested,
    folder,
    iteration=0,
    updates=0,
    reward=None,
    compute=None,
    sampling_seconds=0.0,
    began=None,
    expected=None,
    contract=None,
):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    samples = folder / "samples"
    samples.mkdir(exist_ok=True)
    began = began or time.perf_counter()
    device = generated.device
    reference = load_checkpoint(Path(c.output) / "shared/reference_features.pt", device)
    metric_started = time.perf_counter()
    microbatch = shared.microbatch
    logits = {}
    features = []
    discriminator = []
    combined = []
    for part in chunks(len(generated), microbatch):
        x, y = generated[part], requested[part]
        for name, feature_map in [("reward", shared.features), ("evaluation", shared.evaluator)]:
            logits.setdefault(name, []).append(feature_map.encoder(x)[0])
        features.append(shared.evaluator(x))
        discriminator.append(shared.discriminator(shared.features(x), y))
        if reward is not None:
            combined.append(reward(x, y))
    z = torch.cat(features)
    d = torch.cat(discriminator)
    scores = {name: torch.cat(values) for name, values in logits.items()}
    report, per_class = common_metrics(c, z, requested, generated, reference)
    predictions = {
        "sample": np.arange(len(generated)),
        "condition": requested.cpu().numpy(),
        "discriminator_logit": d.cpu().numpy(),
    }
    for name, value in scores.items():
        logp = value.log_softmax(1)
        prob = logp.exp()
        pred = value.argmax(1)
        assigned = logp.gather(1, requested[:, None]).flatten()
        report[name + "_conditioning_accuracy"] = float((pred == requested).float().mean())
        report[name + "_target_probability"] = float(assigned.exp().mean())
        report[name + "_target_log_probability"] = float(assigned.mean())
        predictions[name + "_prediction"] = pred.cpu().numpy()
        predictions[name + "_target_probability"] = assigned.exp().cpu().numpy()
        predictions[name + "_target_log_probability"] = assigned.cpu().numpy()
        predictions[name + "_confidence"] = prob.max(1).values.cpu().numpy()
        matrix = confusion_matrix(requested.cpu(), pred.cpu(), labels=np.arange(10))
        np.save(samples / f"{name}_confusion.npy", matrix)
        for cl in range(5, 10):
            mask = requested == cl
            per_class.loc[per_class["class"] == cl, name + "_accuracy"] = float(
                (pred[mask] == cl).float().mean()
            )
    report["classifier_disagreement"] = float(
        (scores["reward"].argmax(1) != scores["evaluation"].argmax(1)).float().mean()
    )
    noise = noise_features(generated)
    for j, key in enumerate(
        ("background_mean", "background_energy", "horizontal_variation", "vertical_variation")
    ):
        report[key] = float(noise[:, j].mean())
        predictions[key] = noise[:, j].cpu().numpy()
    report["noisy_background_fraction"] = float((noise[:, 1] > reference["noise_threshold"]).float().mean())
    report["noise_threshold"] = reference["noise_threshold"]
    report["noise_fraction_is_proxy"] = True
    report["frozen_discriminator_mean"] = float(d.mean())
    report["frozen_discriminator_std"] = float(d.std(unbiased=False))
    report["discriminator_saturation"] = float((d.abs() > 10).float().mean())
    if combined:
        predictions["combined_calibrated_reward"] = torch.cat(combined).cpu().numpy()
    # Nearest held-out image within the requested class, even when prediction is wrong.
    nearest = np.empty(len(generated), dtype=np.int64)
    distances = np.empty(len(generated))
    for cl in range(5, 10):
        select = (requested == cl).cpu().numpy()
        ids = torch.where(reference["labels"] == cl)[0].cpu().numpy()
        nn = NearestNeighbors(n_neighbors=1).fit(reference["features"][ids].cpu().numpy())
        distance, index = nn.kneighbors(z[requested == cl].cpu().numpy())
        nearest[select] = ids[index[:, 0]]
        distances[select] = distance[:, 0]
    predictions["nearest_test_source"] = (
        reference["source_ids"][torch.from_numpy(nearest).to(device)].cpu().numpy()
    )
    predictions["nearest_test_feature_distance"] = distances
    predictions["noise_stream_seed"] = np.full(len(generated), c.evaluation["seed"])
    pd.DataFrame(predictions).to_csv(samples / "predictions.csv", index=False)
    per_class.to_csv(folder / "per_class_metrics.csv", index=False)
    np.save(samples / "generated_images.npy", generated.cpu().numpy())
    np.save(samples / "condition_labels.npy", requested.cpu().numpy())
    np.save(samples / "features.npy", z.cpu().numpy())
    np.save(
        samples / "nearest_images.npy",
        reference["images"][torch.from_numpy(nearest).to(device)].cpu().numpy(),
    )
    atomic_json(
        {
            "image_domain": "[-1,1] float32",
            "seed": c.evaluation["seed"],
            "random_inputs": "full initial and transition arrays sampled before physical chunking",
            "timesteps": shared.sampler.times.cpu().tolist(),
            "condition_counts": torch.bincount(requested, minlength=10).cpu().tolist(),
        },
        samples / "sampling_manifest.json",
    )
    report.update(
        iteration=iteration,
        optimizer_updates=updates,
        sample_count=len(generated),
        seed=c.seed,
        evaluation_seed=c.evaluation["seed"],
        smoke=c.smoke,
        sampling_seconds=sampling_seconds,
        metrics_seconds=time.perf_counter() - metric_started,
    )
    if compute:
        report.update(compute)
    from distributional_rl.reporting.plots import sample_figures

    sample_figures(c, folder)
    synchronize(device)
    report["evaluation_seconds"] = time.perf_counter() - began
    atomic_json(report, folder / "metrics.json")
    if expected:
        files = {
            str(p.relative_to(folder)): sha256(p)
            for p in folder.rglob("*")
            if p.is_file() and "figures" not in p.parts and p.name != "completion.json"
        }
        atomic_json({"signature": expected, "contract": contract, "files": files}, folder / "completion.json")
    return report


def evaluate_pretrained(c, device=None):
    from distributional_rl.runtime.mnist import setup_device
    from distributional_rl.training.mnist_preparation import load_shared

    shared = load_shared(c, device or setup_device(c))
    report = evaluate_model(c, shared, shared.base, Path(c.output) / "pretrained")
    real_path = Path(c.output) / "pretrained/real_vs_real_reference.json"
    if not real_path.exists():
        refs = load_checkpoint(Path(c.output) / "shared/reference_features.pt", shared.sampler.device)
        target_y = refs["labels"]
        rng = np.random.default_rng(c.evaluation["real_split_seed"])
        left = []
        right = []
        per_class = min(
            c.evaluation["samples"] // 5, min(int((target_y == cl).sum()) // 2 for cl in range(5, 10))
        )
        if per_class >= 2:
            for cl in range(5, 10):
                pool = torch.where(target_y == cl)[0].cpu().numpy()
                rng.shuffle(pool)
                left.extend(pool[:per_class])
                right.extend(pool[per_class : 2 * per_class])
            a = torch.tensor(left, device=target_y.device)
            b = torch.tensor(right, device=target_y.device)
            reference = {key: refs[key][b] for key in ("features", "labels", "images")}
            values, _ = common_metrics(c, refs["features"][a], target_y[a], refs["images"][a], reference)
            atomic_json(
                {
                    "kind": "finite_sample_reference_not_a_mathematical_lower_bound",
                    "samples_per_side": len(a),
                    "metrics": values,
                },
                real_path,
            )
    return report


def evaluate_experiments(c, extended=False):
    import gc
    import tempfile
    from contextlib import nullcontext

    from distributional_rl.runtime.mnist import file_lock, physical_device_token, setup_device
    from distributional_rl.training.mnist_preparation import load_shared

    device = setup_device(c)
    lock = (
        file_lock(
            Path(tempfile.gettempdir())
            / f"bmml-rl-gpu-{physical_device_token(c.hardware['devices'][0])}.lock"
        )
        if device.type == "cuda"
        else nullcontext()
    )
    reports, failures = [], []
    with lock:
        shared = load_shared(c, device)
        evaluate_model(c, shared, shared.base, Path(c.output) / "pretrained")
        for name in c.experiments:
            try:
                reports.extend(_evaluate_run(c, shared, name, extended))
            except Exception as error:
                failures.append({"experiment": name, "error": repr(error)})
                print(f"Evaluation failed for {name}: {error}; retaining other results", flush=True)
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    atomic_json(
        {"status": "partial" if failures else "complete", "errors": failures, "evaluations": len(reports)},
        Path(c.output) / "evaluation_status.json",
    )
    if failures and not c.runner["continue_on_error"]:
        raise RuntimeError(f"Evaluation failures: {failures}")
    return reports


def _evaluate_run(c, shared, name, extended):
    import copy

    from distributional_rl.training.mnist_operations import recover_latest

    device = shared.sampler.device
    reports = []
    folder = Path(c.output) / "runs" / name
    if not (folder / "status.json").exists():
        return []
    json.loads((folder / "status.json").read_text())
    paths = (
        sorted((folder / "checkpoints").glob("iteration_*.pt"))
        if extended
        else [folder / "checkpoints/latest.pt"]
    )
    for path in paths:
        if not path.exists() and (extended or not path.with_name("previous.pt").exists()):
            continue
        saved = load_checkpoint(path, device) if extended else recover_latest(path, device)
        manifest = json.loads((folder / "manifest.json").read_text())
        if c.specs[name] != manifest["contract"]["experiment"]:
            raise ValueError("Evaluation objective differs from the training run")
        if saved["signature"] != manifest["signature"] or saved["shared_signature"] != signature(
            shared.manifest
        ):
            raise ValueError("Run evaluation checkpoint provenance mismatch")
        net = copy.deepcopy(shared.base).requires_grad_(False)
        net.load_state_dict(saved["model"])
        reward = shared.reward(c.specs[name], c)
        reward.load_state_dict(saved["reward"])
        reports.append(
            evaluate_model(
                c,
                shared,
                net,
                folder / "evaluation" / f"iteration_{saved['iteration']:05d}",
                saved["iteration"],
                saved["optimizer_updates"],
                reward,
                saved.get("compute_summary"),
            )
        )
        del net
    return reports
