"""Shared notebook evaluation, with explicit inputs instead of global state."""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from .classifiers import classifier_outputs, load_shared
from .data import load_data, splits
from .diffusion import load_pipeline, sample_ddpm, condition_labels, to_image01
from .metrics import (
    feature_frechet,
    mmd_rbf,
    kid_polynomial,
    manifold_metrics,
    image_noise_metrics,
    duplicate_metrics,
    mean_pairwise_distance,
)
from .plotting import save_grid, comparison_plots
from .trainer import common_contract
from .utils import (
    atomic_json,
    bind_run,
    compatible,
    load_checkpoint,
    sha256,
    signature,
    stream_seed,
    tree_hash,
)

TARGET_CLASSES = tuple(range(5, 10))


@torch.no_grad()
def evaluate_generated(
    images_model,
    reward_model,
    evaluation_model,
    references,
    device,
    output_dir,
    prefix,
    base_features=None,
    save_artifacts=True,
    noise_calibration=None,
    noise_threshold=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_logits, _ = classifier_outputs(reward_model, images_model, device)
    evaluation_logits, features = classifier_outputs(evaluation_model, images_model, device)
    reward_probabilities = reward_logits.softmax(1)
    evaluation_probabilities = evaluation_logits.softmax(1)
    reward_predictions = reward_probabilities.argmax(1)
    evaluation_predictions = evaluation_probabilities.argmax(1)
    reward_success = reward_predictions >= 5
    evaluation_success = evaluation_predictions >= 5
    masses = torch.bincount(evaluation_predictions, minlength=10).float() / len(evaluation_predictions)
    entropy = float(-(masses[masses > 0] * masses[masses > 0].log()).sum())
    target_mass = masses[5:].sum()
    target_conditional = masses[5:] / target_mass.clamp_min(1e-12)
    target_entropy = (
        float(
            -(
                target_conditional[target_conditional > 0] * target_conditional[target_conditional > 0].log()
            ).sum()
        )
        if float(target_mass) > 0
        else float("nan")
    )
    real_target_counts = torch.bincount(references["target_labels"].long(), minlength=10).float()[5:]
    real_target_distribution = real_target_counts / real_target_counts.sum()
    target_tv = (
        float(0.5 * (target_conditional - real_target_distribution).abs().sum())
        if target_mass > 0
        else float("nan")
    )
    data_precision, data_recall, data_coverage = manifold_metrics(references["data_features"], features)
    target_features_generated = features[evaluation_success]
    target_precision, target_recall, target_coverage = manifold_metrics(
        references["target_features"], target_features_generated
    )
    kid_data, kid_data_se = kid_polynomial(features, references["data_features"])
    kid_target, kid_target_se = kid_polynomial(features, references["target_features"])
    metrics = {
        "n": len(images_model),
        "reward_task_success": float(reward_success.float().mean()),
        "evaluation_task_success": float(evaluation_success.float().mean()),
        "reward_confidence": float(reward_probabilities.max(1).values.mean()),
        "evaluation_confidence": float(evaluation_probabilities.max(1).values.mean()),
        "classifier_disagreement": float((reward_predictions != evaluation_predictions).float().mean()),
        "class_entropy": entropy,
        "normalized_class_entropy": entropy / math.log(10),
        "effective_class_modes": math.exp(entropy),
        "class_coverage": int((masses >= 0.01).sum()),
        "target_class_entropy": target_entropy,
        "normalized_target_class_entropy": target_entropy / math.log(5),
        "effective_target_class_modes": math.exp(target_entropy),
        "target_class_coverage": int((target_conditional >= 0.01).sum()),
        "largest_class_fraction": float(masses.max()),
        "target_class_tv": target_tv,
        "fid_data": feature_frechet(features, references["data_features"]),
        "kid_data": kid_data,
        "kid_data_se": kid_data_se,
        "mmd_data": mmd_rbf(features, references["data_features"]),
        "precision_data": data_precision,
        "recall_data": data_recall,
        "coverage_data": data_coverage,
        "fid_target_unconditional": feature_frechet(features, references["target_features"]),
        "kid_target_unconditional": kid_target,
        "kid_target_unconditional_se": kid_target_se,
        "mmd_target_unconditional": mmd_rbf(features, references["target_features"]),
        "precision_target_conditional": target_precision,
        "recall_target_conditional": target_recall,
        "coverage_target_conditional": target_coverage,
    }
    if len(target_features_generated) > 1:
        metrics["fid_target_conditional"] = feature_frechet(
            target_features_generated, references["target_features"]
        )
        metrics["mmd_target_conditional"] = mmd_rbf(target_features_generated, references["target_features"])
        conditional_kid, conditional_kid_se = kid_polynomial(
            target_features_generated, references["target_features"]
        )
        metrics["kid_target_conditional"] = conditional_kid
        metrics["kid_target_conditional_se"] = conditional_kid_se
    else:
        metrics["fid_target_conditional"] = metrics["mmd_target_conditional"] = float("nan")
        metrics["kid_target_conditional"] = metrics["kid_target_conditional_se"] = float("nan")
    if base_features is not None:
        metrics["fid_pretrained_drift"] = feature_frechet(features, base_features)
        metrics["mmd_pretrained_drift"] = mmd_rbf(features, base_features)
    images01 = to_image01(images_model.cpu())
    metrics.update(image_noise_metrics(images01, noise_threshold))
    metrics["background_std_excess_vs_clean"] = (
        metrics["background_std_mean"] - noise_calibration["clean"]["background_std_mean"]
    )
    metrics.update(duplicate_metrics(features, images01, references["data_features"]))
    conditional_rows = []
    for digit in TARGET_CLASSES:
        generated_class = features[evaluation_predictions == digit]
        real_class = references["data_features"][references["data_labels"] == digit]
        conditional_rows.append(
            {
                "class": digit,
                "generated_count": len(generated_class),
                "generated_pairwise_distance": mean_pairwise_distance(generated_class),
                "real_pairwise_distance": mean_pairwise_distance(real_class),
                "class_conditional_fid": feature_frechet(generated_class, real_class)
                if len(generated_class) >= 20
                else float("nan"),
            }
        )
    conditional = pd.DataFrame(conditional_rows)
    metrics["target_intra_class_distance_mean"] = float(conditional.generated_pairwise_distance.mean())
    metrics["target_intra_class_diversity_ratio"] = float(
        (conditional.generated_pairwise_distance / conditional.real_pairwise_distance).mean()
    )
    metrics["target_class_conditional_fid_mean"] = float(conditional.class_conditional_fid.mean())
    predictions = pd.DataFrame(
        {
            "sample": np.arange(len(images_model)),
            "reward_prediction": reward_predictions.numpy(),
            "evaluation_prediction": evaluation_predictions.numpy(),
            "reward_success": reward_success.numpy(),
            "evaluation_success": evaluation_success.numpy(),
            "reward_confidence": reward_probabilities.max(1).values.numpy(),
            "evaluation_confidence": evaluation_probabilities.max(1).values.numpy(),
            "classifier_disagreement": (reward_predictions != evaluation_predictions).numpy(),
        }
    )
    # Nearest held-out real image in evaluation feature space.
    nn_index = NearestNeighbors(n_neighbors=1).fit(references["data_features"].numpy())
    distances, indices = nn_index.kneighbors(features.numpy(), return_distance=True)
    predictions["nearest_real_distance"] = distances[:, 0]
    predictions["nearest_real_test_offset"] = indices[:, 0]
    predictions["nearest_real_label"] = references["data_labels"][indices[:, 0]].numpy()
    if save_artifacts:
        np.save(output_dir / f"{prefix}_images.npy", images01.numpy())
        np.save(output_dir / f"{prefix}_features.npy", features.numpy())
        predictions.to_csv(output_dir / f"{prefix}_predictions.csv", index=False)
        conditional.to_csv(output_dir / f"{prefix}_conditional_metrics.csv", index=False)
        atomic_json(metrics, output_dir / f"{prefix}_metrics.json")
        save_grid(images01, output_dir / f"{prefix}_grid.png", prefix)
        nearest = references["data_images"][torch.from_numpy(indices[:32, 0])]
        paired = torch.stack([images01[:32], nearest], dim=1).reshape(-1, 1, 28, 28)
        save_grid(
            paired,
            output_dir / f"{prefix}_nearest_neighbors.png",
            f"{prefix}: generated / nearest real",
            n=64,
        )
    return metrics, predictions, features, conditional


@torch.no_grad()
def reference_data(c, evaluation, device):
    data = load_data(c["data"]["path"])
    test = splits(data, c["seed"])["test"]
    # Official test-source order matches the supplied notebook's reference subsets.
    ids = test[: c["evaluation"]["reference_limit"]]
    images = torch.from_numpy(data["clean"][ids].copy()).unsqueeze(1).float() / 255
    labels = torch.from_numpy(data["labels"][ids])
    _, features = classifier_outputs(evaluation, images * 2 - 1, device)
    target = labels >= 5
    if int(target.sum()) < 2 or len(images) < 2:
        raise ValueError("Insufficient test references")
    refs = dict(
        data_images=images,
        data_features=features,
        data_labels=labels,
        target_images=images[target],
        target_features=features[target],
        target_labels=labels[target],
    )
    noisy_ids = test[data["is_corrupted"][test]][:1000]
    if len(noisy_ids) == 0:
        raise ValueError("No corrupted held-out sources for noise calibration")
    clean = torch.from_numpy(data["clean"][noisy_ids].copy()).unsqueeze(1).float() / 255
    noisy = torch.from_numpy(data["observed"][noisy_ids].copy()).unsqueeze(1).float() / 255
    calibration = {"clean": image_noise_metrics(clean), "corrupted": image_noise_metrics(noisy)}
    threshold = 0.5 * (
        calibration["clean"]["background_std_median"] + calibration["corrupted"]["background_std_median"]
    )
    calibration["threshold"] = threshold
    calibration["interpretation"] = "Border-noise diagnostic; not ground truth or a classifier of noise"
    return refs, calibration, signature({"ids": ids.tolist(), "dataset": sha256(c["data"]["path"])})


@torch.no_grad()
def run(c, device, method, checkpoint=None):
    import json

    root = Path(c["output"])
    common = common_contract(c)
    reward, evaluation = load_shared(c, device)
    refs, calibration, reference_hash = reference_data(c, evaluation, device)
    model, scheduler = load_pipeline(root / "pretrain/pipeline", device, c["model"]["conditional"])
    cfg = c["evaluation"]
    labels = condition_labels(c, cfg["samples"], cfg["seed_stream"] + 1000000)

    def generate():
        return sample_ddpm(
            model,
            scheduler,
            cfg["samples"],
            cfg["steps"],
            device,
            stream_seed(c["seed"], cfg["seed_stream"]),
            batch_size=cfg["batch_size"],
            class_labels=labels,
            use_amp=c["rl"]["use_amp"],
        )[0]

    # Same base samples also define drift. Recomputed deterministically, no stale feature cache.
    base_images = generate()
    _, base_features = classifier_outputs(evaluation, base_images, device)
    selected = common["base_pipeline"]
    out = root / "evaluation" / method
    if method != "pretrained":
        manifest = json.loads((root / method / "manifest.json").read_text())
        if manifest["contract"]["common"] != common:
            raise ValueError("Evaluation protocol differs from the training contract")
        if checkpoint:
            state = load_checkpoint(checkpoint)
            compatible(state, manifest["signature"])
            model.load_state_dict(state["policy"])
            selected = sha256(checkpoint)
            out = out / f"iteration_{state['iteration']:05d}"
        else:
            completed = json.loads((root / method / "COMPLETED.json").read_text())
            selected = tree_hash(root / method / "final_pipeline")
            if selected != completed["final_pipeline"]:
                raise ValueError("Final pipeline artifact changed")
            model, scheduler = load_pipeline(
                root / method / "final_pipeline", device, c["model"]["conditional"]
            )
        images = generate()
    else:
        if checkpoint:
            raise ValueError("--checkpoint applies only to RL methods")
        images = base_images
    contract = {
        "common": common,
        "method": method,
        "selected_checkpoint": selected,
        "reference": reference_hash,
        "sampler_amp": c["rl"]["use_amp"],
        "metrics": "notebook-v1-guarded",
    }
    bind_run(out, contract)
    metrics, predictions, features, conditional = evaluate_generated(
        images,
        reward,
        evaluation,
        refs,
        device,
        out,
        "generated",
        base_features=base_features,
        noise_calibration=calibration,
        noise_threshold=calibration["threshold"],
    )
    np.save(
        out / "class_masses.npy", np.bincount(predictions.evaluation_prediction, minlength=10) / len(images)
    )
    if labels is not None:
        np.save(out / "condition_labels.npy", labels.numpy())
        metrics["conditioning_accuracy"] = float(
            (torch.from_numpy(predictions.evaluation_prediction.to_numpy()) == labels).float().mean()
        )
    metrics["smoke"] = c["smoke"]
    metrics["method"] = method
    if method != "pretrained":
        state = load_checkpoint(checkpoint if checkpoint else root / method / "checkpoints/latest.pt")
        history = state.get("history", [])
        metrics["training_generated_images"] = state.get("generated_images_total")
        metrics["training_seconds"] = (
            state.get("warmup_seconds", 0.0) + sum(row["iteration_seconds"] for row in history)
            if "history" in state
            else state.get("training_seconds")
        )
        metrics["optimizer_steps"] = (
            history[-1].get("optimizer_steps_total") if history else state.get("optimizer_steps")
        )
    atomic_json(metrics, out / "metrics.json")
    atomic_json(calibration, out / "noise_calibration.json")
    print(
        json.dumps(
            {
                k: metrics[k]
                for k in ("method", "reward_task_success", "evaluation_task_success", "fid_data", "smoke")
            },
            indent=2,
        )
    )
    return metrics


def compare(c):
    import json

    root = Path(c["output"])
    methods = ("pretrained", "baseline", "discriminator")
    manifests = [json.loads((root / "evaluation" / m / "manifest.json").read_text()) for m in methods]
    shared = [
        {k: d["contract"][k] for k in ("common", "reference", "sampler_amp", "metrics")} for d in manifests
    ]
    if any(x != shared[0] for x in shared[1:]):
        raise ValueError("Cannot compare runs with different inputs/evaluation protocols")
    rl_contracts = [json.loads((root / m / "manifest.json").read_text())["contract"] for m in methods[1:]]
    budgets = [{k: v for k, v in d["rl"].items() if k != "lambda_dist"} for d in rl_contracts]
    if budgets[0] != budgets[1]:
        raise ValueError("RL optimization budgets differ")
    current_common = common_contract(c)
    for method, manifest in zip(methods, manifests):
        if manifest["contract"]["common"] != current_common:
            raise ValueError("Evaluated artifacts differ from current inputs/configuration")
        current_hash = (
            current_common["base_pipeline"]
            if method == "pretrained"
            else tree_hash(root / method / "final_pipeline")
        )
        if current_hash != manifest["contract"]["selected_checkpoint"]:
            raise ValueError("Evaluated pipeline artifact changed")
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    rows = [json.loads((root / "evaluation" / m / "metrics.json").read_text()) for m in methods]
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    checkpoint_rows = []
    for method, row in zip(methods, rows):
        iteration = (
            0
            if method == "pretrained"
            else json.loads((root / method / "COMPLETED.json").read_text())["iterations"]
        )
        checkpoint_rows.append({**row, "iteration": iteration})
        for path in sorted((root / "evaluation" / method).glob("iteration_*/metrics.json")):
            snapshot_manifest = json.loads(path.with_name("manifest.json").read_text())
            snapshot_protocol = {
                k: snapshot_manifest["contract"][k] for k in ("common", "reference", "sampler_amp", "metrics")
            }
            if snapshot_protocol != shared[0]:
                raise ValueError("Snapshot evaluation protocol differs")
            snapshot_path = root / method / "checkpoints" / (path.parent.name + ".pt")
            if sha256(snapshot_path) != snapshot_manifest["contract"]["selected_checkpoint"]:
                raise ValueError("Evaluated snapshot changed")
            item = json.loads(path.read_text())
            checkpoint_rows.append({**item, "iteration": int(path.parent.name.split("_")[1])})
    all_metrics = pd.DataFrame(checkpoint_rows).drop_duplicates(["method", "iteration"], keep="last")
    all_metrics.to_csv(out / "all_checkpoint_metrics.csv", index=False)
    matched_reward_table(all_metrics).to_csv(out / "matched_reward_comparison.csv", index=False)
    comparison_plots(table, out)
    grids = [
        torch.from_numpy(np.load(root / "evaluation" / m / "generated_images.npy"))[:16] for m in methods
    ]
    paired = torch.stack(grids, 1).flatten(0, 1)
    save_grid(
        paired,
        out / "paired_samples.png",
        "Each triplet: pretrained / baseline / discriminator",
        n=48,
        columns=6,
    )
    note = (
        "SMOKE ONLY: mechanics checked; no scientific inference."
        if c["smoke"]
        else "Single-seed measured run. Repeat with multiple root seeds before drawing robust conclusions."
    )
    (out / "report.md").write_text(
        "# Measured comparison\n\n"
        + note
        + "\n\n"
        + table[
            [
                "method",
                "evaluation_task_success",
                "fid_data",
                "effective_target_class_modes",
                "background_std_mean",
            ]
        ].to_csv(index=False)
        + "\nFeature Fréchet uses the independent MNIST encoder. Lower noise is a diagnostic, not proof of quality.\n"
        + "Discriminator incurs extra generation/BCE cost; equal GRPO budget is not equal wall time.\n"
    )
    return table


def evaluate_saved(c, device, method):
    root = Path(c["output"])
    paths = sorted((root / method / "checkpoints").glob("iteration_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No saved checkpoints for {method}")
    return [run(c, device, method, checkpoint=path) for path in paths]


def matched_reward_table(history, thresholds=(0.70, 0.80, 0.90, 0.95), tolerance=0.02):
    """Original retrospective pair selection, only from full evaluated checkpoints."""
    matched = []
    for threshold in thresholds:
        left = history[(history.method == "baseline") & (history.evaluation_task_success >= threshold)]
        right = history[(history.method == "discriminator") & (history.evaluation_task_success >= threshold)]
        pairs = []
        for _, baseline in left.iterrows():
            for _, discriminator in right.iterrows():
                gap = abs(
                    float(baseline.evaluation_task_success) - float(discriminator.evaluation_task_success)
                )
                if gap <= tolerance:
                    distance = abs(float(baseline.evaluation_task_success) - threshold) + abs(
                        float(discriminator.evaluation_task_success) - threshold
                    )
                    pairs.append((gap, distance, baseline, discriminator))
        if pairs:
            gap, _, baseline, discriminator = min(
                pairs, key=lambda x: (x[0], x[1], int(x[2].iteration) + int(x[3].iteration))
            )
            row = {"threshold": threshold, "status": "matched_on_full_evaluation", "success_gap": gap}
            for prefix, item in [("baseline", baseline), ("discriminator", discriminator)]:
                for field in (
                    "iteration",
                    "evaluation_task_success",
                    "reward_task_success",
                    "fid_data",
                    "fid_target_conditional",
                    "normalized_target_class_entropy",
                    "target_intra_class_diversity_ratio",
                    "mmd_data",
                    "target_class_tv",
                ):
                    if field in item:
                        row[f"{prefix}_{field}"] = item[field]
        else:
            row = {
                "threshold": threshold,
                "status": "no_comparable_evaluated_checkpoints",
                "tolerance": tolerance,
                "baseline_confirmed_count": len(left),
                "discriminator_confirmed_count": len(right),
            }
        matched.append(row)
    return pd.DataFrame(matched)
