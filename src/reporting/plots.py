"""Regenerable scientific figures, always from saved numeric artifacts."""

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "pretrained": "#555555",
    "grpo_class": "#e68613",
    "grpo_disc": "#348abd",
    "grpo_class_disc_003": "#8eba42",
    "grpo_class_disc_010": "#169b77",
    "am_class": "#988ed5",
    "am_disc": "#e24a33",
    "am_mmd": "#d65f9e",
    "grpo_mmd": "#b36a92",
    "am_class_disc_003": "#7b458b",
    "am_class_disc_010": "#ac4f78",
}
LABELS = {
    "pretrained": "Pretrained",
    "grpo_class": "GRPO-C",
    "grpo_disc": "GRPO-D",
    "grpo_class_disc_003": "GRPO-C+D (λ=.03)",
    "grpo_class_disc_010": "GRPO-C+D (λ=.1)",
    "am_class": "AM-C",
    "am_disc": "AM-D",
    "am_mmd": "AM-MMD",
    "grpo_mmd": "GRPO-MMD",
    "am_class_disc_003": "AM-C+D (λ=.03)",
    "am_class_disc_010": "AM-C+D (λ=.1)",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    }
)


def save_figure(c, fig, path, title=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if title:
        fig.suptitle(("SMOKE: synthetic mechanics only | " if c.smoke else "") + title)
    for extension in c.plotting["formats"]:
        fig.savefig(path.with_suffix("." + extension), dpi=c.plotting["dpi"], bbox_inches="tight")
    plt.close(fig)


def grid(c, values, path, title="", columns=8, labels=None):
    values = np.asarray(values).reshape(-1, 28, 28)
    if not len(values):
        return
    fig, axes = plt.subplots(
        math.ceil(len(values) / columns),
        columns,
        figsize=(columns, math.ceil(len(values) / columns)),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, x) in enumerate(zip(axes.flat, values)):
        ax.imshow((x + 1) / 2, cmap="gray", vmin=0, vmax=1)
        if labels is not None:
            ax.set_title(str(labels[i]), fontsize=8)
    save_figure(c, fig, path, title)


def sample_figures(c, folder):
    folder = Path(folder)
    samples = folder / "samples"
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    x = np.load(samples / "generated_images.npy")
    labels = np.load(samples / "condition_labels.npy")
    grid(
        c,
        x[:50],
        figures / "samples",
        "Fixed generated sequence; requested conditions",
        columns=10,
        labels=labels[:50],
    )
    for cl in range(5, 10):
        grid(c, x[labels == cl][:25], figures / f"class_{cl}", f"Requested class {cl}", columns=5)
    nearest = np.load(samples / "nearest_images.npy")
    n = min(len(x), c.evaluation["nearest_examples"])
    paired = np.stack([x[:n], nearest[:n]], 1).reshape(-1, 1, 28, 28)
    grid(
        c,
        paired,
        figures / "nearest_official_test",
        "Generated / nearest held-out real within condition",
        columns=10,
    )
    for name in ("reward", "evaluation"):
        matrix = np.load(samples / f"{name}_confusion.npy")
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(matrix[5:10, :], cmap="Blues")
        fig.colorbar(im, ax=ax, label="Count")
        ax.set_yticks(range(5), range(5, 10))
        ax.set_xticks(range(10))
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Requested condition")
        save_figure(c, fig, figures / f"{name}_confusion", f"{name.title()} classifier confusion")


def _curve(c, frames, field, path, ylabel=None, xfield="iteration", title=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    any_values = False
    for name, frame in frames.items():
        if field not in frame or xfield not in frame:
            continue
        valid = frame[field].notna() & frame[xfield].notna()
        if not valid.any():
            continue
        ax.plot(
            frame.loc[valid, xfield],
            frame.loc[valid, field],
            label=LABELS.get(name, name),
            color=COLORS.get(name),
            marker="o",
            markersize=3,
        )
        any_values = True
    if not any_values:
        plt.close(fig)
        return
    ax.set_xlabel("Iteration" if xfield == "iteration" else xfield.replace("_", " "))
    ax.set_ylabel(ylabel or field.replace("_", " "))
    ax.legend(fontsize=8)
    save_figure(c, fig, path, title or ylabel or field.replace("_", " "))


def shared_figures(c):
    root = Path(c.output) / "shared"
    reports = root / "auxiliary_reports"
    out = reports / "figures"
    out.mkdir(exist_ok=True)
    examples = reports / "dataset_examples.npz"
    if examples.exists():
        with np.load(examples) as d:
            n = min(len(d["clean"]), len(d["noisy"]))
            arrays = np.stack([d["clean"][:n], d["noisy"][:n]], 1).reshape(-1, 28, 28) / 127.5 - 1
            grid(
                c,
                arrays,
                out / "dataset_clean_noisy",
                "Allowed clean train / noisy training observations",
                columns=10,
            )
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(range(10), d["class_counts"])
            ax.set_xticks(range(10))
            ax.set_ylabel("Allowed training sources")
            ax.set_xlabel("MNIST class")
            save_figure(c, fig, out / "dataset_class_counts", "Clean-only training sources")
    frames = {}
    for name in ("reward", "evaluation"):
        path = reports / f"{name}_training.csv"
        if path.exists():
            frames[name] = pd.read_csv(path)
    for field in ("loss", "train_accuracy", "validation_accuracy"):
        _curve(
            c,
            frames,
            field,
            out / f"classifier_{field}",
            xfield="epoch",
            title="DigitNet training: shared sources, independent initializations",
        )
    fig, ax = plt.subplots(figsize=(7, 4))
    available = False
    for i, name in enumerate(("reward", "evaluation")):
        path = reports / f"{name}_test_report.json"
        if path.exists():
            report = json.loads(path.read_text())
            entries = [k for k in ("clean", "noisy", "observed") if k in report]
            ax.bar(
                np.arange(len(entries)) + (i - 0.5) * 0.3,
                [report[k]["accuracy"] for k in entries],
                width=0.3,
                label=name,
            )
            ax.set_xticks(range(len(entries)), entries)
            available = True
        pred_path = reports / f"{name}_paired_predictions.csv"
        if pred_path.exists():
            predictions = pd.read_csv(pred_path)
            fig2, axes = plt.subplots(1, 2, figsize=(10, 3))
            for source, part in predictions.groupby("source"):
                axes[0].hist(part.confidence, bins=30, alpha=0.5, density=True, label=source)
                axes[1].hist(part.target_probability, bins=30, alpha=0.5, density=True, label=source)
            for a, label in zip(axes, ("Confidence", "Requested-class probability")):
                a.set_xlabel(label)
                a.set_ylabel("Density")
                a.legend()
            save_figure(
                c, fig2, out / f"{name}_confidence_distributions", "Official-test classification diagnostics"
            )
        for source in ("clean", "observed", "noisy"):
            path = reports / f"{name}_{source}_confusion.npy"
            if path.exists():
                fig2, a = plt.subplots(figsize=(5, 4))
                im = a.imshow(np.load(path), cmap="Blues")
                fig2.colorbar(im, ax=a, label="Count")
                a.set_xlabel("Prediction")
                a.set_ylabel("Official test label")
                save_figure(c, fig2, out / f"{name}_{source}_confusion", f"{name} classifier: {source}")
    if available:
        ax.set_ylabel("Official-test accuracy")
        ax.legend()
        save_figure(
            c,
            fig,
            out / "classifier_clean_noisy_accuracy",
            "Clean-only classifiers: distribution-shift diagnostic",
        )
    else:
        plt.close(fig)
    dpath = reports / "discriminator_training.csv"
    if dpath.exists():
        frame = pd.read_csv(dpath)
        for field in (
            "loss",
            "validation_bce",
            "accuracy",
            "validation_accuracy",
            "validation_auc",
            "gradient_norm",
            "real_logit_mean",
            "fake_logit_mean",
            "validation_saturation",
        ):
            _curve(
                c,
                {"shared frozen D": frame},
                field,
                out / f"discriminator_{field}",
                xfield="update",
                title="Shared D preparation only; no discriminator updates during RL",
            )
    path = reports / "discriminator_validation.npz"
    if path.exists():
        with np.load(path) as d:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(d["fpr"], d["tpr"])
            axes[0].plot([0, 1], [0, 1], ":", color="gray")
            axes[0].set_xlabel("False positive rate")
            axes[0].set_ylabel("True positive rate")
            axes[1].hist(d["real"], bins=30, density=True, alpha=0.5, label="Internal-val real")
            axes[1].hist(d["fake"], bins=30, density=True, alpha=0.5, label="Fresh pretrained fake")
            axes[1].set_xlabel("Conditional logit")
            axes[1].set_ylabel("Density")
            axes[1].legend()
            save_figure(
                c, fig, out / "discriminator_roc_and_logits", "Frozen D: train-only internal validation"
            )


def generate_figures(c, tables):
    """Regeneration reads CSV/NPY only; no generator inference or training."""
    root = Path(c.output)
    out = root / "comparison/figures"
    out.mkdir(parents=True, exist_ok=True)
    shared_figures(c)
    training = {}
    evaluation = {}
    compute = {}
    for name in c.experiments:
        folder = root / "runs" / name
        for key, destination in [("training", training), ("evaluation", evaluation), ("compute", compute)]:
            path = folder / "logs" / f"{key}_history.csv"
            if path.exists():
                destination[name] = pd.read_csv(path)
    fields = {
        "raw_task_mean": "Raw requested-class log probability",
        "raw_task_std": "Task reward standard deviation",
        "calibrated_task_mean": "Calibrated task reward",
        "weighted_distribution_std": "Weighted calibrated distribution reward std",
        "transition_kl": "Reference transition KL (sum over pixels)",
        "gradient_norm": "Clipped-step gradient norm",
        "active_group_fraction": "GRPO active-group fraction",
        "ratio_mean": "GRPO transition ratio mean",
        "ratio_std": "GRPO transition ratio std",
        "clip_fraction": "GRPO clipping fraction",
        "advantage_std": "GRPO group-relative advantage std",
        "adjoint_rms": "Lean adjoint RMS",
        "control_norm": "AM control squared norm",
        "selected_transitions": "Selected transition/image pairs",
    }
    for field, label in fields.items():
        _curve(c, training, field, out / f"training_{field}", label)
    for name, frame in training.items():
        for field in ("combined_reward_mean", "raw_distribution_mean", "loss"):
            _curve(
                c,
                {name: frame},
                field,
                out / f"{name}_{field}",
                title=LABELS.get(name, name) + ": " + field.replace("_", " "),
            )
        if {"raw_task_std", "weighted_distribution_std"} <= set(frame):
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(frame.iteration, frame.raw_task_std, label="raw task std")
            ax.plot(
                frame.iteration, frame.weighted_distribution_std, label="weighted calibrated distribution std"
            )
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Component scale (see calibration)")
            ax.legend()
            save_figure(c, fig, out / f"{name}_component_scales", name)
    for field, label in {
        "evaluation_conditioning_accuracy": "Independent requested-condition accuracy",
        "conditional_feature_fd": "Conditional MNIST feature FD",
        "conditional_mmd2": "Conditional feature MMD²",
        "conditional_diversity_ratio": "Within-condition diversity / clean real diversity",
        "noisy_background_fraction": "Noisy background fraction (train-calibrated proxy)",
        "feature_near_duplicate_fraction": "Feature near-duplicate fraction",
        "background_energy": "Border energy",
        "horizontal_variation": "Horizontal pixel variation",
        "frozen_discriminator_mean": "Frozen target/pretrained feature-ratio score (approximate)",
    }.items():
        _curve(c, evaluation, field, out / f"evaluation_{field}", label)
    for field in (
        "sampling_seconds",
        "statistics_seconds",
        "policy_update_seconds",
        "adjoint_seconds",
        "iteration_seconds",
        "peak_gpu_bytes",
    ):
        _curve(c, compute, field, out / f"compute_{field}")
    finals = tables["final"]
    perclass = tables["per_class"]
    checkpoints = tables["checkpoints"]
    if finals.empty:
        return
    metrics = [
        "evaluation_conditioning_accuracy",
        "conditional_feature_fd",
        "conditional_mmd2",
        "conditional_diversity_ratio",
        "feature_near_duplicate_fraction",
        "noisy_background_fraction",
        "wall_clock_seconds",
    ]
    for metric in metrics:
        if metric not in finals:
            continue
        values = pd.to_numeric(finals[metric], errors="coerce")
        valid = values.notna()
        fig, ax = plt.subplots(figsize=(9, 4))
        names = finals.loc[valid, "method"]
        ax.bar(
            [LABELS.get(n, n) for n in names], values[valid], color=[COLORS.get(n, "#888888") for n in names]
        )
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel(metric.replace("_", " "))
        save_figure(c, fig, out / f"final_{metric}", metric.replace("_", " "))
    for field in ("feature_fd", "mmd2", "diversity_ratio", "evaluation_accuracy"):
        if perclass.empty or field not in perclass:
            continue
        pivot = perclass.pivot(index="method", columns="class", values=field)
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(pivot)), [LABELS.get(n, n) for n in pivot.index])
        ax.set_xticks(range(5), range(5, 10))
        ax.set_xlabel("Requested condition")
        fig.colorbar(im, ax=ax, label=field)
        save_figure(c, fig, out / f"per_class_{field}", field.replace("_", " "))
    folders = {"pretrained": root / "pretrained"}
    for name in c.experiments:
        if name not in set(finals.method):
            continue
        path = root / "runs" / name / "evaluation" / f"iteration_{c.training['iterations']:05d}"
        if (path / "samples/generated_images.npy").exists():
            folders[name] = path
    for folder in folders.values():
        sample_figures(c, folder)
    # Each row has the same exact requested conditions and RNG stream; no sample selection.
    count = min(10, min(len(np.load(p / "samples/generated_images.npy")) for p in folders.values()))
    fig, axes = plt.subplots(len(folders), count, figsize=(count, len(folders) * 1.1), squeeze=False)
    for row, (name, folder) in enumerate(folders.items()):
        x = np.load(folder / "samples/generated_images.npy")[:count]
        condition = np.load(folder / "samples/condition_labels.npy")[:count]
        for j, ax in enumerate(axes[row]):
            ax.imshow((x[j, 0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"c={condition[j]}, i={j}")
            if j == 0:
                ax.set_ylabel(LABELS.get(name, name), rotation=0, ha="right", va="center")
    save_figure(c, fig, out / "paired_all_methods", "Paired initial and transition randomness; all methods")
    from sklearn.decomposition import PCA

    from distributional_rl.runtime.mnist import load_checkpoint

    training_z = load_checkpoint(root / "shared/evaluation_training_features.pt")["features"].numpy()
    pca = PCA(n_components=2, svd_solver="full").fit(training_z)
    fig, ax = plt.subplots(figsize=(7, 5))
    coords = {}
    for name, folder in folders.items():
        z = np.load(folder / "samples/features.npy")
        xy = pca.transform(z)
        coords[name] = xy
        ax.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.35, color=COLORS.get(name), label=LABELS.get(name, name))
    ax.set_xlabel(f"Train-fitted PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"Train-fitted PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.legend(fontsize=7)
    np.savez_compressed(
        root / "comparison/pca_coordinates.npz", mean=pca.mean_, components=pca.components_, **coords
    )
    save_figure(
        c,
        fig,
        out / "feature_pca",
        "Shared projection fitted on allowed training features, not official test",
    )
    for xfield, xlabel, yfield, ylabel in [
        (
            "conditional_feature_fd",
            "Conditional MNIST feature FD",
            "evaluation_conditioning_accuracy",
            "Independent conditioning accuracy",
        ),
        (
            "wall_clock_seconds",
            "Measured active run wall time (s)",
            "conditional_feature_fd",
            "Conditional MNIST feature FD",
        ),
        (
            "wall_clock_seconds",
            "Measured active run wall time (s)",
            "evaluation_conditioning_accuracy",
            "Independent conditioning accuracy",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, frame in checkpoints.groupby("method"):
            if xfield not in frame or yfield not in frame:
                continue
            values = frame.dropna(subset=[xfield, yfield]).sort_values("iteration")
            if values.empty:
                continue
            ax.plot(
                values[xfield],
                values[yfield],
                "-o",
                markersize=4,
                color=COLORS.get(name),
                label=LABELS.get(name, name),
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)
        save_figure(
            c,
            fig,
            out / f"tradeoff_{xfield}_{yfield}",
            "Observed evaluated checkpoints; no best-checkpoint selection",
        )
    # Actual per-run accumulated measured phase costs, including statistics refresh for MMD/GKL.
    if compute:
        names = list(compute)
        fig, ax = plt.subplots(figsize=(9, 4))
        bottom = np.zeros(len(names))
        for field, label in [
            ("sampling_seconds", "Rollout"),
            ("statistics_seconds", "Statistics"),
            ("policy_update_seconds", "Policy update"),
        ]:
            values = np.array([compute[n][field].sum() if field in compute[n] else 0 for n in names])
            ax.bar([LABELS.get(n, n) for n in names], values, bottom=bottom, label=label)
            bottom += values
        ax.set_ylabel("Measured seconds")
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
        save_figure(
            c,
            fig,
            out / "compute_breakdown",
            "Training phase cost; auxiliary preparation and evaluation separate",
        )
    lambda_names = [
        "grpo_class",
        "grpo_class_disc_003",
        "grpo_class_disc_010",
        "grpo_disc",
        "am_class",
        "am_class_disc_003",
        "am_class_disc_010",
        "am_disc",
    ]
    subset = finals[finals.method.isin(lambda_names)]
    if not subset.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        for _, r in subset.iterrows():
            ax.scatter(
                r.conditional_feature_fd,
                r.evaluation_conditioning_accuracy,
                label=LABELS.get(r.method, r.method),
                color=COLORS.get(r.method),
                s=60,
            )
        ax.set_xlabel("Conditional MNIST feature FD")
        ax.set_ylabel("Independent conditioning accuracy")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
        save_figure(
            c,
            fig,
            out / "lambda_comparison",
            "Shared calibration and reference strength; GRPO/AM update budgets differ",
        )
    manifest = {
        "figures": [
            str(p.relative_to(root)) for p in sorted(out.glob("*")) if p.suffix in (".png", ".pdf", ".svg")
        ],
        "source": "saved CSV/NPY artifacts; absent checkpoints are not synthesized",
    }
    (out / "figure_manifest.json").write_text(json.dumps(manifest, indent=2))
