"""Measured comparisons and bounded interpretation; no invented results or between-seed intervals."""

import json
from pathlib import Path

import pandas as pd

from distributional_rl.runtime.mnist import atomic_json, sha256, signature


def _valid_evaluation(folder):
    path = folder / "completion.json"
    if not path.exists():
        return False
    try:
        done = json.loads(path.read_text())
        return all(
            (folder / p).is_file() and sha256(folder / p) == digest for p, digest in done["files"].items()
        )
    except (OSError, ValueError, KeyError):
        return False


def collect_tables(c):
    root = Path(c.output)
    final = []
    checkpoints = []
    per_class = []
    compute = []
    folder = root / "pretrained"
    shared_signature = signature(json.loads((root / "shared/manifest.json").read_text()))
    if (folder / "metrics.json").exists() and _valid_evaluation(folder):
        row = {"method": "pretrained", **json.loads((folder / "metrics.json").read_text())}
        row["wall_clock_seconds"] = 0.0
        final.append(row)
        checkpoints.append(row)
        frame = pd.read_csv(folder / "per_class_metrics.csv")
        frame["method"] = "pretrained"
        per_class.extend(frame.to_dict("records"))
    for name in c.experiments:
        folder = root / "runs" / name
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            continue
        contract = json.loads(manifest_path.read_text())["contract"]
        if contract["shared_signature"] != shared_signature or contract["experiment"] != c.specs[name]:
            continue
        if "method" in contract and contract["method"] != c.methods[name]:
            continue
        for path in sorted((folder / "evaluation").glob("iteration_*/metrics.json")):
            if not _valid_evaluation(path.parent):
                continue
            row = {"method": name, **json.loads(path.read_text())}
            checkpoints.append(row)
            if row["iteration"] == c.training["iterations"] and (folder / "completion.json").exists():
                final.append(row)
                frame = pd.read_csv(path.with_name("per_class_metrics.csv"))
                frame["method"] = name
                per_class.extend(frame.to_dict("records"))
        path = folder / "completion.json"
        if path.exists():
            costs = {"method": name, **json.loads(path.read_text())["compute"]}
            attempts_path = folder / "logs/worker_attempts.json"
            if attempts_path.exists():
                attempts = json.loads(attempts_path.read_text())["attempts"]
                costs["worker_process_wall_seconds"] = sum(a["seconds"] for a in attempts)
                costs["failed_attempt_seconds"] = sum(a["seconds"] for a in attempts if a["returncode"] != 0)
                costs["worker_process_gpu_hours"] = (
                    costs["worker_process_wall_seconds"] / 3600
                    if c.hardware["accelerator"] == "cuda"
                    else None
                )
            compute.append(costs)
    return {
        "final": pd.DataFrame(final),
        "checkpoints": pd.DataFrame(checkpoints),
        "per_class": pd.DataFrame(per_class),
        "compute": pd.DataFrame(compute),
    }


def matched_task(table, tolerance):
    """Descriptive pairs by generated conditioning accuracy, never official-test FD selection."""
    rows = []
    for left, right in [
        ("grpo_class", "am_class"),
        ("grpo_disc", "am_disc"),
        ("grpo_mmd", "am_mmd"),
        ("grpo_gkl", "am_gkl"),
        ("grpo_class_disc_003", "am_class_disc_003"),
        ("grpo_class_disc_010", "am_class_disc_010"),
    ]:
        a = table[table.method == left]
        b = table[table.method == right]
        pairs = []
        for _, x in a.iterrows():
            for _, y in b.iterrows():
                gap = abs(x.evaluation_conditioning_accuracy - y.evaluation_conditioning_accuracy)
                if gap <= tolerance:
                    pairs.append((gap, abs(x.iteration - y.iteration), x, y))
        if pairs:
            gap, _, x, y = min(pairs, key=lambda p: (p[0], p[1]))
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "status": "descriptive_matched_pair",
                    "accuracy_gap": gap,
                    "left_iteration": x.iteration,
                    "right_iteration": y.iteration,
                    "left_conditional_fd": x.conditional_feature_fd,
                    "right_conditional_fd": y.conditional_feature_fd,
                }
            )
        else:
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "status": "no_comparable_evaluated_pair",
                    "tolerance": tolerance,
                }
            )
    return pd.DataFrame(rows)


def _markdown_table(frame):
    columns = list(frame.columns)

    def cell(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, float):
            return f"{x:.5g}"
        return str(x)

    return (
        "| "
        + " | ".join(columns)
        + " |\n| "
        + " | ".join(["---"] * len(columns))
        + " |\n"
        + "".join(
            "| " + " | ".join(cell(v) for v in row) + " |\n"
            for row in frame.itertuples(index=False, name=None)
        )
    )


def generate_report(c):
    from distributional_rl.reporting.plots import generate_figures
    from distributional_rl.training.mnist_preparation import verify_shared

    shared = verify_shared(c)
    root = Path(c.output)
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    tables = collect_tables(c)
    if tables["final"].empty:
        raise ValueError("No measured evaluation artifacts; run evaluate first")
    for key, name in [
        ("final", "final_metrics"),
        ("checkpoints", "checkpoint_metrics"),
        ("per_class", "per_class_metrics"),
        ("compute", "compute_summary"),
    ]:
        tables[key].to_csv(out / f"{name}.csv", index=False)
    matched = matched_task(tables["checkpoints"], tolerance=c.plotting["matched_task_accuracy_tolerance"])
    matched.to_csv(out / "matched_task_comparison.csv", index=False)
    numeric = []
    final = tables["final"].set_index("method")
    pairs = [
        ("grpo_class", "grpo_class_disc_003"),
        ("grpo_class", "grpo_class_disc_010"),
        ("grpo_class_disc_003", "grpo_class_disc_010"),
        ("grpo_disc", "grpo_class_disc_010"),
        ("am_class", "am_class_disc_003"),
        ("am_class", "am_class_disc_010"),
        ("am_class_disc_003", "am_class_disc_010"),
        ("am_disc", "am_class_disc_010"),
        *[("pretrained", name) for name in c.experiments],
    ]
    for left, right in pairs:
        if left not in final.index or right not in final.index:
            continue
        numeric.append(
            {
                "left": left,
                "right": right,
                "differences_right_minus_left": {
                    k: float(final.loc[right, k] - final.loc[left, k])
                    for k in (
                        "evaluation_conditioning_accuracy",
                        "conditional_feature_fd",
                        "conditional_mmd2",
                        "conditional_diversity_ratio",
                        "noisy_background_fraction",
                    )
                    if pd.notna(final.loc[right, k]) and pd.notna(final.loc[left, k])
                },
            }
        )
    provenance = json.loads((root / "shared/pretrained_manifest.json").read_text())
    sections = {
        "experimental_configuration": c.to_dict(),
        "input_and_pretrained_provenance": provenance,
        "run_inventory": [
            {
                "experiment": name,
                **(
                    json.loads((root / "runs" / name / "status.json").read_text())
                    if (root / "runs" / name / "status.json").exists()
                    else {"status": "not_started"}
                ),
            }
            for name in c.experiments
        ],
        "final_quantitative_results": tables["final"].to_dict("records"),
        "per_class_results": tables["per_class"].to_dict("records"),
        "distribution_alignment": "36-dimensional train-normalized independent DigitNet+noise features; requested-class macro metrics",
        "diversity": "Within requested classes, not pooled between-class variance",
        "noise_analysis": "Background energy threshold calibrated on internal training sources; proxy only",
        "discriminator_diagnostics": "One frozen conditional target/pretrained feature-space discriminator. No RL discriminator training loss.",
        "lambda_comparison": numeric,
        "computational_cost": tables["compute"].to_dict("records"),
        "limitations": [
            "One experimental seed (0); no between-seed confidence intervals.",
            "512 generated samples (about 102/class): finite-sample discrepancy estimates may be variable.",
            "Frozen D approximates q_E(z|c)/p_ref,E(z|c), not q/p_current and not exact image density ratios.",
            "Fixed calibration and reference trajectory KL prevent an automatic claim of exact endpoint reverse-KL minimization.",
            "GRPO group normalization/clipping and discretized lean AM need not optimize identical population functionals.",
            "Equal iterations are not equal optimizer updates, network evaluations, wall time or GPU-hours.",
            "Classifiers share clean training sources; their initializations and weights differ. Clean-only training can shift on noisy generations.",
            "Official test is excluded from all auxiliary fitting/calibration and is not used for choosing checkpoints.",
            "If pretraining exposure is train+test, official test is independent of fine-tuning but not of the pretrained DDPM.",
            "Pretraining exposure is " + str(provenance["pretraining_exposure"]) + ".",
            "SMOKE: synthetic mechanics only; no scientific inference."
            if c.smoke
            else "CUDA/runtime measurements are recorded per actual run; no extrapolated benchmark is presented as measured.",
        ],
    }
    real_path = root / "pretrained/real_vs_real_reference.json"
    if real_path.exists():
        sections["real_vs_real_reference"] = json.loads(real_path.read_text())
    atomic_json(sections, out / "scientific_report.json")
    main = tables["final"][
        [
            "method",
            "evaluation_conditioning_accuracy",
            "feature_fd",
            "conditional_feature_fd",
            "conditional_mmd2",
            "conditional_diversity_ratio",
            "feature_near_duplicate_fraction",
            "noisy_background_fraction",
        ]
    ].copy()
    main = main.merge(
        tables["compute"][["method", "wall_clock_seconds"]]
        if not tables["compute"].empty
        else pd.DataFrame(columns=["method", "wall_clock_seconds"]),
        on="method",
        how="left",
    )
    content = "# Conditional MNIST: GRPO / lean Adjoint Matching\n\n"
    if c.smoke:
        content += (
            "**SMOKE: synthetic mechanics only. These numbers are not MNIST experimental results.**\n\n"
        )
    content += (
        "**"
        + provenance.get(
            "notice", "Archived v2 pretraining evidence: " + str(provenance["pretraining_exposure"])
        )
        + "**\n\n"
    )
    content += "## Experimental configuration\n\nSeed 0; target classes 5–9; identical shared artifacts and frozen-reference terminal decoder.\n\n"
    content += (
        "## Input data and pretrained provenance\n\n"
        + f"Dataset SHA256: `{shared['dataset_sha256']}`. Pretraining exposure: `{provenance['pretraining_exposure']}`.\n\n"
    )
    content += (
        "## Run completion status\n\n"
        + _markdown_table(pd.DataFrame(sections["run_inventory"])[["experiment", "status"]])
        + "\n"
    )
    content += "## Final quantitative results\n\n" + _markdown_table(main) + "\n"
    for title, text in [
        ("Per-class results", "See per_class_metrics.csv and requested-condition heatmaps."),
        ("Distribution alignment", sections["distribution_alignment"]),
        ("Diversity", sections["diversity"]),
        ("Noise analysis", sections["noise_analysis"]),
        ("Discriminator diagnostics", sections["discriminator_diagnostics"]),
        (
            "Lambda comparison",
            "Differences at the fixed final budget are saved in scientific_report.json; no superiority or statistical-significance claim is inferred.",
        ),
        (
            "Computational cost",
            "See compute_summary.csv. GRPO makes two updates per iteration; AM makes one. Measured preparation/profiling/evaluation costs are recorded separately.",
        ),
    ]:
        content += f"## {title}\n\n{text}\n\n"
    content += "## Limitations\n\n" + "\n".join("- " + s for s in sections["limitations"]) + "\n"
    (out / "report.md").write_text(content)
    generate_figures(c, tables)
    return sections


def display_results(c):
    """Notebook rendering only; no recomputation of scientific artifacts."""
    from IPython.display import Image, Markdown, display

    root = Path(c.output) / "comparison"
    display(Markdown((root / "report.md").read_text()))
    display(pd.read_csv(root / "final_metrics.csv"))
    for stem in (
        "paired_all_methods",
        "final_conditional_feature_fd",
        "tradeoff_conditional_feature_fd_evaluation_conditioning_accuracy",
        "compute_breakdown",
    ):
        path = root / "figures" / f"{stem}.png"
        if path.exists():
            display(Image(filename=str(path)))
