from pathlib import Path
from zipfile import ZipFile

import nbformat
import numpy as np
import pytest
import torch

from distributional_rl.evaluation.mnist import common_metrics, evaluate_experiments
from distributional_rl.reporting.artifacts import export_artifacts, verify_archive
from distributional_rl.reporting.mnist import generate_report
from distributional_rl.training.mnist import run

ROOT = Path(__file__).resolve().parents[1]


def test_scientific_figure_export_formats(config, tmp_path):
    from distributional_rl.reporting.plots import grid

    config.plotting["formats"] = ["png", "pdf", "svg"]
    path = tmp_path / "figure"
    grid(config, np.zeros((5, 1, 28, 28)), path, "Format verification", columns=5, labels=range(5, 10))
    assert path.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    assert "<svg" in path.with_suffix(".svg").read_text()


def test_metric_grouping_uses_conditions_not_classifier_predictions(config):
    torch.manual_seed(0)
    labels = torch.tensor([5, 6, 7, 8, 9] * 4)
    z = torch.randn(20, 36)
    images = torch.rand(20, 1, 28, 28) * 2 - 1
    reference = {"features": z.clone(), "labels": labels, "images": images}
    metrics, frame = common_metrics(config, z, labels, images, reference)
    assert metrics["conditional_feature_fd"] < 1e-5
    assert frame.generated_count.tolist() == [4] * 5
    assert metrics["conditional_diversity_ratio"] == pytest.approx(1.0)
    swapped = labels.roll(1)
    altered, _ = common_metrics(config, z, swapped, images, reference)
    assert altered["conditional_feature_fd"] > metrics["conditional_feature_fd"] + 0.01


def test_evaluation_report_regeneration_and_both_archives(prepared, monkeypatch):
    c = prepared
    for name in c.experiments:
        run(c.for_experiment(name), torch.device("cpu"))
    result = evaluate_experiments(c, extended=True)
    assert result
    report = generate_report(c)
    assert len(report["final_quantitative_results"]) == 3
    assert "single" not in report.get("winner", "")
    root = Path(c.output)
    assert (root / "comparison/figures/paired_all_methods.png").exists()
    assert (root / "comparison/pca_coordinates.npz").exists()
    conditions = [
        np.load(p)
        for p in [
            root / "pretrained/samples/condition_labels.npy",
            root / "runs/grpo_class/evaluation/iteration_00002/samples/condition_labels.npy",
        ]
    ]
    assert np.array_equal(*conditions)
    assert np.bincount(conditions[0], minlength=10)[5:].tolist() == [4] * 5

    # Plot regeneration must not invoke inference, classifier training, or optimizer updates.
    def forbidden(*args, **kwargs):
        raise AssertionError("Regeneration invoked scientific computation")

    import distributional_rl.training.mnist as trainer

    monkeypatch.setattr(trainer, "grpo_update", forbidden)
    monkeypatch.setattr(trainer, "am_update", forbidden)
    from distributional_rl.samplers.mnist import DDPMSampler

    monkeypatch.setattr(DDPMSampler, "sample", forbidden)
    from configs import compose_recipe
    from distributional_rl.metrics.saved import score

    recipe = compose_recipe("smoke_mnist_grpo_class", [f"run.output={root}"])
    rescored = score(recipe, root / "runs/grpo_class/evaluation/iteration_00002/samples")
    assert rescored["mmd2"] == pytest.approx(next(row["mmd2"] for row in result if row["iteration"] == 2))
    generate_report(c)
    full = export_artifacts(c)
    compact = export_artifacts(c, compact=True)
    assert verify_archive(full) and verify_archive(compact)
    with ZipFile(full) as z:
        assert any(p.endswith("checkpoints/latest.pt") for p in z.namelist())
    with ZipFile(compact) as z:
        assert not any("/checkpoints/" in p for p in z.namelist())
        assert any(p.endswith("scientific_report.json") for p in z.namelist())
        assert any("/final_model/unet/" in p for p in z.namelist())


def test_kaggle_shell_cells_drive_the_installed_mnist_cli(monkeypatch):
    import subprocess

    from distributional_rl import mnist_cli as cli
    from distributional_rl.reporting import artifacts

    notebook = nbformat.read(ROOT / "notebooks/run_experiments.ipynb", as_version=4)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    setup, suite = code
    for cell in code:
        assert cell.source.startswith("%%bash\n")
        assert cell.execution_count is None and not cell.outputs
        subprocess.run(["bash", "-n"], input=cell.source.removeprefix("%%bash\n"), text=True, check=True)
    assert "branch=${BMML_BRANCH:-refactor/composed-training-recipes}" in setup.source
    assert 'git clone --branch "$branch" https://github.com/ViktorLush/bmml-rl.git' in setup.source
    assert "python -m pip install" in setup.source

    # Execute the shell's parameter expansion, then feed the real argv through the
    # CLI. Replace only the expensive stages and archive writer for this wiring test.
    capture = r"""mnist-ft() { printf '%s\0' "$@"; printf '\0'; }
"""
    output = subprocess.check_output(
        ["bash"], input=(capture + suite.source.removeprefix("%%bash\n")).encode()
    )
    calls = []

    def record_stage(stage, cfg, **options):
        assert len(cfg.experiments) == 10 and cfg.runner["resume"]
        assert cfg.data["path"].startswith("/kaggle/input/") and cfg.model["provenance_policy"] == "report"
        assert cfg.output == "/kaggle/working/results"
        calls.append(stage)

    monkeypatch.setattr(cli, "_run", record_stage)
    monkeypatch.setattr(artifacts, "export_suite", lambda cfg: record_stage("export_both", cfg))
    for raw in output.split(b"\0\0"):
        if raw:
            cli.main(raw.decode().split("\0"))
    assert calls == ["audit", "prepare", "train", "evaluate", "report", "export_both"]
