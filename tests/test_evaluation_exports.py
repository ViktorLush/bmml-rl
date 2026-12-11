from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pytest
import torch
import nbformat
from mnist_ft.trainer import run
from mnist_ft.evaluation import evaluate_experiments, common_metrics
from mnist_ft.reporting import generate_report
from mnist_ft.artifacts import export_artifacts, verify_archive

ROOT = Path(__file__).resolve().parents[1]


def test_scientific_figure_export_formats(config, tmp_path):
    from mnist_ft.plotting import grid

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

    import mnist_ft.trainer as trainer

    monkeypatch.setattr(trainer, "grpo_update", forbidden)
    monkeypatch.setattr(trainer, "am_update", forbidden)
    from mnist_ft.diffusion import DDPMSampler

    monkeypatch.setattr(DDPMSampler, "sample", forbidden)
    from configs import compose_recipe
    from distributional_rl.saved_metrics import score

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


def test_one_minimal_notebook_and_importable_entrypoints():
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 1
    n = nbformat.read(notebooks[0], as_version=4)
    nbformat.validate(n)
    assert len(n.cells) == 6 and all(cell.cell_type == "code" for cell in n.cells)
    for cell in n.cells:
        compile(cell.source, str(notebooks[0]), "exec")
        assert cell.execution_count is None and not cell.outputs
        assert "class DigitNet" not in cell.source and "def grpo_update" not in cell.source
        assert "google.colab" not in cell.source and "clean8" not in cell.source
    from mnist_ft.runner import make_config, run_experiments
    from mnist_ft.auxiliary import prepare_experiment_suite
    from mnist_ft.evaluation import evaluate_experiments
    from mnist_ft.reporting import display_results

    assert all(
        callable(f)
        for f in [
            make_config,
            run_experiments,
            prepare_experiment_suite,
            evaluate_experiments,
            display_results,
        ]
    )
