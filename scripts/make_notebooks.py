"""Generate the single canonical Kaggle entry point; no notebook scientific implementation."""

from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
SETUP = """from pathlib import Path
import subprocess, sys

# Attach an unpacked repository at this path, or enable Internet for the initial clone.
repo = Path("/kaggle/working/bmml-rl")
if not (repo / "src/mnist_ft").is_dir():
    subprocess.check_call(["git", "clone", "https://github.com/ViktorLush/bmml-rl.git", str(repo)])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)])
sys.path.insert(0, str(repo / "src"))
from mnist_ft.runner import make_config, run_experiments
from mnist_ft.auxiliary import prepare_experiment_suite
from mnist_ft.evaluation import evaluate_experiments
from mnist_ft.reporting import generate_report, display_results
from mnist_ft.artifacts import export_artifacts
"""
CONFIG = """REPO_PATH = "/kaggle/working/bmml-rl"
DATASET_PATH = "/kaggle/input/your-mnist-dataset/mnist_train_test_p0.80_sigma0.35_seed42.npz"
PRETRAINED_PATH = "/kaggle/input/your-conditional-ddpm/pipeline"
OUTPUT_DIR = "/kaggle/working/results"
EXPERIMENTS = [
    "grpo_class", "grpo_disc", "grpo_class_disc_003", "grpo_class_disc_010",
    "am_class", "am_disc", "am_mmd",
]
RESUME = True
CLASSIFIER_ARTIFACTS = None  # optional canonical shared folder with classifier_manifest.json

config = make_config(REPO_PATH, DATASET_PATH, PRETRAINED_PATH, OUTPUT_DIR,
                     EXPERIMENTS, RESUME, CLASSIFIER_ARTIFACTS)
"""
cells = [
    SETUP,
    CONFIG,
    "prepare_experiment_suite(config)",
    "run_experiments(config)",
    "evaluate_experiments(config)\ngenerate_report(config)\ndisplay_results(config)",
    'complete_archive = export_artifacts(config)\nscientific_archive = export_artifacts(config, compact=True)\nprint(complete_archive, scientific_archive, sep="\\n")',
]
notebook = nb.v4.new_notebook(cells=[nb.v4.new_code_cell(cell) for cell in cells])
notebook.metadata = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
}
nb.validate(notebook)
nb.write(notebook, ROOT / "notebooks/run_experiments.ipynb")
if __name__ == "__main__":
    print("Generated one six-cell canonical notebook")
