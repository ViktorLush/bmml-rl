"""Regenerate the four thin Kaggle entry points (no embedded experimental implementation)."""

from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
SETUP = """from pathlib import Path
import os, shutil, subprocess, sys

# Attach a ZIP of this repository as a Kaggle Dataset and unpack it to working,
# or attach an unpacked repository Dataset. No GitHub URL is assumed.
candidates = [Path.cwd(), Path.cwd()/"mnist-ft", Path("/kaggle/working/mnist-ft")]
if Path("/kaggle/input").exists():
    candidates += [p.parent for p in Path("/kaggle/input").rglob("pyproject.toml")
                   if (p.parent/"src/mnist_ft").is_dir()]
REPO = next((p for p in candidates if (p/"src/mnist_ft").is_dir()), None)
if REPO is None:
    raise FileNotFoundError("Attach/unpack the mnist-ft repository first; see README Kaggle section")
if str(REPO).startswith("/kaggle/input"):
    working_repo = Path("/kaggle/working/mnist-ft")
    shutil.copytree(REPO, working_repo, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".venv", ".git", "artifacts", "__pycache__"))
    REPO = working_repo
os.chdir(REPO)
# Exact versions from pyproject. Enable Internet for initial dependency/MNIST download.
# If replacing an already imported Torch, restart the kernel and Run All.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", "."])
os.environ["MPLCONFIGDIR"] = "/kaggle/working/.matplotlib"
"""
CONFIG = """# Set these identically in all four notebooks.
# smoke: mechanical check with a small network; pilot/full: original network.
PROFILE = "smoke"                  # smoke | pilot | full
CONDITIONAL = True                 # False for the supplied historical checkpoint
OUTPUT = Path("/kaggle/working/artifacts")
DATA = Path("/kaggle/working/data/mnist.npz")

# Optional previous session artifacts (unpacked artifacts folder attached as a Dataset).
# Reuses the SAME pretrained model, classifiers and signatures; writes only to working.
RESTORE_ARTIFACTS = None             # e.g. /kaggle/input/my-stage3-output/artifacts
RESTORE_DATA = None                  # path to the SAME mnist.npz from stage 1
if RESTORE_ARTIFACTS and not OUTPUT.exists():
    shutil.copytree(RESTORE_ARTIFACTS, OUTPUT)
if RESTORE_DATA and not DATA.exists():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RESTORE_DATA, DATA)

configs = ["configs/conditional.yaml" if CONDITIONAL else "configs/unconditional.yaml", "configs/kaggle.yaml"]
if PROFILE in ("smoke", "pilot"):
    configs.append(f"configs/{PROFILE}.yaml")
elif PROFILE != "full":
    raise ValueError(PROFILE)
common_args = [arg for path in configs for arg in ("--config", path)]
common_args += ["--set", f"output={OUTPUT}", "--set", f"data.path={DATA}"]

def run(stage, *args):
    subprocess.check_call([sys.executable, "-m", "mnist_ft", stage, *common_args, *map(str, args)])
"""
EXPORT = """# Preserve both the data from stage 1 and artifacts across Kaggle sessions.
# The NPZ is not included in the artifacts archive.
archive = Path(f"/kaggle/working/mnist-ft-stage{STAGE}-artifacts.zip")
if OUTPUT.exists() and not archive.exists():
    subprocess.check_call([sys.executable, "scripts/export_artifacts.py", str(OUTPUT), str(archive)])
print("Download:", DATA, "and", archive if archive.exists() else "the stage-1 NPZ/preview")
"""
stages = [
    (
        1,
        "data_preparation",
        "Data preparation",
        """Create one fixed 80% Gaussian-corrupted / 20% clean MNIST mixture. Clean originals,
labels, corruption mask and official train/test origin remain in the NPZ. Downloading
MNIST requires Internet; importing the supplied NPZ does not. Reuse this exact file
in all subsequent stages. Stage 1 does not depend on a model.""",
        """# For exact historical corruption use the authoritative supplied NPZ:
IMPORT_NPZ = None  # /kaggle/input/datasets/viktor7/files-for-diff/mnist_ddpm_1aurent/mnist_train_test_p0.80_sigma0.35_seed42.npz
run("prepare", *(["--set", f"data.import_npz={IMPORT_NPZ}"] if IMPORT_NPZ else []))
from IPython.display import display, Image
display(Image(filename=str(DATA.with_suffix(".png"))))""",
    ),
    (
        2,
        "ddpm_pretraining",
        "DDPM pretraining / import",
        """Train a conditional DDPM from scratch, or import a matching Diffusers pipeline.
For the supplied historical model set CONDITIONAL=False and PROFILE=full in **all**
notebooks, then provide PRETRAINED below. Imported unconditional weights cannot be
converted to conditional weights automatically. For a fast test of imported weights,
use PROFILE=pilot (scientific architecture and scheduler, shorter RL budget).
Resume training at the last committed epoch with --resume. Import is idempotent.""",
        """PRETRAINED = None  # path ending in /pipeline; None trains from scratch
extra = ["--set", f"pretrain.pretrained_path={PRETRAINED}"] if PRETRAINED else []
run("pretrain", "--resume", *extra)
print((OUTPUT/"pretrain/COMPLETED.json").read_text())""",
    ),
    (
        3,
        "grpo_baseline",
        "Shared classifiers and GRPO baseline",
        """Train the two source-disjoint classifiers once. Reuse them without retraining for
stage 4. Reward classifier: binary reward 1[argmax >= 5]. Independent classifier:
monitoring and evaluation only. Both RL methods start from pretrain/pipeline.
Keep PROFILE, CONDITIONAL, all settings and the data file unchanged across stages.
Smoke classifiers are deliberately unsuitable for scientific conclusions.""",
        """run("classifiers", "--resume")
run("rl", "--experiment", "baseline", "--resume")
run("evaluate", "--method", "pretrained")
run("evaluate", "--method", "baseline")
from IPython.display import display, Image
display(Image(filename=str(OUTPUT/"evaluation/baseline/generated_grid.png")))""",
    ),
    (
        4,
        "grpo_discriminator",
        "GRPO + online discriminator and comparison",
        """Restore the complete artifacts directory from stage 3, including the original
pretrain/pipeline and both classifiers. The discriminator uses balanced clean MNIST
training sources and separate fresh current-policy fakes. It is warmed up against the
base generator, updated before GRPO rollouts, and contributes raw logit reward with
lambda=0.1. Gradients reach the generator only through GRPO. Comparison rejects
incompatible models, classifiers, data, RL budgets or evaluation settings.""",
        """run("rl", "--experiment", "discriminator", "--resume")
run("evaluate", "--method", "all")
run("compare")
from IPython.display import display, Image
display(Image(filename=str(OUTPUT/"comparison/comparison.png")))
display(Image(filename=str(OUTPUT/"comparison/paired_samples.png")))
print((OUTPUT/"comparison/report.md").read_text())""",
    ),
]
for number, slug, title, description, body in stages:
    notebook = nb.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"isGpuEnabled": number != 1, "isInternetEnabled": True},
    }
    notebook.cells = [
        nb.v4.new_markdown_cell(
            f"# Stage {number}: {title}\n\n{description}\n\n"
            "Implementation lives in `src/mnist_ft`; this notebook only runs the stage. "
            "See README and docs/DEVIATIONS.md before interpreting results."
        ),
        nb.v4.new_code_cell(SETUP),
        nb.v4.new_code_cell(CONFIG),
        nb.v4.new_code_cell(f"STAGE = {number}\n" + body),
        nb.v4.new_code_cell(EXPORT),
    ]
    nb.validate(notebook)
    nb.write(notebook, ROOT / f"notebooks/{number:02d}_{slug}.ipynb")

if __name__ == "__main__":
    print("Generated four validated Kaggle notebooks")
