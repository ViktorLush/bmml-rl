"""Generate the Kaggle notebook that runs the installed MNIST command line."""

from pathlib import Path

import nbformat as nb


SETUP = """%%bash
set -euo pipefail

repo=/kaggle/working/bmml-rl
branch=${BMML_BRANCH:-refactor/composed-training-recipes}
if [[ -d "$repo/.git" ]]; then
    git -C "$repo" switch "$branch"
else
    git clone --branch "$branch" https://github.com/ViktorLush/bmml-rl.git "$repo"
fi
git -C "$repo" rev-parse HEAD
python -m pip install --no-cache-dir -q -e "$repo"
"""

SUITE = """%%bash
set -euo pipefail

# Set these paths to the two attached Kaggle Inputs and the writable results directory.
dataset=/kaggle/input/your-mnist-dataset/mnist_train_test_p0.80_sigma0.35_seed42.npz
checkpoint=/kaggle/input/your-conditional-ddpm/pipeline
output=/kaggle/working/results
recipe=train_midtrain_mnist_grpo_class

args=(-cn "$recipe" --all
      --set "data.path=$dataset" --set "backbone.pretrained_path=$checkpoint"
      --set "run.output=$output")
# To require verified official-train-only pretraining evidence:
# args+=(--set backbone.provenance_policy=require_train_only)
# For a subset, uncomment and edit the run IDs:
# args+=(--set 'run.experiments=[grpo_mmd,am_mmd]')
# To reuse the classifiers from a previous preparation:
# args+=(--set 'classifier.artifacts=/kaggle/input/previous-results/shared')

mnist-ft audit "${args[@]}"
mnist-ft prepare "${args[@]}"
mnist-ft train "${args[@]}" --resume
mnist-ft evaluate "${args[@]}"
mnist-ft report "${args[@]}"
mnist-ft export "${args[@]}" --both
"""


def main():
    cells = [
        nb.v4.new_markdown_cell(
            "# Conditional MNIST on Kaggle\n\n"
            "Select GPU T4 × 2, enable Internet for installation, and attach the MNIST NPZ and conditional "
            "Diffusers checkpoint. Edit their paths in the last cell and run all cells. The recipe selects "
            "ten runs and checks the input provenance before fitting.",
            id="kaggle-inputs",
        ),
        nb.v4.new_code_cell(SETUP.rstrip(), id="clone-install"),
        nb.v4.new_code_cell(SUITE.rstrip(), id="run-suite"),
    ]
    notebook = nb.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    nb.validate(notebook)
    nb.write(notebook, Path(__file__).resolve().parents[1] / "notebooks/run_experiments.ipynb")


if __name__ == "__main__":
    main()
