# Pipeline change log

## Composed training recipes

MNIST and the ImageNet64 Wallaby protocol now select the dataset, backbone, method and objective under `src/configs`. Both tasks use the same implementations of GRPO and lean Adjoint Matching. The root commands are `train.py`, `inference.py` and `calc_metrics.py`. [Usage and migration](../README.md)

## Automatic supplied-input Kaggle suite

* Expanded defaults to ten symmetric GRPO/AM runs, including both combined AM lambdas and GRPO-MMD.
* Added a read-only conditioning/scheduler/source identity/hash audit and evidence-based provenance verdicts; YAML declarations cannot certify train-only exposure.
* Preserved the two supplied inputs unchanged; no data preparation or DDPM pretraining stage in the main notebook.
* Bound D, generated caches and calibration to source-model lineage.
* Added independent configuration copies, mapped CUDA device locks, bounded OOM retries, previous-state recovery and per-worker failure continuation.
* Added disk planning/live guards, partial run reporting and independent compact/full ZIP export.
* Scientific architectures, seeds, rewards, calibration, sampler, learning rates and update/evaluation budgets remain unchanged.

## MNIST v0.2 consolidation

### Removed from active execution

* Duplicate notebook/Colab implementations and old four-stage entry notebooks.
* Legacy online pixel discriminator, binary “any digit >=5” conditional objective,
  pooled categorical KL, 22-step GRPO update budget, AMP and multi-seed options.
* Main-experiment dataset creation/DDPM pretraining, Drive mounting/downloading,
  hardcoded machine paths and `clean8` exploratory cells.

Historical source, tests/configs and results are preserved in `archive/`,
`reports/historical` and Git history (`5742616`, `3dedab4`, `b1fcb0b`). Locally existing
conditional weights remain on disk and in Git history, but are no longer tracked
by the active branch. The current pipeline reads supplied Kaggle Inputs.

### Consolidated

* One Python package, strict common YAML and YAML-backed registry.
* One sampler/terminal decoder, DigitNet architecture, noise representation and
  immutable preparation shared by both algorithms and all reward coefficients.
* One training lifecycle, checkpoint/log format, evaluation, plots and two-process runner.
* One six-cell `notebooks/run_experiments.ipynb`.

### Corrected

* Originally clean **training** sources only, official-test origin required.
* Official MNIST test replaces the former clean-subset holdout for evaluation.
* Same-source, different-initialization classifiers are described accurately.
* Single-condition GRPO groups and five-iteration balanced class exposure; AM uses
  identical rollout conditions.
* MMD and ridge Gaussian moment KL statistics/rewards are per requested condition.
* D becomes conditional in the 64-d hidden space, with matched real/fake conditions.
* Calibration is per component, fixed on shared pretrained samples; combined reward
  receives no hidden rescaling. D-only excludes classifier log probability.
* Evaluation conditions, not predictions, define class discrepancies and diversity.
* Normalization, bandwidths, calibration and proxy thresholds never fit official test.
* Exact pixel duplicates distinguished from uint8-quantized duplicates.

## Newly implemented

* Projection feature discriminator trained once against the pretrained distribution.
* Symmetric GRPO/AM reward configurations and explicit classifier+distribution weights.
* Immutable shared checksums, portable reference export and verified inference entry point.
* Independent masked CUDA workers, locks, resume/recovery and completed-run skipping.
* Per-iteration CSV/JSONL/text logs, statistics-buffer resume and measured cost counters.
* Common evaluation, regenerated PNG/PDF/SVG figures, bounded scientific report,
  full/compact checksum-indexed ZIPs and synthetic integration tests.

## Concurrent repository updates

Remote commits `c169655`, `f52b2e0` and `18ed7d2` arrived during the refactor.
Their ImageNet64/DINO head and Wallaby preparation/download utilities are retained
outside the MNIST suite. Merge integration added two missing encoder imports,
removed a duplicate test import and applied Ruff formatting; it does not change
the MNIST scientific implementation or use that head as its discriminator.

## Decisions affecting comparability

The new seed/data/feature/discriminator/sampler protocol defines a **new study**.
Historical numbers are not merged into its comparisons. GRPO and AM preserve their
source-specific estimators (two vs one optimizer update per iteration); equal wall
or network compute is not asserted. See `EXPERIMENT_PROTOCOL.md` for the density-ratio,
calibration, path-KL and finite-sample limitations.
