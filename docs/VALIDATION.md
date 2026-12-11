# MNIST v0.2 validation record

Validation is engineering verification on synthetic CPU fixtures, not a new MNIST
scientific result. Actual counts/durations and environment are recorded in
`reports/validation.json` and pytest XML. Full scientific training was not run locally.
CUDA, Tesla T4 performance, Kaggle execution and cross-GPU bitwise identity remain
unverified without that hardware/runtime.

Final local runs after integrating concurrent remote updates: **34 passed** on
Python 3.11.15 and **34 passed** on Python 3.13.14 (32 MNIST tests plus two
ImageNet64 head utility tests), with no failures or skips. Each emitted 15 dependency warnings
(deprecations and a macOS physical-core-count fallback in joblib). Ruff lint,
format checking, compilation and offline wheel build also passed. The wheel was
inspected for its packaged YAML registry and reference metadata.

## Covered

* Strict schema/registry and fixed single experimental seed/target conditions.
* Originally clean train permissions; official-test exclusion and stable split IDs.
* Requested-class log probability, fixed component calibration, zero-lambda and
  D-only objectives, differentiable AM image inputs and detached GRPO values.
* Shared frozen auxiliary weights; exact class-matched real/fake conditions.
* Conditional MMD/Gaussian buffers; fixed-ridge first variation and analytic gradients.
* Native Gaussian DDPM transitions, likelihood ratios, microbatch-invariant random
  inputs and frozen reference decoder with input gradients.
* Canonical sampler and GRPO/AM policy update numerical parity against the archived
  source at `b1fcb0b`.
* Correct single-condition groups and balanced exposure every five iterations.
* Actual two GRPO vs one AM optimizer step per iteration; policy-only updates.
* Exact uninterrupted/resumed GRPO and AM weights/rewards on CPU, failure recovery,
  immutable shared inputs, incompatible configurations and completed-run skipping.
* Independent result directories, unique two-device queue assignment and mocked
  parallel worker concurrency/environment isolation (not real CUDA execution).
* Synthetic smoke execution for the seven mandatory runs and seven optional
  reward/optimizer combinations, including SFT and Gaussian objectives.
* Official-test metric grouping by requested conditions, paired evaluation inputs,
  full/compact ZIP checksums, and plot-only regeneration with sampler/optimizers
  replaced by failing stubs to prove they are not invoked.
* Exactly one six-cell active notebook, nbformat validation, compilation/imports,
  Ruff lint/format and Python compilation.

## Source/input inspection

Read-only audit inspected the real conditional checkpoint and original NPZ:
`reports/source_audit.json`. It records model/data hashes, ten embeddings, parameter
count, allowed/internal/test source counts and class distributions. The known source
is recognized as union-pretrained. No newly measured reward/FID/RL result is implied.

The original test suites are retained in the archive; applicable numerical tests
were adapted to the single canonical implementation. Legacy data-generation,
unconditional/online-D and categorical objectives are no longer active test targets.
