# MNIST v0.2 validation record

Validation is engineering verification on synthetic CPU fixtures, not a new MNIST
scientific result. Actual counts/durations and environment are recorded in
`reports/validation.json` and pytest XML. Full scientific training was not run locally.
CUDA, Tesla T4 performance, Kaggle execution and cross-GPU bitwise identity remain
unverified without that hardware/runtime.

Final local runs after integrating concurrent remote updates: **80 passed, 1 skipped**
on both Python 3.11.15 and Python 3.13.14, with no failures. The optional ImageNet64
SOCSampler comparison skips because external `imagenet64_rl` is unavailable; the
MNIST suite does not depend on it. Each emitted 65 warnings (dependency deprecations,
a macOS core-count fallback, and the preserved ImageNet64 plotting code). Ruff lint,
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
* Synthetic smoke execution for the ten symmetric mandatory runs and six optional
  reward/optimizer combinations, including SFT and Gaussian objectives.
* Official-test metric grouping by requested conditions, paired evaluation inputs,
  full/compact ZIP checksums, and plot-only regeneration with sampler/optimizers
  replaced by failing stubs to prove they are not invoked.
* One six-cell active MNIST notebook; both active MNIST/ImageNet64 notebooks pass nbformat validation. Compilation/imports,
  Ruff lint/format and Python compilation.
* Official source-pixel/label identity checks, unknown versus known-test-exposed
  provenance, strict train-only refusal, component/source hashes and conditioning probe.
* Actual CPU worker subprocess roundtrip, isolated configuration dictionaries,
  bounded mocked OOM retries below batch four, parent CUDA mask mapping, and
  continuation after worker/launcher failure.
* Missing/unreadable latest checkpoint recovery from previous complete state,
  partial reports, live disk checks and independent ZIP attempts.

Simultaneous Python-version runs exposed an unnecessary global CPU-fixture lock;
CPU locks now belong to their output directories. Global physical CUDA locks are
preserved. The ImageNet64 additions from concurrent team commits remain separate;
only their test formatting was changed during integration.

## Source/input inspection

Read-only audit inspected the real conditional checkpoint and original NPZ:
`reports/source_audit.json`. It records model/data hashes, ten embeddings, parameter
count, allowed/internal/test source counts and class distributions. The known source
is recognized as union-pretrained. No newly measured reward/FID/RL result is implied.

The original test suites are retained in the archive; applicable numerical tests
were adapted to the single canonical implementation. Legacy data-generation,
unconditional/online-D and categorical objectives are no longer active test targets.
