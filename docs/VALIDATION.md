# Validation records

## Composed recipes on the project server

The installed wheel was exercised on av-ml-3 with the current MNIST audit and reporting protocol. All 37 public recipes and both test fixtures resolve to the same values as in `db5f243` after the rename. The Kaggle notebook test runs its Bash argument expansion and checks all six commands against the installed CLI.

| Check | Result |
|---|---|
| Installed wheel, Python 3.11.18 with CUDA | 132 passed, one optional comparison skipped because the external `imagenet64_rl.soc_am.pipeline` module was unavailable. |
| Installed wheel, Python 3.13.14 on CPU | 130 passed, three skipped. The two additional tests require CUDA and passed in the Python 3.11 run. |
| MNIST console commands | On a synthetic CPU fixture, `bmml-train`, `bmml-evaluate` and `bmml-metrics` ran consecutively. A GRPO worker completed two iterations and four updates. All 24 distribution metrics computed on saved samples agreed with the online evaluation (absolute tolerance 1e-8, relative tolerance 1e-9). |
| MNIST resume from v0.2 | GRPO-class and AM-MMD resumed from iteration 1 to 2. Each matched the original continuation on all 65 policy tensors, AdamW state, per-sample rewards and non-timing logs. Exported safetensors matched byte for byte. |
| MNIST resume after the recipe rename | The new wheel resumed GRPO-MMD and AM-MMD checkpoints from `db5f243` at iteration 1. Both matched uninterrupted controls at iteration 2 on all 65 policy tensors, AdamW state, individual rewards and exported safetensors. Rescoring a previous GRPO-class run reproduced all 24 distribution metrics. |
| Wallaby training and evaluation | U-ViT-M/4, DINOv2 and EVA-02 on NVIDIA L40, using the official weights and the named 1000/300 split. One iteration with four rollouts, 100 diffusion steps and eight sampled training times performed one AM update and two GRPO updates. |
| Wallaby saved samples | Both mixed class + MMD recipes reproduced the online metrics during paired re-evaluation and offline scoring. Class probabilities, MMD², Gaussian feature KL and nearest-neighbour distances agreed within an absolute or relative tolerance of 1e-6. |
| U-ViT weight migration | On two inputs, forward outputs and input gradients matched the authors’ model bit for bit with gradient checkpointing enabled and disabled. |

An exploratory Wallaby GRPO run with four diffusion steps and two PPO epochs hit the log-ratio stability guard. The 100-step recipe completed both updates.

The server runs cover the training and evaluation interfaces. A convergence comparison requires the full 500-iteration protocol. A hosted Kaggle session is still unverified.

## Historical MNIST v0.2 validation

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

### Covered in v0.2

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

### Source/input inspection in v0.2

Read-only audit inspected the real conditional checkpoint and original NPZ:
`reports/source_audit.json`. It records model/data hashes, ten embeddings, parameter
count, allowed/internal/test source counts and class distributions. The known source
is recognized as union-pretrained. No newly measured reward/FID/RL result is implied.

The original test suites are retained in the archive; applicable numerical tests
were adapted to the single canonical implementation. Legacy data-generation,
unconditional/online-D and categorical objectives are no longer active test targets.
