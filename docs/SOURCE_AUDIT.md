# Source audit and consolidation

Audit date: 2026-12-11. Starting branch HEAD: `cda7dd5`; scientific base:
`b1fcb0bfb685a65ece66840046bafdfb374c1c80`. Fetch confirmed that the only later
change was one checkpoint-README line; the AM source bytes are unchanged.
Machine-readable source/checkpoint/split audit: `reports/source_audit.json`.

## Findings and disposition

| Area inspected | Finding | Canonical resolution |
|---|---|---|
| `src/mnist_ft` first package | Separate earlier algorithm/data/feature protocols; binary 5–9 reward was unsuitable for requested-class comparisons | Provenance archive `archive/legacy_grpo`; replaced by one AM-source package |
| AM Python + notebook | Full duplicated notebook-sized implementation; Colab/Drive/download paths, legacy `clean8`/multi-seed options | Original bytes archived; scientific helpers migrated to ordinary package modules |
| Dataset loaders | AM clean-mask holdout included official-test sources; old package allowed clean originals of all train images | Mandatory `source_is_test`, allowed clean-train permission mask, official test references, saved IDs/counts |
| Classifiers/features | Different CNN/feature dimensions and claims of source-disjoint versus same-source training | Exact DigitNet32/noise-feature AM implementation; same allowed sources, seeds 101/307, train-only normalization |
| D | Online pixel CNN in first package; frozen but pooled/unconditional feature MLP in AM | One shared frozen projection MLP against condition-matched pretrained negatives |
| MMD/Gaussian rewards | Pooled target/current statistics and calibration per original reward/run | Strict per-condition target/current buffers; fixed shared per-component calibration |
| GRPO | Old package had many minibatch optimizer updates; AM grouped cycling conditions together | AM accumulated transition objective/reference KL; two updates; homogeneous groups and balanced five-iteration schedule |
| AM | Lean adjoints/regression already implemented and numerically tested | Preserved; gradients flow through frozen reference/feature/reward networks to images; one update |
| Samplers | Leading vs linspace grids and trainable vs frozen terminal operation differed | Exact AM stochastic equations/linspace and frozen t=0 reference decoder for every method |
| Evaluation | Different encoders, holdouts, pooled/predicted-class metrics; generated-dependent RBF bandwidth in first package | Same 36-d independent-weight encoder, official test, fixed AM kernels, requested-class macro discrepancies |
| Checkpoints | Incompatible schemas/caches across implementations; buffers and input compatibility incomplete across systems | One schema, shared fingerprints, statistics/calibration, counters/histories, recovery and completed skipping |
| Parallelism | Threaded/single-GPU notebook launch paths | Independent masked CUDA subprocesses, one per GPU, locks and unique paths |
| Historical results | Executed original notebook outputs; separate AM research notebook, no new canonical results | Kept under `reports/historical` / `archive`; never used to populate new metrics |
| Pretraining script/checkpoint | `f919bbf` source trains 70k union with conditional labels; optional Accelerate dependencies outside suite lock | Exact script archived; original local weights retained but untracked. Known source model/data hashes and train+test exposure recorded |
| Plotting | Several partial, incompatible notebook plotting suites | Numeric-artifact-driven package figures/report with PNG/PDF/SVG outputs |
| Dependencies/docs/tests | Different notebook installation snippets, outdated stage instructions and two active test imports | One pyproject/lock/CLI/notebook; valid numerical tests adapted; incompatible legacy tests retained in archive |

## Preserved numerical core

`DDPMSampler`, `normal_log_prob`, `transition_kl`, `batch_means`, DigitNet,
`noise_features`, Gaussian helpers, AM kernels and optimizer objectives originate
from the archived AM source. Tests compare sampler outputs and both GRPO/AM policy
updates directly with that source, not only rewritten expected formulas. Group label
validation and diagnostics were added; no change was made to the lean-adjoint
indexing/dynamics or accumulated loss. Profiling caps physical batches at actual
work size and restores model/RNG state; the mathematical effective batch is unchanged.

## Known source model exposure

The locally supplied conditional checkpoint matches the model hash recorded in
`src/distributional_rl/runtime/known_reference.json`, associated with `f919bbf` and dataset SHA256
`6e78e2eb...8b96`. That pretraining script explicitly consumes all 70,000 observed
sources. The canonical preparation recognizes these exact weights and reports
**train+test pretraining exposure**, even if external metadata is absent. It never
claims official-test independence from that DDPM. Other sources require their own
metadata/declaration and default to unknown exposure.

No new dataset generation, DDPM/classifier scientific training or RL experiment was
run locally. Input inspection was read-only; tests train tiny synthetic fixtures.
User presentation content, including the unrelated untracked presentation folder,
was excluded from this refactor.
