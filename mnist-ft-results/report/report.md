# Conditional MNIST: GRPO / lean Adjoint Matching

**Artifact-bound train-only pretraining provenance verified; official test is evaluation-only.**

## Experimental configuration

Seed 0; target classes 5–9; identical shared artifacts and frozen-reference terminal decoder.

## Input data and pretrained provenance

Dataset SHA256: `6e78e2eb72e592059f3325ea1e41471d0e902ad92185a3f24d0b009b55228b96`. Pretraining exposure: `train_only`.

## Run completion status

| experiment | status |
| --- | --- |
| grpo_class | complete |
| grpo_disc | complete |
| grpo_class_disc_003 | complete |
| grpo_class_disc_010 | complete |
| grpo_mmd | complete |
| am_class | complete |
| am_disc | complete |
| am_class_disc_003 | complete |
| am_class_disc_010 | complete |
| am_mmd | complete |

## Final quantitative results

| method | evaluation_conditioning_accuracy | feature_fd | conditional_feature_fd | conditional_mmd2 | conditional_diversity_ratio | feature_near_duplicate_fraction | noisy_background_fraction | wall_clock_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | 0.95898 | 19.84 | 20.417 | 0.28895 | 0.90516 | 0 | 0.80664 | — |
| grpo_class | 0.99805 | 4.1579 | 6.2002 | 0.096289 | 0.7278 | 0.0039062 | 0.0058594 | 3608.6 |
| grpo_disc | 0.87109 | 8.2206 | 11.919 | 0.16728 | 0.89716 | 0 | 0.0058594 | 3588.2 |
| grpo_class_disc_003 | 0.99805 | 5.3317 | 7.7315 | 0.12022 | 0.74342 | 0.0078125 | 0.019531 | 3622.7 |
| grpo_class_disc_010 | 0.99219 | 6.6375 | 9.4959 | 0.1499 | 0.75759 | 0 | 0.0039062 | 3582.9 |
| grpo_mmd | 0.95117 | 0.91268 | 1.5234 | 0.0084227 | 0.96868 | 0 | 0.027344 | 5965.6 |
| am_class | 0.99023 | 17.174 | 17.898 | 0.24759 | 0.88497 | 0 | 0.75391 | 7149.3 |
| am_disc | 0.97656 | 2.2943 | 4.1751 | 0.058335 | 0.90617 | 0 | 0.0078125 | 7253.5 |
| am_class_disc_003 | 0.99414 | 16.07 | 16.78 | 0.2275 | 0.89615 | 0 | 0.73047 | 7182.9 |
| am_class_disc_010 | 0.99414 | 10.962 | 11.777 | 0.12656 | 0.96553 | 0 | 0.54102 | 7248.3 |
| am_mmd | 0.97656 | 4.7124 | 5.2977 | 0.032356 | 1.0463 | 0 | 0.27344 | 9482.5 |

## Per-class results

See per_class_metrics.csv and requested-condition heatmaps.

## Distribution alignment

36-dimensional train-normalized independent DigitNet+noise features; requested-class macro metrics

## Diversity

Within requested classes, not pooled between-class variance

## Noise analysis

Background energy threshold calibrated on internal training sources; proxy only

## Discriminator diagnostics

One frozen conditional target/pretrained feature-space discriminator. No RL discriminator training loss.

## Lambda comparison

Differences at the fixed final budget are saved in scientific_report.json; no superiority or statistical-significance claim is inferred.

## Computational cost

See compute_summary.csv. GRPO makes two updates per iteration; AM makes one. Measured preparation/profiling/evaluation costs are recorded separately.

## Limitations

- One experimental seed (0); no between-seed confidence intervals.
- 512 generated samples (about 102/class): finite-sample discrepancy estimates may be variable.
- Frozen D approximates q_E(z|c)/p_ref,E(z|c), not q/p_current and not exact image density ratios.
- Fixed calibration and reference trajectory KL prevent an automatic claim of exact endpoint reverse-KL minimization.
- GRPO group normalization/clipping and discretized lean AM need not optimize identical population functionals.
- Equal iterations are not equal optimizer updates, network evaluations, wall time or GPU-hours.
- Classifiers share clean training sources; their initializations and weights differ. Clean-only training can shift on noisy generations.
- Official test is excluded from all auxiliary fitting/calibration and is not used for choosing checkpoints.
- If pretraining exposure is train+test, official test is independent of fine-tuning but not of the pretrained DDPM.
- Pretraining exposure is train_only.
- CUDA/runtime measurements are recorded per actual run; no extrapolated benchmark is presented as measured.
