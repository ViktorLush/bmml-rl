# GRPO with the MMD reference on the pretrained model (ImageNet64, wallaby)

Two runs of `train_imagenet_grpo_class_mmd_base` on ImageNet64, class wallaby (104), from the official
U-ViT-M/4 checkpoint, seed 0, one A100 card per run.

The reward is the class term (log-probability of the requested class under EVA-02-Large, weight 1.0) plus
the MMD term with its reference on 1000 generations of the pretrained model, with weight 0.5 in one arm
and 0.05 in the other. The KL to the frozen base model stays in the loss of both arms
(`reference_strength` 0.1). The calibration scales are 2.688 for the class term and 0.00575 for the MMD
term. The arm with weight 0.5 has the raw strength of a weight 5 on the MMD to data of
`train_imagenet_grpo_class_mmd` (its scale is 0.0575), the arm with weight 0.05 has the raw strength of
that recipe with its weight 0.5.

Both runs were stopped before the planned 1000 iterations: weight 0.5 at iteration 155, weight 0.05 at
iteration 105. Iteration 0 in every file is the pretrained model, the same evaluation for both arms.

## Files

| File | Content |
|---|---|
| `evaluations.csv` | One row per evaluation of both arms |
| `history_weight0.5.csv` | Training log per iteration, arm with weight 0.5 |
| `history_weight0.05.csv` | Training log per iteration, arm with weight 0.05 |
| `coauthors_snapshot.csv` | Evaluations of the GRPO recipes with the rewards to data (class, MMD, discriminator, Gaussian KL and their combinations) and the SFT control, one seed, used as the comparison |
| `figures/` | The graphs listed below |

Every evaluation is 512 samples, 100 sampler steps, seed 81023, taken every 20 iterations.

Columns of `evaluations.csv`:

- `target_class_rate`: share of the samples that the evaluator (EVA-02-Large) names wallaby
- `mmd2_unbiased`: squared MMD to the 300 holdout images in unit DINOv2 CLS features
- `gaussian_feature_kl`: KL between the Gaussian models of the generated features and of the holdout features
- `feature_variance_trace`: trace of the feature covariance of the samples
- `nearest_train_feature_distance`, `nearest_holdout_feature_distance`: mean distance from a sample to the nearest training or holdout image in features
- `fd_dino_train512`, `fd_dino_holdout300`: Frechet distance on the raw DINOv2 CLS token to 512 real training images and to the 300 holdout images. For the arm with weight 0.05 they are computed up to iteration 20 only.

Columns of the history files: `reward_mean` and `reward_std` are the mean and the standard deviation of
the combined reward over the 64 rollout samples of the iteration, `transition_kl` is the KL to the base
model on one selected transition summed over the coordinates, the rest are the optimizer statistics and
the timings of the iteration.

Figures:

- `class_rate.png`, `mmd2_holdout.png`, `gkl.png`, `feature_variance.png`, `fd_holdout.png`, `fd_train.png`:
  both arms next to two recipes of the snapshot, class with MMD to data and class only
- `mmd2_holdout_all_arms.png`: both arms next to every recipe of the snapshot
- `reward_weight0.5.png`, `reward_weight0.05.png`: combined reward per iteration, the mean of the 64
  samples and the mean over 10 iterations
