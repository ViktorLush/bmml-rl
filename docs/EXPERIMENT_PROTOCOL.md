# Canonical experimental protocol

Scientific base: `mnist_distributional_rl.py` at commit
`b1fcb0bfb685a65ece66840046bafdfb374c1c80`, preserved verbatim in `archive/am_poc/`.
The following commit `cda7dd5` changes only the checkpoint README. This protocol
supersedes the original online-discriminator pipeline and earlier task variants.

## Shared components

| Component | Fixed protocol |
|---|---|
| Experimental randomness | seed **0**; no multi-seed sweep |
| Auxiliary streams | split 2026; classifiers 101/307; D 119; sampling profile 662; policy profile 771 |
| Pretrained streams | statistics 71001; calibration 71002; D training negatives 71003; D validation negatives 71004 |
| Per-iteration streams | `SeedSequence([0,100000+i])` statistics, `[0,200000+i]` rollout, `[0,300000+i]` optimizer selection |
| Evaluation and visualization | seed 81023; the same full initial/transition arrays and requested conditions |
| Source | one conditional, ten-embedding MNIST DDPM checkpoint, never retrained by the suite |
| Data | saved 80% Gaussian-corrupted (sigma .35 in [0,1]) / 20% clean mixture |
| Permission boundary | `(~is_corrupted) & (~source_is_test)`; internal stratified train/validation .8/.2 |
| Classifiers | DigitNet 1→32→64 conv/SiLU/AvgPool, 32-d embedding, 10-way head; same allowed sources, different initialization weights |
| Classifier optimization | 12 epochs, effective batch 256, AdamW lr .001, wd .0001, CE, clip norm 1; clean only |
| Features | 32 DigitNet coordinates + exact AM border mean, border squared mean, horizontal/vertical squared differences |
| Normalization | center and sample std fitted only on allowed training images; std floor .05; separate reward/evaluation maps |
| Frozen D | conditional projection MLP 36→64 SiLU→1 + 10×64 embedding; one shared checkpoint |
| D fitting | 400 AdamW updates; lr .001, wd .001, clip 1; 256 real + 256 fake, identical condition vectors |
| D negative distribution | **pretrained**, independent 2048-image pool; no online/current-policy D updates |
| Targets | clean training images of requested class, restricted to classes 5–9 |
| Calibration | fixed per-component population std, floor .001, on the same 128 pretrained generations before RL |
| Statistics | **512 total**, not per class; balanced 103/103/102/102/102; refresh before iterations 1,6,11,... |
| Kernel | equal mixture of Gaussian RBF bandwidths .5/1/2, squared distance divided by feature dimension; never fitted on test |
| Gaussian moment model | population covariance (1/N), ridge .05 |
| Sampler | AM implementation, 100 rounded linspace timesteps, epsilon/fixed_small, clipped x0, float32 |
| Terminal operation | fixed source UNet at t=0; frozen parameters, differentiable w.r.t. state |
| Reference regularization | .1; Gaussian transition KL summed over pixels and averaged over selected pairs |
| Iterations | 500, rollout 64, lr 1e-5, AdamW wd 0, gradient norm clip 1 |
| Evaluation | official clean MNIST test, 512 generations (103/103/102/102/102), every 20 iterations plus 0/final |
| Checkpoints | atomic full state every 5 iterations; policy snapshots and final export |
| Hardware | two independent CUDA T4 workers, no DDP, one experiment per visible GPU |

A small `smoke.yaml` changes budgets for synthetic CPU tests only. It is explicitly
marked in reports/figures and cannot be interpreted as a scientific run. The
canonical scientific pipeline has no MPS or Mac-specific training mode and no AMP:
float32 follows the supplied AM implementation, replacing the older AMP protocol.

## Data, labels and official test

`source_is_test` is mandatory. Clean originals of corrupted **training** images are
never used to train classifiers/D, fit normalization, calibrate rewards, or build
reward target features. Both classifiers recognize all ten digits and share the
same training source IDs; their weights are independently initialized, **their
training datasets are not independent**. No noise augmentation is introduced.

Official test sources are evaluation-only. Their clean originals are permitted for
references, nearest neighbors, diversity and classification diagnostics; observed
test images support the clean/noisy shift report. Internal clean-training validation
is used for preparation diagnostics; final classifier epoch and final D update are
fixed, not selected by test accuracy. The noise proxy threshold is fitted from
internal clean validation and noisy training **observations**, not test originals.
All real source IDs and per-class counts are saved.

Before fitting, a read-only audit checks official source identities against pinned
IDX pixel/label digests. Correct counts and `source_is_test` flags alone do not
certify the sources. Explicit split-local indices support reordered archives;
otherwise canonical within-partition order must match the pinned official data.
Original observations and corruption masks are not rewritten.

Pretraining is a separate exposure question. The known f919bbf model hash proves
that the supplied historical source belongs to the train+test study. Its report
states **DATA LEAKAGE**: test is excluded from auxiliary fitting and RL, but not
from the source DDPM's training. Unknown/unbound provenance stays unverified;
`backbone.pretraining_exposure` is a declaration, not proof. Only artifact-bound model,
scheduler, official train payload and source-index evidence can yield
`verified_train_only`. The default reporting policy allows the requested automatic
suite with the actual limitation displayed. `require_train_only` refuses either
contaminated or unverified inputs before auxiliary training. See KAGGLE_RUNBOOK.md
for the evidence fields and policy choice. The suite does not pretrain DDPM or
prepare new MNIST data to conceal a source checkpoint's exposure.

Every shared artifact is hash-bound to the same source/data/configuration. Frozen D
signatures include the source model, classifier, normalization and negative pool.
Generated calibration/statistics caches also carry the source model hash; calibration
records source lineage. Changing the generator cannot reuse the old D/calibration.

## Objectives and calibration

Requested-class reward is `log_softmax(C(x))[c]`. Classification success is
`argmax C(x) == c`, never `argmax >= 5`.

For each component, fixed calibration sigma is estimated before RL:

`R(x,c) = alpha * r_C(x,c)/sigma_C + lambda * r_dist(x,c)/sigma_dist`.

There is no subsequent combined-reward normalization. GRPO alone applies its
algorithm-specific group-relative advantage normalization. AM differentiates this
same calibrated terminal reward w.r.t. the image through frozen auxiliary networks.
Frozen parameters do not imply `no_grad` w.r.t. input. GRPO reward evaluation is
explicitly detached. D-only has alpha=0 and does not include classifier log-probability
in its objective; its feature encoder is still the frozen reward DigitNet.

* **Frozen D:** approximately `log q_E(z|c) - log p_ref,E(z|c)`. Labels for fakes are
  requested generator conditions; real labels match that exact vector. Finite D
  is not an exact density-ratio oracle. Its score is not a current-policy ratio.
* **Conditional MMD:** `2 E_qc k(z,y) - 2 E_pbuffer,c k(z,z')`. Buffers/references
  are indexed by requested class, never by predictions. Buffers are lagged and
  fixed during an update. Evaluation uses the AM unbiased U-statistic; it can be
  negative at finite sample size, which is not clipped into a fabricated zero.
* **Conditional Gaussian feature KL:** each class has a ridge Gaussian fitted to
  its moments. The negative first variation is `log N_q,c(z)-log N_p,c(z)` up to a
  condition-only constant. This is the first variation of the ridge-regularized
  **Gaussian moment functional**, not exact image-space KL. Tests check zero-mass
  weight perturbations and analytic image/feature gradients.
* Categorical KL remains archived: the old pooled form lacks the required strict
  requested-condition interpretation and is not an active configurable reward.

Frozen D reward plus reference **path/transition** KL is not automatically exact
reverse-KL minimization to real images. An equivalence would require an exact ratio,
matching endpoint KL, appropriate coefficients and treatment of calibration and
feature compression. These conditions are not assumed here.

## Intentionally different components

| Factor | GRPO | Lean Adjoint Matching |
|---|---|---|
| Gradient estimator | clipped Gaussian transition likelihood ratio | regression to full frozen-reference lean adjoints |
| Normalization | within single-condition groups, population std threshold 1e-6 | differentiable calibrated terminal reward; no group/rank normalization |
| Rollout | same 64 requested conditions | same 64 requested conditions |
| Training times | 8 selected from 99 stochastic actions | 8 selected, after full 99-step adjoint propagation |
| Optimizer updates per iteration | **2** (one accumulated effective batch per PPO epoch) | **1** |
| Clip ratio | .1 | not applicable |
| Reference mechanism | analytic transition KL in loss, coefficient .1 | reference control/terminal scaling, coefficient .1 |
| Cost | logged forward/backward calls, physical microbatches and wall time | includes additional full VJP propagation cost |

Each group has 16 identical conditions. Four groups cycle through five labels:
iteration 1 uses 5/6/7/8; iteration 2 uses 9/5/6/7; and so on. Every five iterations
give every class four groups. AM uses the same schedule. Physical microbatch
profiling restores weights and RNG and does not change the effective batch size.

These methods do **not** necessarily optimize exactly the same population
functional: group normalization, clipping, finite timesteps and the discrete AM
adaptation matter. Equal iterations are not equal updates, network evaluations or
GPU-hours. SFT is an optional additional baseline with its own epsilon-regression
update on the same permitted clean target sources; it is not silently enabled.

## Evaluation and compute units

Both reward and independent-weight evaluation classifiers are frozen. Main success
is independent conditioning accuracy. Main discrepancies/diversity are per-requested-
class metrics and uniform five-class macro averages in the shared **36-dimensional
evaluation feature space**. Feature FD is not standard Inception FID. Generated
samples are never filtered/grouped by their predicted class to hide errors.

The same immutable official-test reference features, dimension-normalized kernels,
normalization and deterministic reference subsampling are used for every model.
The unbiased MMD reference subsampling seed 20261204 is retained from AM. KID and
PRDC are additional diagnostics; KID subset errors are not across-seed confidence
intervals. Background fraction is a training-calibrated **proxy**. Exact duplicates
refer to identical float32 pixels; an additional uint8-quantized diagnostic is saved.

* `policy/reference_forward_calls`: top-level UNet invocations, including separately
  recorded profiling/sampling phases; each physical microbatch is one call.
* `policy/reference_image_evaluations`: image/time pairs processed by these forwards.
* `policy_backward_calls`: accumulated policy-loss backward invocations during
  optimization. `reference_backward_calls`: terminal/transition VJP invocations for AM.
  Profiling backward work is not included in these training counters.
* `selected_transitions`: actual image/action pairs in the effective loss batch.
* `optimizer_updates`: real `optimizer.step()` calls; 1000 GRPO versus 500 AM for
  500 iterations. No attempt is made to force equality by changing algorithms.
* Iteration phase durations separate rollout, statistics refresh, update and
  adjoints. Active run wall time includes profiling/evaluation/export; GPU-hours
  are this measured single-worker CUDA duration / 3600. Shared preparation is
  reported separately. CPU smoke GPU-hours/memory are null, not invented zeros.

Final models are always the fixed final iteration. All evaluated checkpoints are
reported. Optional matched-task pairs are descriptive generated-accuracy comparisons,
not model selection by official-test discrepancies. No winner, population-distance
claim or between-seed significance interval is generated automatically.

## Symmetric default matrix and operational recovery

The default suite has ten runs: GRPO and AM each use classifier, frozen D,
classifier+.03D, classifier+.1D, and conditional MMD. The two combined AM IDs are
`am_class_disc_003` and `am_class_disc_010`; `grpo_mmd` is now mandatory. Pretrained
baseline is evaluated once. SFT, Gaussian feature KL, classifier+MMD/Gaussian KL
and the older `am_class_disc` .1D ID remain opt-in. The scientific settings above
are unchanged; the matrix expansion adds the previously missing symmetric comparisons.

Independent masked worker processes have separate configuration dictionaries,
locks and output directories. OOM retries only reduce physical microbatches;
they do not change samples, timesteps, iterations, calibration or update counts.
Profiling can fall back to physical batches below four and restores weights/RNG.
Runtime/GPU bitwise identity has not been demonstrated by synthetic CPU tests.

Atomic latest and previous full resume states contain policy/optimizer/RNG/buffers,
counters and histories. Recovery replays from a committed iteration; no half update
is saved under the previous iteration number. Unreadable latest files are preserved
and restored from previous state. Failed jobs do not stop the remaining queue jobs
by default. Reports distinguish complete, failed and absent runs and omit incomplete
final values; valid checkpoint curves and partial artifacts are retained.

Measured worker-process time and failed-attempt time are available separately from
successful training counters. Lost in-process forwards from a failed attempt are
not reconstructed as measured network counts. Full and compact export are attempted
independently, compact first. Live disk guards reserve 1 GiB and never prune scientific
checkpoints automatically. No claim is made that ten jobs necessarily fit a Kaggle
session/quota; measured ETA and persisted partial state support continuation.
