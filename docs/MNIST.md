# MNIST suite

## Inputs

```text
mnist.npz
  clean, observed                  uint8 [70000,28,28]
  labels                           integer [70000], values 0–9
  is_corrupted, source_is_test      binary [70000]
  metadata_json                    corruption_fraction=.8, corruption_sigma=.35
conditional_pipeline/
  unet/config.json
  unet/diffusion_pytorch_model.safetensors
  scheduler/scheduler_config.json
```

`backbone.pretrained_path` points to `conditional_pipeline`, not its parent or weight file.
Ten real class embeddings are required; unconditional checkpoints are rejected
without adding random embeddings. Supplied source metadata/checksums are checked
when present. Pretraining exposure is saved as known train-only/train+test or
unknown; union-trained sources retain the official-test pretraining limitation.

Auxiliary fitting uses **only** `~is_corrupted & ~source_is_test`, with an internal
stratified validation split. Both DigitNets train on the same allowed clean train
sources, with different fixed initializations (101/307); D uses seed 119. Test is
not used for auxiliary fitting, normalization, reward/kernel calibration or best-
checkpoint selection. Original clean versions of corrupted train sources are not
silently used. Classifiers remain clean-only; their noise-domain shift is reported.

`classifier.artifacts`, if provided, must be a canonical `shared` folder containing
`classifier_manifest.json`, `reward_classifier.pt`, `evaluation_classifier.pt`.
Their dataset/split hashes and training signatures must match. Unverifiable old
classifiers trained on different sources are refused. Otherwise both classifiers
are trained once, before any worker starts. The frozen projection D is also trained
once against pretrained negatives and shared across all runs/lambdas.

## Reuse prepared classifiers

`train_midtrain_mnist_prepared_classifiers_am_mmd` uses the classifiers from an earlier preparation with matching dataset, split and training settings. The default source is `results/shared`. For a preparation produced by the example in the main README, pass `classifier.artifacts=results/mnist/shared` with the same `data.path` and `backbone.pretrained_path`. The reuse recipe writes its own run to `results/imported_classifiers`.

## Resume and process isolation

For the two-device suite, two queue coordinators launch **separate Python processes**, each with one assigned
`CUDA_VISIBLE_DEVICES`. One GPU runs one experiment at a time; no DDP. Global GPU
locks, suite locks and run locks prevent concurrent conflicting launches. Shared
artifacts are prepared under one lock and then checksum-verified, read-only inputs.

`RESUME=True` restores the latest committed iteration, optimizer, RNG, calibration,
current per-class statistics buffers, counters and histories. A partial iteration
is replayed. Logs beyond the committed state are reconciled; stale later evaluation
artifacts are retained under recovery before replay. Completed signed runs are
skipped. A different reward, lambda, source, classifier or scientific configuration
requires a fresh output directory. Canonical v0.2 shared bundles and interrupted checkpoints can also be reused when the numerical protocol matches. The `mnist-ft` CLI accepts their flat snapshots via `--config path/to/resolved_config.yaml`. Moving the whole results folder is supported;
input locations do not enter scientific hashes.

`final_model` exports UNet weights and the sampler/reference manifest. Use
`mnist_ft.diffusion.infer_export(final_model, reference_path, labels, seed, ...)`.
A standard `DDPMPipeline` inference call would change the terminal decoder protocol
and must not be used for these exports.

## Outputs, evaluation and figures

```text
results/
  shared/       splits, input/source manifests, source copy, two classifiers,
                frozen D, feature normalization, calibration, target/statistics
                features, official-test references, auxiliary reports, environment
  pretrained/   metrics, per-class results, sample arrays, predictions, figures
  runs/<id>/    config, manifest, status, logs, checkpoints, samples index,
                evaluation/iteration_NNNNN, figures, final_model
  comparison/   final/checkpoint/per-class metrics, matched-task/compute CSVs,
                scientific_report.json, report.md, figures and PCA coordinates
  artifact_manifest.json
```

Metrics include both conditional accuracies/probabilities/log probabilities,
confusion/disagreement, MNIST feature FD, conditional macro FD/MMD²/Gaussian moment
KL, pixel MMD², KID/PRDC, within-condition diversity/variance, duplicates and
train-calibrated noise proxies. Generated groups use **requested** conditions,
never only successful predictions. Normalization uses allowed train data; kernels
are fixed. Feature FD is **not Inception FID**. With 512 samples there are only
102–103 generated images per class; finite-sample metrics are descriptive.

Every evaluation saves full float32 image arrays, requested/predicted labels,
features, rewards, nearest within-condition official-test images and RNG manifest.
Paired displays use the same initial/transition randomness and no cherry-picking.
Figures cover auxiliary models, reward/optimizer/reference-KL curves, distribution,
diversity/noise evolution, per-class heatmaps, confusion, a shared **train-fitted**
PCA, paired grids, trade-offs, lambda comparison and measured compute costs.
They regenerate from CSV/NPY without training or sampler calls and export 300-dpi
PNG plus PDF/SVG. Missing checkpoints are not interpolated into invented results.

CSV/JSONL/text logs are written every iteration. Compute counters define physical
UNet calls, image/time evaluations, training backward/VJP calls, real optimizer
updates and measured times; shared auxiliary preparation is separate. ETA uses
observed iteration, refresh and evaluation durations. Frozen D has no fictitious
RL training loss. Reports state its target/pretrained feature-ratio interpretation,
calibration/path-KL limitations and the single-seed scope without automatic winners.

Full export: `mnist_distributional_rl_complete.zip`, including resume states.
Compact: `mnist_distributional_rl_scientific.zip`, without optimizer/checkpoint and
recovery files, retaining final models, metrics, samples, logs and figures. Both
include a SHA256 index; `mnist_ft.artifacts.verify_archive(path)` checks it. Raw NPZ
is not bundled. Generated results and weights are ignored by Git.

For plot regeneration after moving an archive without original Kaggle Inputs,
select its recipe and set `data.path=null` and
`backbone.pretrained_path=null`; verified shared copies contain the necessary numeric
artifacts and reference weights. No official-test fitting is performed during plotting.
