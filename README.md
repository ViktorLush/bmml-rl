# Conditional MNIST distributional RL: GRPO and lean Adjoint Matching

One canonical research pipeline for comparing optimizers and class-conditional
rewards with the same pretrained DDPM, data permissions, classifiers, feature maps,
frozen discriminator, sampler and evaluation. Scientific basis:
[`b1fcb0b`](https://github.com/ViktorLush/bmml-rl/commit/b1fcb0bfb685a65ece66840046bafdfb374c1c80).
The earlier implementations are provenance-only under [archive](archive/README.md).

**No new scientific training results are committed.** Local verification uses tiny
synthetic fixtures; CUDA/Kaggle performance has not been measured in this environment.
Historical notebook outputs remain separately marked in [reports/historical](reports/historical).

## Main experimental matrix

| Reward | GRPO ID | AM ID |
|---|---|---|
| Classifier | grpo_class | am_class |
| Frozen conditional D | grpo_disc | am_disc |
| Classifier + .03 D | grpo_class_disc_003 | am_class_disc_003 |
| Classifier + .1 D | grpo_class_disc_010 | am_class_disc_010 |
| Conditional MMD | grpo_mmd | am_mmd |

All ten run by default, plus the shared pretrained baseline. Optional explicit
configurations support SFT, Gaussian feature KL, classifier+MMD/Gaussian KL and
`am_class_disc` (the historical .1D ID). They are not enabled automatically.
All IDs are YAML entries under [configs/experiments](configs/experiments).
Resolved GRPO-C+D and AM-MMD examples, with placeholder Kaggle paths:
[reports/configuration_examples.json](reports/configuration_examples.json).

Defaults: seed **0**, split seed 2026, targets **5–9**, 500 iterations, rollout 64,
100 linspace DDPM steps, float32, frozen source terminal decoder, reference strength
.1, lr 1e-5, wd 0, clip norm 1. GRPO uses 4 single-condition groups ×16, 8 training
times, 2 PPO epochs, ratio clip .1: **2 optimizer updates/iteration**. AM propagates
all lean adjoints, trains on 8 times and performs **1 update/iteration**. Evaluation:
512 images every 20 iterations; checkpoint every 5.

Full protocol, equations, comparability and compute definitions:
[docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Kaggle: Run All

Full instructions, provenance policy, monitoring, partial exports and cross-session
resume: [docs/KAGGLE_RUNBOOK.md](docs/KAGGLE_RUNBOOK.md).

1. Select **GPU T4 × 2**. Enable Internet for the initial clone/dependency installation.
2. Attach the prepared MNIST NPZ and **conditional** Diffusers checkpoint as Kaggle Inputs.
   No dataset generation or DDPM pretraining occurs in the suite.
3. Open [notebooks/run_experiments.ipynb](notebooks/run_experiments.ipynb).
4. In its configuration cell set only repository/data/checkpoint/output paths,
   selected experiment IDs and `RESUME`. Optionally provide a canonical classifier
   artifacts folder. Other scientific settings come from YAML.
5. Run All: one-time preparation → two independent workers → common evaluation →
   tables/figures/report → full and compact archives.

Expected input layout:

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

`PRETRAINED_PATH` points to `conditional_pipeline`, not its parent or weight file.
Ten real class embeddings are required; unconditional checkpoints are rejected.
A fixed-input forward probe checks that conditioning changes predictions. Masks,
shapes, scheduler and source identities are checked; original mask/observations are
preserved. Production source pixels/labels must match pinned official MNIST payloads.

**The known supplied historical DDPM used train+test and has data leakage.** The
suite labels this before fitting and in reports. Unknown provenance stays unverified;
a YAML declaration is not proof. Default `model.provenance_policy: report` runs the
requested comparisons with that explicit limitation. `require_train_only` refuses
unverified/test-exposed sources before auxiliary fitting. Existing weights cannot
be made leakage-free by changing evaluation code. No dataset/DDPM training stage
is added to the notebook.

Auxiliary fitting uses **only** `~is_corrupted & ~source_is_test`, with an internal
stratified validation split. Both DigitNets train on the same allowed clean train
sources, with different fixed initializations (101/307); D uses seed 119. Test is
not used for auxiliary fitting, normalization, reward/kernel calibration or best-
checkpoint selection. Original clean versions of corrupted train sources are not
silently used. Classifiers remain clean-only; their noise-domain shift is reported.

`CLASSIFIER_ARTIFACTS`, if provided, must be a canonical `shared` folder containing
`classifier_manifest.json`, `reward_classifier.pt`, `evaluation_classifier.pt`.
Their dataset/split hashes and training signatures must match. Unverifiable old
classifiers trained on different sources are refused. Otherwise both classifiers
are trained once, before any worker starts. The frozen projection D is also trained
once against pretrained negatives and shared across all runs/lambdas.

## Installation and CLI

```bash
git clone https://github.com/ViktorLush/bmml-rl.git
cd bmml-rl
uv sync --frozen --extra dev --python 3.11
uv run mnist-ft --help
```

The package supports Python 3.11–3.13; `uv.lock` pins dependencies. Kaggle setup
uses an editable install with pinned direct dependencies. Only CUDA is a scientific
training target. CPU is restricted to the explicitly marked synthetic smoke profile;
there is no MPS branch or multi-seed sweep.

Create `inputs.yaml` with actual paths, outside the immutable shared artifacts:

```yaml
data:
  path: /kaggle/input/my-mnist/mnist.npz
model:
  pretrained_path: /kaggle/input/my-conditional-model/pipeline
  provenance_policy: report      # require_train_only to refuse unverified/test-exposed sources
output: /kaggle/working/results
```

```bash
# Audit the two inputs without training:
uv run mnist-ft audit --config inputs.yaml --all
# Prepare once and evaluate the pretrained model:
uv run mnist-ft prepare --config configs/common.yaml --config configs/kaggle.yaml --config inputs.yaml --all
# One selected experiment:
uv run mnist-ft train --config inputs.yaml --config configs/experiments/am_mmd.yaml --resume
# The ten symmetric default experiments on two CUDA workers:
uv run mnist-ft train --config inputs.yaml --all --resume
# Evaluation-only, without training or rebuilding shared artifacts:
uv run mnist-ft evaluate --config inputs.yaml --all
# Optional full evaluation of every saved snapshot:
uv run mnist-ft evaluate --config inputs.yaml --all --extended
# Regenerate figures/report from numeric artifacts:
uv run mnist-ft report --config inputs.yaml --all
uv run mnist-ft export --config inputs.yaml --all
uv run mnist-ft export --config inputs.yaml --all --compact
```

For a custom subset use the Python `make_config(..., experiments=[...])` API used
in the notebook. The CLI without `--all` runs only `--experiment` or the experiment
selected by its overlay. Selection/order does not change shared preparation or RNG.

## Resume and process isolation

Two queue coordinators launch **separate Python processes**, each with one assigned
`CUDA_VISIBLE_DEVICES`. One GPU runs one experiment at a time; no DDP. Global GPU
locks, suite locks and run locks prevent concurrent conflicting launches. Shared
artifacts are prepared under one lock and then checksum-verified, read-only inputs.

`RESUME=True` restores the latest committed iteration, optimizer, RNG, calibration,
current per-class statistics buffers, counters and histories. A partial iteration
is replayed. Logs beyond the committed state are reconciled; stale later evaluation
artifacts are retained under recovery before replay. Completed signed runs are
skipped. Atomic latest and previous resume states allow rollback after a damaged
latest checkpoint. Failed workers leave partial results and do not stop the remaining
queue jobs; the notebook proceeds to report/export with explicit run status. OOM
retries reduce physical microbatches only. Space is checked before writes and ZIPs.
A different reward, lambda, source, classifier or scientific configuration
requires a fresh output directory. Moving the whole results folder is supported;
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
include a SHA256 index; `mnist_ft.artifacts.verify_archive(path)` checks it. The
notebook attempts compact then full independently, keeping successful archives and
all original results if one export fails. Raw NPZ
is not bundled. Generated results and weights are ignored by Git.

For plot regeneration after moving an archive without original Kaggle Inputs,
reuse its resolved configuration and override `data.path=null` and
`model.pretrained_path=null`; verified shared copies contain the necessary numeric
artifacts and reference weights. No official-test fitting is performed during plotting.

## Validation and limitations

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
```

Tests use small synthetic fixtures. They cover clean-source permissions, requested
conditions, matching D batches, fixed calibration, first variations/input gradients,
source numerical parity, frozen terminal decoding, microbatch invariance, algorithm
update counts, GRPO/AM resume, failed-run recovery, completed skipping, isolation,
metric/ZIP export, plot-only regeneration and the six-cell notebook. See
[docs/VALIDATION.md](docs/VALIDATION.md) and [reports/validation.json](reports/validation.json).
CUDA/T4 execution, cross-GPU bitwise identity and full scientific runs are not
claimed from CPU tests. A union-trained or undocumented source limits pretraining
independence. Frozen feature ratios and discrete AM/path-KL regularization do not
establish exact image-space reverse-KL minimization. Equal iterations do not imply
equal updates or compute.

Architecture and audit: [docs/SOURCE_AUDIT.md](docs/SOURCE_AUDIT.md).
Changes and comparability decisions: [docs/CHANGELOG.md](docs/CHANGELOG.md).

## Скачать ImageNet64 Wallaby с Яндекс Диска

These separately maintained ImageNet64 utilities are outside the MNIST protocol.

В архиве собран весь размеченный класс **Wallaby** из ImageNet-1k (ID `104`, WNID `n01877812`). Все 1 300 обучающих и 50 валидационных изображений уже подготовлены для U-ViT и сохранены как RGB-массивы `uint8` размером 3×64×64. Архив занимает 16,3 МиБ.

Для скачивания выполните команду из корня репозитория.

```bash
bash scripts/wallaby/download_dataset.sh 'https://disk.360.yandex.ru/d/tY1PhWLMMdQhEw' data/wallaby
```

Скрипт скачает архив и распакует его в новый каталог `data/wallaby`. Путь для загрузчика модели — `data/wallaby/data/canonical_real`. [Подготовка набора и пример чтения](scripts/wallaby/README.md)

## Скачать генератор U-ViT для ImageNet64

В экспериментах с Wallaby исходной моделью служит предобученный U-ViT-M/4 для 1 000 классов ImageNet. Чекпойнт `imagenet64_uvit_mid.pth` весит 499,6 МиБ. [Веса авторов модели](https://drive.google.com/file/d/1igVgRY7-A0ZV3XqdNcMGOnIGOxKr9azv/view)

Для скачивания с Яндекс Диска выполните команду из корня репозитория.

```bash
bash scripts/download_uvit.sh 'https://disk.360.yandex.ru/d/knwHzZKayJulxQ'
```

Скрипт сохранит `state_dict` в `assets/imagenet64_uvit_mid.pth`. Для генерации валлаби на сервере используйте условие класса `104`. [Архитектура U-ViT из эксперимента](https://github.com/baofff/U-ViT/blob/ce551708dc9cde9818d2af7d84dfadfeb7bd9034/libs/uvit.py)
