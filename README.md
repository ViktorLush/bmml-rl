# Distributional regularization in diffusion RL on MNIST

Воспроизводимый исследовательский pipeline: фиксированная смесь noisy/clean MNIST →
conditional или unconditional DDPM → GRPO → GRPO с online discriminator.
Код основан на предоставленных notebooks; экспериментальная логика и отличия
разобраны в [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

**Новых научных результатов в репозитории нет.** Сохранённые результаты исходного
notebook находятся отдельно в [reports/historical](reports/historical).
CPU-тесты и проверка предоставленных реальных входных файлов подтверждают механику,
а не эффективность regularization. Полные GPU-запуски нужно выполнить по инструкции ниже.

## Скачать ImageNet64 Wallaby с Яндекс Диска

В архиве собран весь размеченный класс **Wallaby** из ImageNet-1k (ID `104`, WNID `n01877812`). Все 1 300 обучающих и 50 валидационных изображений уже подготовлены для U-ViT и сохранены как RGB-массивы `uint8` размером 3×64×64. Архив занимает 16,3 МиБ.

Подставьте публичную ссылку на файл `wallaby_real_uint8_latest.zip` и выполните команду из корня репозитория.

```bash
bash scripts/wallaby/download_dataset.sh 'ССЫЛКА_НА_ЯНДЕКС_ДИСК' data/wallaby
```

Скрипт скачает архив и распакует его в новый каталог `data/wallaby`. Путь для загрузчика модели — `data/wallaby/data/canonical_real`. [Подготовка набора и пример чтения](scripts/wallaby/README.md)

## Четыре независимых этапа

| Этап | Команда | Основные артефакты |
|---|---|---|
| 1. Data preparation | `mnist-ft prepare` | NPZ: observed, clean, labels, corruption mask, train/test origin |
| 2. DDPM pretraining/import | `mnist-ft pretrain` | common `pretrain/pipeline`, полный resume checkpoint |
| 3. GRPO baseline | `mnist-ft rl --experiment baseline` | snapshots, optimizer/RNG state, history, final pipeline |
| 4. GRPO + discriminator | `mnist-ft rl --experiment discriminator` | те же артефакты + discriminator/optimizer |

`classifiers` — однократная общая подготовка для этапов 3–4. `evaluate` и `compare`
запускаются отдельно. Импорт Python-модулей ничего не обучает и не скачивает.
Каждый этап читает явные файловые артефакты предыдущих этапов, поэтому не требует
состояния Jupyter kernel. Внутри этапа действует собственный checkpoint/resume.

## Установка

Python 3.11–3.13; проверенные локальные среды — Python 3.11/3.13, Torch 2.8.0,
Diffusers **0.35.2**, CPU Apple Silicon. Для полной работы рекомендуется CUDA GPU.
CI выполняет CPU-тесты на Python 3.11/3.13; сам CI в этой сессии не запускался.

```bash
git clone https://github.com/ViktorLush/bmml-rl.git mnist-ft
cd mnist-ft
uv sync --frozen --extra dev --python 3.11
uv run mnist-ft --help
uv run pytest -q
```

`uv.lock` фиксирует транзитивные зависимости и hashes. Альтернатива без uv:
`python -m pip install -e '.[dev]'` (закреплены прямые зависимости; для точной среды
предпочтителен lock). CUDA wheels должны соответствовать драйверу/платформе.
Torch в существующем Kaggle runtime может замениться при установке.

## Полный запуск с нуля: conditional DDPM

Все команды выполняются из корня репозитория `mnist-ft`.
Дефолты: seed=42, σ=0.35 в `[0,1]`, ровно 80% зашумлённых источников,
1000 diffusion training timesteps, 50 pretraining epochs,
100 GRPO iterations, 50 rollout steps, 100 evaluation steps, 5000 evaluation samples.
Прямые настройки перечислены в [defaults.yaml](src/mnist_ft/defaults.yaml).

```bash
uv run mnist-ft prepare --config configs/conditional.yaml
uv run mnist-ft pretrain --config configs/conditional.yaml
uv run mnist-ft classifiers --config configs/conditional.yaml
uv run mnist-ft rl --config configs/conditional.yaml --experiment baseline
uv run mnist-ft rl --config configs/conditional.yaml --experiment discriminator
uv run mnist-ft evaluate --config configs/conditional.yaml --method all
uv run mnist-ft compare --config configs/conditional.yaml
```

При первом `prepare` torchvision скачивает оригинальный MNIST. NPZ содержит 70k
источников, но conditional pretraining по умолчанию использует только 60k train.
Зашумление создаётся один раз; validation/test используют сохранённые чистые оригиналы.
Оригинальные labels не меняются. Наблюдения зашумляются до преобразования в `[-1,1]`:
`round(255 * clip(clean/255 + Normal(0,.35), 0,1))`. Ровно 56k из 70k выбраны без
возвращения; доля в отдельных train/test может немного отличаться от 80%.

Для быстрой проверки на MNIST добавьте `--config configs/smoke.yaml` **ко всем**
командам и используйте отдельный `--set output=artifacts-smoke`.
Это маленький UNet, 1 epoch DDPM/classifiers и 2 RL iterations; научные выводы
запрещены. `configs/pilot.yaml` сохраняет полноценную сеть/scheduler, сокращая RL до
15 iterations и evaluation до 1000 изображений. Полные тесты используют синтетические
fixtures и не требуют сети или MNIST.

### Conditional-протокол

UNet получает learnable class embedding; epsilon-MSE pretraining использует исходный
label. При GRPO один label выбирается равномерно для группы и повторяется для всех
её траекторий. При evaluation labels выбираются независимо из 0–9 с фиксированным
stream и сохраняются в `condition_labels.npy`; измеряется conditioning accuracy.
Оба метода используют одинаковые labels и Gaussian streams. Сужение prior до 5–9
через `model.condition_classes` меняет эксперимент и требует отдельного output.

Бинарный classifier reward часто постоянен внутри conditional-группы, особенно
при хорошем соответствии label; тогда task advantage равен нулю. Логируются
`task_active_groups` и `combined_active_groups`. Это ограничение постановки,
а не основание незаметно менять reward или правила grouping. Для исходного
эксперимента используйте unconditional режим ниже.

## Исходный unconditional эксперимент: предоставленный checkpoint

Точный источник corruption — предоставленный NPZ, а не повторная генерация шумов.
Kaggle Dataset из notebook: `viktor7/files-for-diff`.
Ожидаемая структура и известные SHA256 записаны в
[docs/INPUTS.md](docs/INPUTS.md) и [reports/input_audit.json](reports/input_audit.json).

```bash
# Создайте configs/local-pretrained.yaml с реальными путями:
# data:
#   import_npz: /absolute/path/mnist_train_test_p0.80_sigma0.35_seed42.npz
# pretrain:
#   pretrained_path: /absolute/path/p080_sigma035_train_test_seed0/pipeline

uv run mnist-ft prepare --config configs/unconditional.yaml --config configs/local-pretrained.yaml
uv run mnist-ft pretrain --config configs/unconditional.yaml --config configs/local-pretrained.yaml
uv run mnist-ft classifiers --config configs/unconditional.yaml
uv run mnist-ft rl --config configs/unconditional.yaml --experiment baseline
uv run mnist-ft rl --config configs/unconditional.yaml --experiment discriminator
uv run mnist-ft evaluate --config configs/unconditional.yaml --method all
uv run mnist-ft compare --config configs/unconditional.yaml
```

Укажите отдельные `data.path` и `output`, если до этого запускали conditional study.
`pretrain` копирует импортированный pipeline в общий immutable starting point,
проверяет conditioning/scheduler и сохраняет provenance. Оба RL-запуска загружают
**этот же** pipeline, а не финальные веса другого RL-метода.
`configs/pretrained_kaggle.yaml` содержит исходные Kaggle paths; при другой структуре
attachment измените их. Сохранённый pipeline unconditional: импорт с conditional=true
отклоняется, class embedding не добавляется автоматически.

Исходный DDPM видел train+test union; test не был held-out на pretraining.
Classifier/discriminator/RL training не используют test источники. Воспроизведение
с этим checkpoint наследует leakage-ограничение. `configs/unconditional.yaml`
также позволяет новый pretraining с нуля на union; это новый запуск с seed=42,
а не побитовое воспроизведение исторического checkpoint (его seed=0).

## GRPO и online discriminator

Task reward: `1[argmax reward_classifier(x) >= 5]`.
Baseline использует λ=0; discriminator-ветка —
`task_reward + 0.1 * discriminator_logit`. Logit не sigmoid и не clipped.
Дискриминатор получает чистые train-изображения **всех** классов как real и свежие
генерации текущей policy как fake. Balanced BCE, warmup против base model,
затем discriminator updates **перед** rollout/reward/GRPO. Fake batch для BCE
не совпадает с GRPO rollout. Веса discriminator не обучаются на reward rollout.

Групповые advantages: population std + 1e-4, clipping ±5. GRPO использует PPO-style
clip ±0.2, clamp log-ratio ±20 и сумму Gaussian log-likelihood по 784 пикселям.
Детерминированный последний переход исключён. Нет KL/reference-policy penalty;
classifier и discriminator не передают прямые градиенты в generator.
Сохранены бюджеты и hyperparameters полной исходной RL-реализации.

Для сопоставимости автоматически проверяются SHA256 dataset, pipeline и двух
classifiers, conditioning, seed и evaluation settings. `compare` также проверяет
одинаковый GRPO budget. История discriminator-ветки включает BCE/AUC/saturation,
raw/combined rewards, activity групп и независимый task success.
Одинаковый GRPO budget не означает одинаковые wall time/число сгенерированных
изображений: discriminator требует дополнительные fake batches.

## Resume и перенос сессий

```bash
uv run mnist-ft pretrain --config configs/conditional.yaml --resume
uv run mnist-ft classifiers --config configs/conditional.yaml --resume
uv run mnist-ft rl --config configs/conditional.yaml --experiment baseline --resume
uv run mnist-ft rl --config configs/conditional.yaml --experiment discriminator --resume
```

Pretraining/classifiers возобновляются на границе epoch; RL — с последней
сохранённой завершённой iteration. Checkpoints атомарны и содержат полное состояние
optimizers, AMP, RNG и histories. `--stop-after 1` позволяет намеренно прервать после
первой epoch/iteration и проверить resume без изменения config signature.
Незавершённая единица работы будет выполнена заново. Для нового budget, lambda,
seed, conditioning или dataset выберите новый output. Нельзя продлевать run,
меняя `iterations` у существующей папки: это другой signed experiment.

```bash
uv run python scripts/export_artifacts.py artifacts /tmp/mnist-ft-artifacts.zip
```

Архив содержит `artifacts/` и SHA256 index; NPZ нужно сохранить отдельно.
После распаковки: `uv run python scripts/verify_artifacts.py artifacts`.
Переносите весь artifacts tree, сохраняя pretrained model и classifiers.
Внешний Diffusers pipeline — initialization по весам, а не полное восстановление
старого optimizer. Подробнее: [checkpoints/README.md](checkpoints/README.md).
Воспроизводимость побитово проверена на CPU в одной среде; разные GPU, CUDA,
AMP kernels и Torch versions могут давать численные различия.

## Kaggle: четыре отдельных notebooks

1. [01_data_preparation.ipynb](notebooks/01_data_preparation.ipynb)
2. [02_ddpm_pretraining.ipynb](notebooks/02_ddpm_pretraining.ipynb)
3. [03_grpo_baseline.ipynb](notebooks/03_grpo_baseline.ipynb)
4. [04_grpo_discriminator.ipynb](notebooks/04_grpo_discriminator.ipynb)

Загрузите папку репозитория как приватный Kaggle Dataset или распакуйте её ZIP в
`/kaggle/working/mnist-ft`; notebooks сами находят `src/mnist_ft` и копируют код из
read-only input в working. Для initial installation/MNIST download включите Internet.
Для этапов 2–4 включите GPU. Setup запускает установленный пакет отдельными Python
процессами; экспериментальная реализация в notebook не дублируется.

Во всех notebooks одинаково выставьте `PROFILE` и `CONDITIONAL`.
Дефолт `smoke` предназначен только для проверки. Для исторического checkpoint:
`PROFILE='full'`, `CONDITIONAL=False`, `IMPORT_NPZ` в notebook 1 и `PRETRAINED`
в notebook 2. Для conditional study: `PRETRAINED=None` и `CONDITIONAL=True`.
Сохраните output этапа как Dataset; в следующей сессии укажите `RESTORE_DATA`
и `RESTORE_ARTIFACTS` (распакованная папка `artifacts`). ZIP helper не распаковывает
архив автоматически. На этапе 4 нужны artifacts именно этапа 3, а не новая
предобученная модель или заново обученные classifiers.

## Evaluation и графики

```bash
# Финальные модели, одинаковые samples/steps/noise/labels/reference features:
uv run mnist-ft evaluate --config configs/conditional.yaml --method all
# Один сохранённый checkpoint:
uv run mnist-ft evaluate --config configs/conditional.yaml --method baseline \
  --checkpoint artifacts/baseline/checkpoints/iteration_00010.pt
# Дорого: полноценная оценка всех сохранённых snapshots:
uv run mnist-ft evaluate --config configs/conditional.yaml --method all --all-checkpoints
uv run mnist-ft compare --config configs/conditional.yaml
```

Frozen reward classifier измеряет оптимизируемый успех; independent classifier,
обученный на других источниках, определяет task success, class distributions и
128-dimensional features. Clean official test — reference. Метрики:
feature Fréchet, KID, RBF MMD, manifold precision/recall/coverage, class entropy,
effective modes, target class TV, class-conditional Fréchet и diversity,
near/exact duplicates, drift от base, classifier disagreement и border-noise proxy.
Это **не Inception FID**. KID standard error отражает разброс детерминированных
subsets, а не неопределённость между training seeds. Undefined metrics записываются
как JSON null; пустые/слишком маленькие target subsets не считаются успешным coverage.

`artifacts/comparison/` содержит fixed-budget CSV, все оценённые checkpoints,
matched-reward CSV, class distributions, paired-noise sample triplets и краткий
отчёт. Matched пары выбираются только среди полноценно оценённых snapshots:
thresholds .70/.80/.90/.95, success gap ≤.02; отсутствие пары явно отмечается.
Это ретроспективное сравнение, не unbiased checkpoint selection.
По умолчанию сравниваются финальные модели; exhaustive evaluation включается явно.

Отдельно сохраняются dataset preview, training curves, generated grids,
nearest held-out neighbors, per-sample predictions, features, conditions,
per-class metrics и calibration чистого/зашумлённого background. Border std —
диагностика, не истинный label clean/noisy. Для выводов повторите парные запуски
с несколькими seeds в отдельных output/data directories.

## Структура и проверки

```text
src/mnist_ft/       data, diffusion, pretrain, classifiers, GRPO, discriminator,
                   trainer, evaluation, metrics, plotting, config, CLI
configs/           conditional, unconditional, smoke, pilot, Kaggle overlays
notebooks/         четыре entry points
context/           неизменённые исходные notebooks и metadata pretrained checkpoint
articles/          предоставленные статьи (права остаются у правообладателей)
tests/             parity, sampler, gradients, leakage, resume, полный CPU pipeline
reports/           source audit, реальный input audit, исторические saved outputs
docs/              protocol deviations, inputs/provenance, validation status
.github/workflows/ CPU CI
```

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
# Повторить проверку реальных предоставленных входов:
uv run python scripts/audit_inputs.py --data /path/to/mnist.npz \
  --pipeline /path/to/pipeline --output reports/input_audit.json
```

Тесты сравнивают функции с AST исходного notebook, а не только с переписанной
формулой: сети, group advantages, DDPM posterior и один и тот же GRPO update.
Интеграционные тесты проходят обе conditioning-ветки, discriminator, evaluation,
provenance checks и побитовое совпадение uninterrupted/resumed weights/rewards.
Состояние проверок и границы выполненной работы: [docs/VALIDATION.md](docs/VALIDATION.md).

## GitHub

Репозиторий готов к загрузке как самостоятельный корень `mnist-ft`.
Не коммитьте `.venv`, generated data/checkpoints или новые метрики без provenance.
Локальные metadata и источники сохраняют происхождение; проверьте права на
предоставленные PDFs/notebooks перед публичным распространением.
GitHub: https://github.com/ViktorLush/bmml-rl. Код pipeline сам не публикует
данные или результаты в Kaggle/GitHub.
