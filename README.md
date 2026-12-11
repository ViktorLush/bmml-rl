# Distributional RL для диффузионных моделей

Дообучение генератора с помощью GRPO или lean Adjoint Matching (AM). В обоих методах можно оптимизировать распределительную награду самостоятельно или добавить её к классовой награде с весом λ. Каждый эксперимент сравнивает дообученную модель с исходной при одинаковых условиях генерации.

| Задача | Генератор | Распределение, к которому приближаем генерации | Признаки и оценка |
|---|---|---|---|
| MNIST, цифры 5–9 | Условный DDPM из Diffusers | Неповреждённые изображения запрошенной цифры из обучающей части наблюдаемой смеси | DigitNet и четыре признака шума. Сравнение на официальном тесте |
| ImageNet64, Wallaby | Условный U-ViT-M/4, класс 104 | Обработанные RGB-изображения валлаби 64×64. Из 1300 train фиксированные 1000 идут в обучение, 300 отложены | DINOv2 ViT-B/14, EVA-02 Base для классовой награды, EVA-02 Large для оценки на отложенной части |

В GRPO значение награды задаёт преимущество генерации относительно остальных в группе. В AM используется градиент той же цели по конечному изображению. В рецептах `*_mmd` единственной наградой служит первая вариация MMD. В `*_class_mmd` к классовой награде добавляется калиброванная MMD-компонента. Коэффициент `objective.distribution_weight` управляет её вкладом, а `reference_strength` задаёт отдельную привязку политики к исходному генератору. Доступны также замороженный дискриминатор (`disc`), гауссова KL в признаках (`gkl`) и контроль SFT. [Формулы и протокол MNIST](docs/EXPERIMENT_PROTOCOL.md)

## Установка и выбор рецепта

На сервере проекта клонируйте репозиторий и установите зависимости. Поддерживаются Python 3.11–3.13 и CUDA. Просмотр конфигурации обходится без загрузки моделей.

```bash
git clone https://github.com/ViktorLush/bmml-rl.git
cd bmml-rl
uv sync --frozen --extra dev --python 3.11
uv run python train.py --list
uv run python train.py -cn train_midtrain_mnist_am_mmd --print-config
```

| Пример рецепта | Эксперимент |
|---|---|
| `train_midtrain_mnist_am_mmd` | AM с условной MMD |
| `train_midtrain_mnist_grpo_class_disc_003` | GRPO с классовой наградой и дискриминатором, λ = 0.03 |
| `train_midtrain_imagenet_grpo_mmd` | GRPO с MMD в единичных признаках DINOv2 |
| `train_midtrain_imagenet_am_class_mmd` | AM с классовой наградой EVA-02 и MMD, λ = 0.5 |

## MNIST

Нужны подготовленный `mnist.npz` и каталог условного DDPM с `unet/` и `scheduler/`. Укажите их фактические пути. `train.py` подготовит общие классификаторы и статистики, затем запустит выбранное дообучение. `inference.py` использует сохранённые артефакты и тот же рецепт.

```bash
uv run python train.py -cn train_midtrain_mnist_am_mmd \
  data.path=/datasets/mnist.npz backbone.pretrained_path=/models/mnist/pipeline \
  'hardware.devices=[0]' run.output=results/mnist

uv run python inference.py -cn train_midtrain_mnist_am_mmd \
  data.path=/datasets/mnist.npz backbone.pretrained_path=/models/mnist/pipeline \
  'hardware.devices=[0]' run.output=results/mnist
```

Для параллельной серии на двух GPU предусмотрен `mnist-ft` с этапами `prepare`, `train`, `evaluate`, `report` и `export`. Порядок семи экспериментов задаёт `run.experiments`. Kaggle-ноутбук запускает всю серию, строит графики и экспортирует результаты. Известный исходный DDPM при предобучении видел train и test. [Kaggle-ноутбук](notebooks/run_experiments.ipynb) · [Формат NPZ, чекпойнты и артефакты](docs/MNIST.md)

## ImageNet64

Данные и веса U-ViT доступны по опубликованным ссылкам. Выполните команды из корня репозитория. Датасет содержит 1300 train и 50 официальных val. Обучение и оценка рецептов используют именованное разбиение 1000/300 внутри train. Веса U-ViT получены на ImageNet, включая исходную обучающую выборку. [Подготовка Wallaby](scripts/wallaby/README.md)

```bash
bash scripts/wallaby/download_dataset.sh 'https://disk.360.yandex.ru/d/tY1PhWLMMdQhEw' data/wallaby
bash scripts/download_uvit.sh 'https://disk.360.yandex.ru/d/knwHzZKayJulxQ'
git clone https://github.com/facebookresearch/dinov2.git assets/dinov2
git -C assets/dinov2 checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o assets/dinov2_vitb14_pretrain.pth
```

Классификаторы EVA-02 загружаются через `timm` при первом запуске. Для дискриминаторной награды используется голова из `checkpoints/discriminator_dino_r1_step_1000.pt`. Если данные и веса уже на сервере, задайте `data.path`, `backbone.checkpoint`, `features.dinov2_repo` и `features.dinov2_weights` в командной строке. [Исходный U-ViT](https://github.com/baofff/U-ViT/tree/ce551708dc9cde9818d2af7d84dfadfeb7bd9034) · [Веса генератора](https://drive.google.com/file/d/1igVgRY7-A0ZV3XqdNcMGOnIGOxKr9azv/view) · [DINOv2](https://github.com/facebookresearch/dinov2)

```bash
uv run python train.py -cn train_midtrain_imagenet_am_class_mmd
uv run python inference.py -cn train_midtrain_imagenet_am_class_mmd
```

У этого рецепта метрики исходной и дообученной моделей лежат в `results/imagenet/am_class_mmd/am_class_mmd_seed0/summary.json`. Повторная оценка сохраняет обе выборки в `results/imagenet/am_class_mmd/evaluation/am_class_mmd_seed0/`.

## Метрики сохранённых генераций

`calc_metrics.py` возвращает JSON. Для MNIST передайте каталог `samples` и корень с проверенными признаками эталонной выборки. Для Wallaby передайте экспортированный тензор изображений в диапазоне [−1, 1]. Команда извлечёт признаки DINOv2, применит оценочный классификатор и сравнит результат с отложенной частью, без запуска диффузионного сэмплера.

```bash
uv run python calc_metrics.py -cn train_midtrain_mnist_am_mmd \
  --samples results/mnist/pretrained/samples run.output=results/mnist 'hardware.devices=[0]'

uv run python calc_metrics.py -cn train_midtrain_imagenet_am_class_mmd \
  --samples results/imagenet/am_class_mmd/am_class_mmd_seed0/eval_00500_samples.pt
```

## Как устроены конфиги

Корневой YAML содержит только `defaults:`. Он выбирает компоненты датасета, backbone, метода и цели. Общие дочерние файлы задают параметры, которые должны меняться вместе. Для независимого набора значений создайте отдельный дочерний YAML и выберите его в рецепте. Для флагов используйте `True` и `False`. Каждый поддерживаемый вариант должен иметь запускаемый entry-конфиг. Если величины связаны по замыслу, запишите обе и укажите связь в комментарии. Для вычисляемых значений доступна арифметика OmegaConf, например `${arithmetic:'(12 + 4) // 2'}`. [Рецепты](src/configs) · [Пример выбора компонентов](src/configs/train_midtrain_imagenet_am_class_mmd.yaml)

| Каталог | Содержимое |
|---|---|
| `src/configs/` | Hydra-рецепты и параметры компонентов |
| `src/distributional_rl/` | Общие переходы DDPM, GRPO, lean AM, SFT и команды запуска |
| `src/mnist_ft/` | Условный DDPM, сетка времени, выборки по запрошенной цифре, награды и оценка MNIST |
| `src/imagenet_ft/` | Загрузчик Wallaby, U-ViT, сетка VP, замороженные сети, награды и оценка ImageNet64 |
| `scripts/`, `notebooks/` | Подготовка данных, скачивание весов и запуск экспериментов |
| `tests/` | Сборка конфигов, численные проверки, восстановление и экспорт |
| `archive/`, `reports/historical/` | Исходные реализации и результаты прежних протоколов |

Для проверки на сервере выполните `uv run pytest -q`. Статические проверки запускаются командой `uv run ruff check src tests scripts train.py inference.py calc_metrics.py`.
