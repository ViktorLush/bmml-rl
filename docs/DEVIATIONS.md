# Что сохранено и что изменено

## Авторитетные источники

Основной источник: `context/notebook926290d9c3-2.ipynb`, 32 cells, 16 исполненных
code cells, сохранённые outputs полного Kaggle run. Второй notebook
`context/mnist_grpo_discriminator.ipynb` содержит почти тот же код без executed outputs.
В основном варианте `load_pipeline` явно передаёт `low_cpu_mem_usage=False`;
это поведение сохранено. Исходные файлы не редактировались; hashes находятся
в `reports/source_notebooks.json`. Cell numbers ниже — zero-based.

## Сохранённая экспериментальная логика

| Исходная часть | Модуль | Проверка |
|---|---|---|
| Cell 7: epsilon/fixed_small DDPM posterior, clipping x0 | `diffusion.py` | AST parity с исходной функцией и numerical comparison с Diffusers |
| Cell 7: полная stochastic trajectory, CPU float32 | `diffusion.py` | shapes, mixed-timestep likelihood, исключение последнего перехода |
| Cell 9: classifier CNN, 128-d features | `networks.py` | перенесена без изменения слоёв; outputs parity |
| Cell 5: disjoint stratified classifier pools, disc train/val | `data.py` | те же seed streams 10/11/12/13; leakage tests |
| Cell 16: population-std grouped advantages | `grpo.py` | numerical parity, homogeneous groups → zero advantages |
| Cell 16: clipped per-transition objective | `grpo.py` | одинаковый optimizer update с исходной функцией |
| Cell 18: discriminator CNN | `networks.py` | outputs parity |
| Cells 18/20: balanced BCE, separate fakes, warmup → D update → rollout → reward → GRPO | `discriminator.py`, `trainer.py` | integration, detach/gradient tests |
| Cells 11/12: feature metrics, target metrics, duplicate/noise diagnostics | `metrics.py`, `evaluation.py` | перенесённые функции, pathological-input tests |
| Cell 26: matched reward criterion | `evaluation.py` | full-evaluation pairs, thresholds .70/.80/.90/.95, tolerance .02 |

Полная RL-конфигурация сохраняет: seed 42, groups=8, group_size=8, 100 iterations,
50 rollout / 100 evaluation steps, policy epochs=2, transitions/epoch=1024,
transition minibatch=96, AdamW lr=1e-5, wd=1e-4, max_grad_norm=1,
clip_range=.2, advantage epsilon=1e-4, advantage clip=5,
D AdamW lr=2e-4, wd=1e-4, 100 warmup steps, 2 updates/iteration, batch=64,
λ=.1. Warmup fake pool: `max(512, min(4096, 16*batch))`.
В обеих ветках одна policy initialization и одинаковые task/evaluation classifiers.
Task reward остаётся бинарным, raw D logit — без clipping. KL не добавлен.
Zero task advantages не пропускают AdamW update: это также поведение notebook.

## Осознанные изменения

| Изменение | Причина и последствия |
|---|---|
| Четыре CLI stages и Python package вместо глобального notebook state | Независимые Kaggle sessions, тестирование, явные зависимости. Notebook не исполняется через `exec` в production. AST извлекается только для regression tests. |
| Новый stage 1: corruption generator + импорт authoritative NPZ | В предоставленных двух notebooks есть чтение готового NPZ, но нет первоначальной генерации. Семантика p=.8/σ=.35 сохранена; конкретный порядок RNG/quantization исходного генератора неизвестен. Новый NPZ не обещает byte equality; для исторического сравнения требуется импорт. |
| Новое DDPM pretraining с нуля | В источниках есть только загрузка DDPM. Использованы сохранённые UNet/scheduler configs: каналы 32/64/32, 2 layers/block, attention, linear 1000-step DDPM; epsilon-MSE, AdamW lr=1e-4, wd=.01, warmup=500, cosine decay, batch=64, 50 epochs. Эти настройки — воспроизводимая новая реализация, не доказанный исходный training code. |
| Conditional DDPM с class embedding | Запрос пользователя; исходный DDPM unconditional. Исходные labels сохраняются и используются в epsilon prediction. Это отдельная study, её результаты нельзя смешивать с unconditional. |
| В conditional GRPO один label на группу, prior 0–9 | Одинаковое conditioning внутри сравниваемой группы. В источнике conditioning нет. Бинарный reward может не различать качественные conditional trajectories; saturation логируется и не маскируется изменением objective. D остаётся unconditional, соответствует all-class clean marginal. |
| Для нового conditional pretraining используется train only | Исключает pretraining leakage. Для исторического unconditional разрешён train+test; импорт наследует exposure исходного checkpoint. |
| Root seed нового pretraining=42 вместо исторического seed=0 | Один явный root seed нового pipeline. Исторический checkpoint импортируется без изменения весов. Unconditional-from-scratch с этим кодом — новый запуск. |
| Classifier DataLoader num_workers=0 | Надёжная переносимость и воспроизводимый epoch resume. Архитектура, optimizer, split и initialization/shuffle streams сохранены. Состояние shuffle generator сохраняется, а не переинициализируется после resume. |
| Quality gate classifiers по validation accuracy >=.97 | В notebook gate по clean test >.97. Validation gate не использует test для решения о допуске к эксперименту; clean/observed/corrupted-only test accuracy всё равно сохраняются. Smoke явно обходит quality gate. |
| Точные версии Python/Torch и lock | Исторические outputs: Python 3.13.16, Torch 2.11.0+cu130, Diffusers .35.2, два T4. Новая проверенная локальная среда: Python 3.11, Torch 2.8.0, Diffusers .35.2. Побитовое совпадение исторических GPU-результатов не обещается. |
| `torch.amp.GradScaler` вместо deprecated `torch.cuda.amp` | Современный API с тем же смыслом AMP; CPU использует disabled scaler. |
| CLI process на эксперимент вместо двух notebook threads | Четыре независимо запускаемых stages. Можно запускать два RL процесса на cuda:0/cuda:1 с одним read-only shared input. Baseline не тратит время на D warmup. |
| Полный RNG state + signatures + atomic writes | В источнике RL использует counter-based streams и сохраняет next iteration. Они сохранены, дополнительно сохранён реальный RNG state и classifier shuffle state. Resume проверен побитово на CPU. Resume pretraining/classifiers — на границе epoch; RL — iteration. |
| Full snapshot evaluation включается явно | В notebook автоматически выбираются кандидаты по monitor thresholds. Здесь по умолчанию final fixed-budget comparison; `--all-checkpoints` оценивает все snapshots, а `--checkpoint` — выбранный. Matched table строится только по full evaluation, а не monitor estimate. |
| Reference test order и evaluation stream=100000 сохранены | Можно сравнивать протокол с источником; `reference_limit` позволяет явно сократить reference для smoke. Фиксированный KID subset seed=42 сохранён даже для другого training seed. |
| Guard для constant-feature MMD, JSON null для undefined | Устраняет пустую median bandwidth и невалидные JSON NaN/Inf. Метрика на допустимых данных та же; undefined target metrics не превращаются в нули. |
| Компактный набор графиков/отчёт из measured artifacts | Сохранены основные training curves, class distributions, comparison bars, paired-noise grids и nearest neighbors; все per-sample/features/per-class метрики экспортируются для дальнейшего анализа. Автоматические заявления о collapse/превосходстве не генерируются. |

## Теоретические границы

В balanced discriminator задаче real=clean MNIST, fake=current policy. При идеальном
оптимуме logit равен `log p_data - log p_policy`, поэтому additive logit reward
имеет density-ratio мотивацию. Finite online CNN не гарантирует этот оптимум.
Reward за цифры 5–9 конкурирует с возвращением к all-class clean marginal.
Сильный λ может уменьшить task success; λ не подбирается по ожидаемому результату.

Это не точное воспроизведение всех методов из статей:

* **The Reward Was in Your Data All Along: Correcting Flow Matching with
  Discriminator-Guided RL**: supplied PDF описывает discriminator в pretrained
  representation space, base-model negatives и KL-regularized RL. Здесь pixel-space
  CNN, online current-policy negatives и отсутствие KL — именно постановка notebook.
* **Distribution-Based Regularization for Reward Fine-Tuning Diffusion and Flow
  Models**: DFR использует first-variation distributional rewards, включая FD/MMD.
  Здесь FD/MMD — evaluation metrics, не дополнительные optimized rewards.
* **Flow-GRPO**: используется идея online grouped clipped objective. Здесь
  stochastic DDPM transitions, а не перенос их ODE-to-SDE flow-matching реализации.
* **Adjoint Matching**: теоретический reference; adjoint/SOC trainer не реализован,
  поскольку его добавление изменило бы поставленный эксперимент.

Предоставленные статьи находятся в `articles/`; DDPM reference — в `articles/base`.
Файлы источников и их права не изменены.
