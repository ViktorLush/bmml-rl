# Проверки и фактически выполненная работа

## Проверено локально

Окружение: macOS Apple Silicon, Python 3.11 и 3.13, PyTorch 2.8.0 CPU,
Diffusers 0.35.2; зависимости синхронизированы через uv.lock.

* Сравнение сетей и численного GRPO optimizer update с функциями, извлечёнными
  из AST исходного notebook.
* DDPM posterior mean/variance и stochastic/deterministic step против
  `DDPMScheduler`; mixed-timestep old likelihood recomputation, ratio≈1.
* Conditional labels повторяются внутри группы и сохраняются в trajectory.
* Ровно 80% corruption, сохранность clean originals/labels, независимые classifier
  pools и отсутствие test источников в training splits.
* Balanced discriminator BCE с detached fakes; градиенты не попадают в fake producer.
* Полный маленький CPU pipeline на **синтетических fixtures** для conditional и
  unconditional: DDPM → classifiers → обе RL branches → shared evaluation → plots.
* Exact interruption/resume на CPU: policy/discriminator weights и per-sample
  rewards совпадают побитово с uninterrupted run. Pretraining resume также проверен.
* Несовместимые artifacts/config/conditioning отклоняются.
* Pathological metric inputs: identical/constant features, маленькие manifolds,
  duplicates, JSON null для undefined значений.
* Четыре Kaggle notebooks проходят nbformat validation; implementation cells
  вызывают package CLI и не дублируют scientific code.
* Ruff lint/format и Python compilation.

Актуальная machine-readable сводка: `reports/validation.json`.
21 тест прошёл на каждой из двух Python versions (42 успешных исполнения).
GitHub Actions workflow добавлен, но удалённый CI не запускался в этой сессии.
Проверка CUDA, Kaggle execution и численного совпадения между GPU не выполнена.

## Реальные предоставленные входы

В `reports/input_audit.json` сохранён выполненный audit настоящего NPZ и pretrained
DDPM: 70k sources, 56k corrupted, 10k original test, 1,065,153 UNet parameters.
Четыре изображения, 10 reverse steps, 36 stochastic transitions; finite output,
максимальная scheduler step ошибка 0, log-likelihood recomputation ошибка ~4.9e-4.
Эти числа — технические проверки sampler, **не evaluation качества**.

## Что не заявляется

Здесь не проводились новые полные GRPO runs на MNIST/GPU, не обучались полноценные
новые classifiers/DDPM на всех данных и не измерялся эффект λ=.1 новой реализацией.
Новых FID/task-success итогов нет. Saved notebook outputs сохранены отдельно с
source hash и явной исторической маркировкой.

Для подтверждения исследовательского эффекта выполните полный paired protocol,
проверьте classifier accuracy, следите за D saturation и active groups, оцените
несколько seeds и явно укажите train+test exposure импортированного DDPM.
