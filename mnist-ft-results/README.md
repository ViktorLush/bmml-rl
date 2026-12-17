# mnist-ft-results

Копия нужных артефактов из `rl-diff/results-2`. Файлы скопированы без изменений: обучение не перезапускалось, `results-2` не редактировался. Контрольные суммы 996 файлов лежат в `manifest.json`.

Веса UNet, `.pt` и zip в эту папку не входили.

## Содержимое

| Папка | Что внутри |
|---|---|
| `metrics/` | Финальные метрики pretrained и 10 методов, per-class и попарное сравнение на старте. Полный JSON baseline — в `metrics/pretrained/`. |
| `configs/` | `resolved_config.yaml` и для каждого прогона `config.yaml`, `worker_config.json`, `manifest.json`. |
| `intermediate-metrics/` | Сводка `checkpoint_metrics.csv` и все 26 оценок каждого метода (итерации 0, 20, …, 500): `metrics.json`, per-class CSV, `completion.json`, `evaluation_history.csv`. |
| `training-history/` | `training_history.csv` (500 итераций: reward, loss, KL, gradient norm), `training.jsonl` и `reward_samples.csv` (32 000 наград rollout). У GRPO поля `clip_fraction`, advantage и ratio есть только в `training.jsonl`. |
| `pretraining/` | Контракт DDPM, `training_steps.csv` (17 856 optimizer steps, эпохи 0–19), кривая loss, provenance, индексы train-источников и диагностическая сетка. Весов нет. SHA256 модели записан в `status.json`. |
| `generations/` | Картинки pretrained и финальной итерации 500 каждого метода: `generated_images.npy`, метки, predictions, sampling manifest и PNG-сетки. У всех 11 наборов seed 81023 и один и тот же список timesteps. |
| `report/` | `report.md` и `scientific_report.json` из прогона. |

## Что осталось в results-2

- Веса pretrained и 10 fine-tuned UNet (`*.safetensors`), веса классификаторов и дискриминатора (`*.pt`).
- Картинки и PNG промежуточных оценок (итерации 0–480). В эту папку вошли только baseline и итерация 500.
- PDF/SVG-дубликаты графиков и `reward_samples.jsonl`: те же ряды уже есть в CSV и PNG.
- Скрипт предобучения `pretraining/pretrain_source.py`. Kaggle notebook и `inputs.json` в `results-2` не было.
