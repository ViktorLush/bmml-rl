# Входные артефакты и provenance

## Notebook context

* `context/mnist_grpo_discriminator.ipynb`: исходный код без execution outputs.
* `context/notebook926290d9c3-2.ipynb`: близкий вариант с outputs полного Kaggle run.
* `reports/source_notebooks.json`: source hashes, executed-cell/output counts.
* `reports/historical`: извлечённые сохранённые таблицы и report; **не результаты
  новой реализации**. В HTML-таблицах pandas есть `...`: отсутствующие столбцы
  не реконструировались. Raw outputs остаются в notebook.

Повторное извлечение:

```bash
uv run python scripts/extract_history.py \
  context/notebook926290d9c3-2.ipynb reports/historical
```

Сохранённый Kaggle output упоминает ZIP с результатами, но сам ZIP, trained RL
weights и reward/evaluation classifier weights в `mnist-ft/context` отсутствуют.
Новые classifiers обучаются однократно и затем разделяются двумя RL-ветками.
Побитовое воспроизведение исторических RL runs без этих весов невозможно обещать.

## Kaggle pretrained DDPM

Dataset identifier из источника: `viktor7/files-for-diff`.
Путь в исходном notebook:

```text
/kaggle/input/datasets/viktor7/files-for-diff/
  mnist_ddpm_1aurent/
    mnist_train_test_p0.80_sigma0.35_seed42.npz
    p080_sigma035_train_test_seed0/
      pipeline/
        model_index.json
        unet/config.json
        unet/diffusion_pytorch_model.safetensors
        scheduler/scheduler_config.json
```

Известный fallback из notebook:
`mnist_ddpm_1aurent/p080_sigma035_train_test_seed0_results/p080_sigma035_train_test_seed0/pipeline`.
Вместо автоматического выбора между несколькими моделями укажите фактический путь
явно. CLI ожидает Diffusers pipeline directory, не произвольный `.pt` state dict.

Во время разработки реальные NPZ/pipeline были найдены в соседней папке workspace
`../mnist_ddpm_1aurent/` и проверены без загрузки из сети. Репозиторий не зависит от
её существования. Чтобы использовать её локально, запишите абсолютные пути в
собственный YAML overlay. Не переносите в Git 46 MB dataset или generated optimizer
states. На Kaggle прикрепите исходный Dataset через Add Input.

Известные hashes:

* NPZ SHA256:
  `6e78e2eb72e592059f3325ea1e41471d0e902ad92185a3f24d0b009b55228b96`.
* Pipeline tree SHA256:
  `25bf6acfea2190431456e1f12ba6d90f309328658b4d2e5f60a407d83d0b8371`.

Tree hash — SHA256 canonical sorted JSON `{relative_path: file_sha256}`;
имена и bytes всех файлов внутри pipeline входят в hash.
Подробный real-input audit: `reports/input_audit.json`.

## Что известно о pretraining

Скопированы небольшие metadata из фактически найденного артефакта:

* `context/pretrained/unet_config.json`, `scheduler_config.json` — фактические
  параметры архитектуры и diffusion schedule.
* `provenance.json` — author repo `1aurent/ddpm-mnist`, revision
  `e6ee37a720cd5c9b48fa5be809e5926f49f38246`; пометки published/reconstructed/inferred
  сохранены, не повышены до verified.
* `dataset_metadata.json` — clean/noisy train+test union, исходные MD5 IDX archives.
* `training_progress_summary.json` — global_step=17856, next_epoch=16 (zero-based),
  next_batch=352, settings/signature исходного training state. Это partial progress,
  не свидетельство завершённых 50 epochs. Pipeline используется как предоставленный.

Seed DDPM=0, corruption seed=42 — разные сущности. Исторический DDPM видел test
источники при pretraining; чистые test images held-out только от classifiers,
online discriminator и RL objectives. Новое conditional train-only обучение
позволяет устранить этот фактор в отдельной study.
