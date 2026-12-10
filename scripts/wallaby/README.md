# ImageNet64 Wallaby для U-ViT

Набор включает класс ImageNet-1k 104 (`n01877812`, wallaby) из официальных train и validation. Список train берётся из `ILSVRC/ImageSets/CLS-LOC/train_cls.txt`, класс validation определяется по `LOC_val_solution.csv`. В test соревнование не публикует метки для такого отбора. [Источник данных](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data)

## Скачать с Яндекс Диска

После публикации файла `wallaby_real_uint8_latest.zip` подставьте его ссылку. Второй аргумент задаёт новый каталог. Третьим аргументом можно передать SHA-256 из `dataset_build_report.json`.

```bash
bash scripts/wallaby/download_dataset.sh "$WALLABY_DISK_URL" data/wallaby
```

Скрипту нужны Bash, curl и Python 3. По умолчанию он скачивает и распаковывает набор. Третий аргумент включает сверку SHA-256 архива, идентификатора снапшота и содержимого файлов. Корень данных для модели — `data/wallaby/data/canonical_real`. Сборщик сохраняет рядом с ZIP контрольную сумму в `.zip.json` и отчёт.

## Пересобрать на av-ml-3

В каталоге `~/bmml-distributional-mmd/wallaby-data` исходники препроцессинга находятся в `upstream/`, Kaggle CLI в `cli/`, окружение PyTorch с Pillow 13.0.0 в `../torch-uvit/`. Загрузчик использует Kaggle SDK 1.7.4.5 и `fsspec[http]`. Он читает оглавление ZIP64 и нужные диапазоны байтов из официального архива Kaggle. Выполните в этом каталоге

```bash
cli/bin/python fetch_wallaby.py raw
PYTHONPATH=upstream/src ../torch-uvit/bin/python build_wallaby.py \
    raw ../canonical_real_uint8_latest/data/canonical_real/manifests export
```

Скачанные JPEG можно использовать повторно. Для повторной сборки укажите новый каталог экспорта. Используется тот же `center_crop_arr`, который импортирует `notebookff24de28bc.ipynb`: RGB, последовательные уменьшения вдвое фильтром BOX, BICUBIC до 64 по короткой стороне, центральный кроп 64×64. Координаты bounding box при кропе не используются. Кэш содержит NPY формата `uint8[N, 3, 64, 64]` с максимумом в 256 кадров на файл. Нормализация до [−1, 1] выполняется при чтении. [Код зафиксированной ревизии](https://github.com/ViktorLush/discriminator-imgnet/tree/2e9be37447997789d75678dc017438a25e9fc7d7)

Обрабатываются все 1 300 train и 50 val кандидатов. Дубликаты определяются по SHA-256 исходных байтов или RGB-пикселей 64×64 по обоим split, сначала train. Отказы перечислены в `manifests/rejected_duplicates.jsonl`. Сборка сверяет хеши исходников и пикселей со 100 train и 10 val записями эталонного кеша. После экспорта она восстанавливает ZIP и повторно проверяет все шарды и каждый кадр. Пример чтения в окружении с `discriminator_imgnet`:

```python
from discriminator_imgnet.real_cache import load_real_bundle

bundle = load_real_bundle("data/wallaby/data/canonical_real", canonical=False)
image, class_id = bundle.train[0]  # float32 CHW, диапазон [−1, 1], class_id == 104
```

`canonical=False` выбирает режим одноклассовой выборки. Исторический запуск `experiments/wallaby/run.py` фиксирует отдельный протокол эксперимента на 100 train и 10 val.
