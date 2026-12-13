# Детектор сгенерированного текста в вебе

[Веса модели](https://github.com/PolinaAlg/HW_NLP_Slop/raw/refs/heads/main/models/encoder_final.pt) · [Данные](DATA_CARD.md) · [Сравнение методов](results/public_oof_summary.csv) · [Common Crawl](cc_share.csv)

## Запуск

Проверено на Python 3.12, CUDA 12.6 и RTX 4060 Laptop 8 ГБ. Для CPU в первой команде замените `cu126` на `cpu`.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python predict.py --download
python predict.py --input input.jsonl --output predictions.csv
```

[Базовый E5](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) скачивается один раз. Дальше модель работает офлайн. Дообученные веса уже в репозитории. [Пример входа](data/sample_input.jsonl) — JSONL с полями `id` и `text`. На выходе CSV с колонками `id,score,pred`.

## Проверка на public

```bash
python predict.py --input data/public.parquet --output predictions.csv
python evaluate.py --labels data/public.parquet --predictions predictions.csv
```

Финальная модель обучалась на public. Для сравнения методов на отложенных данных запустите `python analysis.py`, для расчета долей — `python estimate_cc.py`.

Повторное обучение с CUDA — `python prepare_data.py`, `python train.py`, `python train.py --final`. Последняя команда заменит веса.
