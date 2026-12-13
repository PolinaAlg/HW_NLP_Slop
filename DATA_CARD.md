# Парный корпус

В [paired_corpus.parquet](data/paired_corpus.parquet) 705 текстов, из них 351 на английском и 354 на русском. На каждый источник приходится один оригинал (0) и две генерации (1).

Из 4113 документов public для пар отобрали по 120 человеческих текстов на язык. Еще по 16 страниц взяты из [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) и [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) за 2018–2021 годы. Их метка основана на дате обхода.

## Генерация и обработка

Для RU использованы Qwen3-1.7B и Qwen2.5-1.5B-Instruct, для EN — SmolLM2-1.7B-Instruct и одна из Qwen. Задачи — переписывание, текст по теме, продолжение и пересказ. Температура 0.8, top_p 0.95. В полях `prompt` и `raw` лежат запрос и ответ до обработки. [Все ответы](data/generated) · [Параметры батчей](data/generation_plan.json) · [Версии моделей](config.json)

После удаления разметки тексты в тройке обрезаны до одной длины в словах. Исключено 37 троек с повторами, короткими ответами или другим алфавитом. Домены разделены на пять частей с seed 42. Все версии одного источника попали в одну часть. На первом разбиении 2–4 использованы для обучения, 1 для валидации, 0 для теста.

В [проверке устойчивости](data/robustness.parquet) 64 пары из четырех жанров, 16 перефразирований и 16 свободных правок. При свободной правке менялось больше 5% слов, поэтому поставлена метка 1. При [замене одного слова](data/edits.csv) оставлена метка 0.

## Лицензии

- Public выдан без отдельной лицензии. У FineWeb и FineWeb2 — ODC-BY 1.0. Права на страницы остаются у авторов.
- [Stack Exchange Preferences](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) и [Stack Exchange Paired](https://huggingface.co/datasets/lvwerra/stack-exchange-paired) — CC BY-SA, версия зависит от даты публикации. [Ссылки и авторы](data/ood_sources.parquet).
- [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) — MIT, часть pqa_labeled. Права на аннотации сохраняются у правообладателей.
- Модели Qwen и SmolLM2 — Apache 2.0, E5 — MIT. [Дополнительные детекторы](results/transfer_sources.json).
