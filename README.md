# Лабораторная работа №3 — Вариант 1 (Kinopoisk)

Классификация тональности отзывов о фильмах (Kinopoisk) с использованием предобученных текстовых эмбеддингов и обучением собственного классификатора на основе Transformer.

## Описание задания

Необходимо классифицировать отзывы на три класса тональности:
**Negative**, **Neutral**, **Positive**.

Для получения текстовых эмбеддингов используется предобученная модель `ai-forever/ru-en-RoSBERTa` (или аналогичная, см. раздел «Используемые модели»). Классификатор на основе Transformer реализован на PyTorch и обучается с нуля.

## Требования к окружению

- Python 3.11
- Для работы с аудио/видео (если требуется): FFmpeg в PATH (проверка: `ffmpeg -version`)
- Для обучения на GPU NVIDIA — сборка PyTorch с поддержкой CUDA (см. https://pytorch.org/get-started/locally/)
- При отсутствии CUDA используется CPU

## Установка

В корневом каталоге репозитория выполните:

```bash
python -m venv .venv
```

Активация окружения в Windows (PowerShell):

```powershell
.venv\scripts\Activate.ps1
```

Активация в Linux/macOS:

```bash
source .venv/bin/activate
```

Установка библиотек:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Примечание:** в ноутбуке установка выполняется ячейкой:
> `!pip install -q torch transformers datasets scikit-learn umap-learn matplotlib seaborn pandas numpy tqdm scipy sentencepiece`

## Подготовка данных

Данные (датасет отзывов Kinopoisk) загружаются автоматически через библиотеку `datasets`. В ноутбуке предусмотрена возможность указать локальный путь через параметр `LOCAL_DATA_PATH`.

Поддерживаемые форматы локальных данных: `.csv`, `.jsonl`, `.json`, `.parquet`.

Ожидаемые колонки:
- текст отзыва — одна из: `content`, `text`, `review`, `comment`, `body`
- метка класса — одна из: `grade3`, `label`, `sentiment`, `target`, `class`

### Маппинг меток

| Исходная метка | Класс |
|---|---|
| Bad / negative / neg / 0 | Negative (0) |
| Neutral / neu / 1 | Neutral (1) |
| Good / positive / pos / 2 | Positive (2) |

### Структура каталогов (при локальном использовании)

```text
data/
└── kinopoisk/
    └── <файлы датасета>
```

## Запуск

Запуск Jupyter:

```bash
jupyter notebook
```

Откройте файл `lab3_variant1_kinopoisk_manual.ipynb` и последовательно выполните все ячейки (**Run All**). При необходимости измените параметры конфигурации в начале ноутбука.

## Этапы обработки

1. **Загрузка данных и меток классов** — загрузка датасета Kinopoisk, маппинг меток, очистка (удаление пустых текстов и дубликатов).
2. **EDA** — анализ распределения классов, длины текстов, наличия HTML, латиницы и цифр.
3. **Эмбеддинги** — получение текстовых эмбеддингов предобученной моделью `ai-forever/ru-en-RoSBERTa`.
4. **Стратифицированное разбиение** — train / validation / test.
5. **Обучение собственного Transformer** — Encoder, несколько голов внимания, Attention Pooling и полносвязный классификатор.
6. **Оценка качества и анализ ошибок** — метрики, графики, матрица ошибок, примеры неверной классификации.

## Параметры конфигурации

| Параметр | Значение по умолчанию | Описание |
|---|---|---|
| `RANDOM_STATE` | 42 | Seed для воспроизводимости |
| `TEST_SIZE` | 0.20 | Доля тестовой выборки |
| `MAX_TOTAL_SAMPLES` | `None` | Ограничение числа примеров |
| `UMAP_SAMPLE_SIZE` | 4000 | Размер выборки для UMAP |
| `LOCAL_DATA_PATH` | `None` | Путь к локальным данным |

## Выходные файлы

После выполнения ноутбука автоматически создаются:

- `lab3_var1_manual_outputs/` — корневой каталог результатов
- `lab3_var1_manual_outputs/embeddings_cache/` — кэш эмбеддингов
- `lab3_var1_manual_outputs/plots/` — метрики и графики
- матрица ошибок и примеры неверной классификации

## Используемые модели и источники

- Модель эмбеддингов: `ai-forever/ru-en-RoSBERTa` (Attention Is All You Need)
- Датасет: отзывы Kinopoisk (загружается через `datasets`)
- Библиотеки: `torch`, `transformers`, `datasets`, `scikit-learn`, `umap-learn`, `matplotlib`, `seaborn`, `pandas`, `numpy`, `tqdm`, `scipy`, `sentencepiece`
