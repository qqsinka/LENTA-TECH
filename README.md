# Lenta Price Tag Reader

Автоматическое распознавание ценников с видеопотока робота для сети «Лента».

Система детектирует ценники на кадрах видео, распознаёт текстовые и QR-поля,
дедуплицирует ценники между кадрами и экспортирует результат в CSV.

---

## Содержание

- [Соответствие ТЗ](#соответствие-тз)
- [Архитектура](#архитектура)
- [Пайплайн](#пайплайн)
- [Структура репозитория](#структура-репозитория)
- [Быстрый старт](#быстрый-старт)
- [Локальное развёртывание](#локальное-развёртывание)
- [Docker](#docker)
- [Формат выходного CSV](#формат-выходного-csv)
- [Метрики и оценка](#метрики-и-оценка)
- [Ограничения и масштабирование](#ограничения-и-масштабирование)

---

## Соответствие ТЗ

| Требование | Реализация |
|------------|-----------|
| Детекция ценников на кадрах | `src/pipeline/detector.py` — YOLOv11n с тайлированием |
| Распознавание максимума полей | `src/pipeline/parser.py` — regex + HSV-цвет + EAN-13 |
| QR-поля (11 полей) | `src/pipeline/qr_reader.py` — pyzbar + opencv fallback |
| Трёхуровневая логика "нет"/""  | `qr_reader.py` — absent / empty / filled |
| Дедупликация ценников в CSV | `src/pipeline/tracker.py` — IoU + phash re-id |
| Выходной CSV (30 полей) | `src/pipeline/processor.py` + `_CSV_COLUMNS` |
| Работающий UI с загрузкой видео | `src/ui/app.py` — Streamlit |
| Скачивание CSV из UI | кнопка `⬇ Скачать CSV` в Streamlit |
| Локальный запуск без облаков | все модели локальные, нет внешних API-вызовов |
| Без ручной разметки | модели из открытых весов, аннотации от организаторов |
| Воспроизводимость | `requirements.txt` с версиями, `Dockerfile` |

---

## Архитектура

```
Видео (MP4)
    │
    ▼
┌──────────────────┐
│  VideoProcessor   │  stride 100 мс, фильтр размытых кадров (Laplacian)
└────────┬─────────┘
         │ кадры (BGR, исходное разрешение)
         ▼
┌──────────────────┐
│  PriceTag        │  YOLOv11n, imgsz=1280
│  Detector        │  тайлирование + NMS для широкоформатных кадров (>1280 px)
└────────┬─────────┘
         │ bbox + crop
         ▼
┌──────────────────┐
│  TagTracker      │  IoU-трекинг + phash re-identification
└────────┬─────────┘  выбор лучшего кадра по confidence
         │ уникальные треки (один трек = один ценник в CSV)
    ┌────┴─────┐
    │          │
    ▼          ▼
┌───────┐  ┌──────────┐
│  OCR  │  │ QR Decode│  PaddleOCR (ru) + pyzbar / opencv
│Engine │  │          │  (на предобработанном кропе)
└───┬───┘  └────┬─────┘
    │            │
    └─────┬──────┘
          ▼
┌──────────────────┐
│  FieldParser     │  EAN-13 с валидацией, normalize_price,
└────────┬─────────┘  color по центральной зоне, К/Ш по позиции
         ▼
    results.csv (30 колонок)
```

---

## Пайплайн

### 1. Извлечение кадров (`VideoProcessor`)

- Stride по умолчанию **100 мс** — безопасный минимум при непрерывном движении робота
- Фильтрация размытых кадров: Laplacian variance < 100 → кадр пропускается
- CLAHE **не** применяется к полному кадру — только к кропу ценника перед OCR

### 2. Детекция ценников (`PriceTagDetector`)

- Модель: **YOLOv11n** (ultralytics), `imgsz=1280`
- Широкоформатные кадры (>1280 px): скользящее тайлирование с overlap 256 px + NMS
- Фильтрация по confidence (≥0.35) и минимальной площади (≥1500 px²)

### 3. Трекинг и дедупликация (`TagTracker`)

- IoU-матчинг по соседним кадрам (порог 0.5)
- При перекрытии ценника товаром: **phash re-identification** (расстояние Хэмминга ≤ 10)
- В итоговый CSV попадает кадр с максимальным confidence детекции; при равенстве — кадр с успешным QR-декодированием
- Один трек = одна строка в CSV

### 4. Предобработка кропа (`image_utils.prepare_for_ocr`)

- Перспективная коррекция (`cv2.warpPerspective`) по найденному 4-угольному контуру
- CLAHE + unsharp mask на кропе ценника

### 5. OCR (`OCREngine`)

- **PaddleOCR** PP-OCR v4, `lang=ru`, `use_angle_cls=True`
- Возвращает TextBlock с координатами внутри кропа (используются при извлечении К/Ш)

### 6. Декодирование QR (`QRDecoder`)

Трёхуровневая логика результата:

| Ситуация | Значение полей |
|----------|---------------|
| QR физически отсутствует на ценнике | `"нет"` |
| QR есть, но не декодирован | `""` (пусто) |
| QR декодирован, поле есть в payload | значение |
| QR декодирован, поля нет в payload | `"нет"` |

### 7. Разбор полей (`FieldParser`)

- Цены: regex + `normalize_price()` → единый формат `"4421,09"`
- Штрихкод: EAN-13 с валидацией контрольной суммы (битые OCR-символы отбрасываются)
- Цвет ценника: HSV-анализ **центральной зоны** (80% площади без краёв)
- Символ выкладки К/Ш: поиск с учётом позиции блока (угловые ROI ценника)

---

## Структура репозитория

```
lenta-price-reader/
│
├── README.md
├── SPEC.md                         # Полное техническое задание
├── requirements.txt                # Зависимости с зафиксированными версиями
├── requirements-dev.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── LICENSE
│
├── src/
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── video_processor.py      # Извлечение кадров, фильтр blur
│   │   ├── detector.py             # YOLOv11 + тайлирование + NMS
│   │   ├── tracker.py              # IoU-трекинг + phash re-id
│   │   ├── ocr.py                  # PaddleOCR обёртка
│   │   ├── qr_reader.py            # pyzbar + OpenCV QR, трёхуровневая логика
│   │   ├── parser.py               # EAN-13, normalize_price, цвет, К/Ш
│   │   └── processor.py            # Оркестратор пайплайна
│   │
│   ├── ui/
│   │   ├── __init__.py
│   │   └── app.py                  # Streamlit UI (лимит 500 МБ, прогресс-бар)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── image_utils.py          # dewarp + CLAHE + sharpening на кропе
│       └── metrics.py              # Оценка качества (≥80% accuracy)
│
├── models/
│   └── .gitkeep                    # Веса скачиваются при первом запуске
│
├── scripts/
│   ├── process_video.py            # CLI: python scripts/process_video.py <video>
│   └── evaluate.py                 # Оценка vs ground-truth CSV
│
├── tests/
│   ├── conftest.py
│   ├── test_parser.py              # validate_ean13, normalize_price, FieldParser
│   └── test_qr_reader.py           # трёхуровневая логика QR
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_evaluation.ipynb
│
└── data/
    └── samples/                    # Тестовые кадры (видео не хранить в git)
```

---

## Быстрый старт

```bash
git clone https://github.com/<org>/lenta-price-reader.git
cd lenta-price-reader

# Создать виртуальное окружение
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# Установить зависимости
pip install -r requirements.txt

# Ubuntu/Debian: установить системную библиотеку для pyzbar
# sudo apt install libzbar0

# Запустить UI
streamlit run src/ui/app.py

# CLI обработка одного видео
python scripts/process_video.py path/to/video.mp4 --output results.csv

# Запустить тесты
pytest tests/ -v
```

---

## Локальное развёртывание

### Системные требования

| Компонент | Минимум | Рекомендуется |
|-----------|---------|---------------|
| CPU | 4 ядра | 8 ядер |
| RAM | 8 GB | 16 GB |
| GPU | — | NVIDIA 6 GB VRAM |
| Python | 3.10 | 3.11 |
| OS | Ubuntu 22.04 / Windows 10+ | Ubuntu 22.04 |

### Ключевые переменные окружения (`.env`)

| Переменная | По умолчанию | Описание |
|------------|-------------|----------|
| `FRAME_STRIDE_MS` | `100` | Stride кадров (мс) |
| `DETECTOR_CONF` | `0.35` | Порог confidence |
| `YOLO_IMGSZ` | `1280` | Размер инференса YOLO |
| `DEVICE` | `cpu` | `cpu` / `cuda` / `mps` |
| `BLUR_THRESHOLD` | `100.0` | Laplacian variance порог |

Полный список: `.env.example`.

---

## Docker

```bash
docker build -t lenta-price-reader .
docker run -p 8501:8501 lenta-price-reader
# или
docker-compose up
```

---

## Формат выходного CSV

Каждая строка — один уникальный ценник. Всего 30 колонок.

**Правило заполнения:**
- Поле физически отсутствует на ценнике → `"нет"`
- Поле есть, но не распознано → `""` (пустая строка)

| Поле | Описание | Пример |
|------|----------|--------|
| `filename` | Имя видеофайла | `26_12-20.mp4` |
| `product_name` | Наименование товара | `Вино GUIGAL Кот дю Рон...` |
| `price_default` | Цена без карты | `4421,09` |
| `price_card` | Цена по карте лояльности | `2749,99` |
| `price_discount` | Цена по акции | `нет` |
| `barcode` | Штрихкод EAN-13 | `4690491121887` |
| `discount_amount` | Размер скидки | `-37%` |
| `id_sku` | Артикул товара | `270101730056` |
| `print_datetime` | Дата и время печати | `17.02.2026 1:14` |
| `code` | Код зоны выкладки | `025017 - 025018` |
| `additional_info` | Доп. информация | `Сухое` |
| `color` | Цвет ценника | `red` / `yellow` |
| `special_symbols` | Тип выкладки | `К` / `Ш` / `нет` |
| `frame_timestamp` | Время кадра (мс) | `15833` |
| `x_min` … `y_max` | Bbox (float, px) | `2077.2` |
| `qr_code_barcode` | Штрихкод из QR | `4690491121887` |
| `price1_qr` … `price4_qr` | Цены из QR | `4421.09` |
| `wholesale_level_*` | Оптовые пороги из QR | `нет` |
| `action_price_qr` | Акционная цена из QR | `нет` |
| `action_code_qr` | Код акции из QR | `нет` |

---

## Метрики и оценка

**Основная метрика (из ТЗ):**

> Доля ценников с accuracy ≥ 80% от общего числа ценников на контрольном видео.

```
Score = |{tags : accuracy(tag) ≥ 0.80}| / |total_tags|
accuracy(tag) = correct_fields / present_fields
```

`present_fields` — поля со значением ≠ `"нет"` в ground-truth.

```bash
# Оценка по размеченным данным
python scripts/evaluate.py \
  --video data/25_12-20/25_12-20.mp4 \
  --ground-truth data/25_12-20/25_12-20.csv \
  --output eval_report.json

# Тесты
pytest tests/ -v --cov=src
```

---

## Ограничения и масштабирование

### Текущие ограничения

- Размытые кадры при непрерывном движении снижают точность OCR
- Ценники за стеклом: блики нарушают работу цветовой классификации
- Частичное перекрытие товаром: трекер восстанавливает трек через phash, но OCR зависит от качества кропа

### Пути масштабирования

- **Fine-tune YOLOv11n** на bbox-аннотациях, предоставленных организаторами в составе обучающих наборов. Собственная ручная разметка участниками не выполняется
- **RKNN int8 экспорт** весов через `rknn-toolkit2` для запуска на Rockchip RK3588 (бортовой компьютер робота)
- **Streaming режим**: замена файлового входа на RTSP-поток без изменения логики пайплайна
- **Многокамерность**: параллельный запуск `PriceTagPipeline` для нескольких видеопотоков

---

## Команда

| Имя | Роль | Контакт |
|-----|------|---------|
| Корбашов Иван | Team Lead / Solution Architect | [@OrEsElLeat](https://t.me/OrEsElLeat) |
| Абрамов Алексей | Lead Computer Vision | [@lo9lty](https://t.me/lo9lty) |
| Сатонин Олег | Senior ML Engineer | [@Osato54](https://t.me/Osato54) |
| Степанов Вадим | Fullstack Developer / UI | [@vavstep](https://t.me/vavstep) |

---

## Лицензия

MIT — см. [LICENSE](LICENSE)
