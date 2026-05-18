# Деплой на Hugging Face Spaces

## Быстрый старт

### 1. Создать Space

1. Перейти на https://huggingface.co/spaces
2. «Create new Space» → SDK: **Docker**
3. Название: `lenta-price-reader` (или любое)
4. Visibility: **Public** (требование ТЗ — без авторизации)

### 2. Клонировать и настроить

```bash
# Клонировать Space-репозиторий
git clone https://huggingface.co/spaces/<your-username>/lenta-price-reader hf_space
cd hf_space

# Скопировать файлы проекта
cp -r ../src ./src
cp -r ../scripts ./scripts
cp ../requirements.txt .
cp ../Dockerfile.hf ./Dockerfile   # HF требует файл именно "Dockerfile"
cp ../.env.example .env
```

### 3. README.md для HF Space

Создать файл `README.md` в корне Space-репозитория с метаданными:

```yaml
---
title: Lenta Price Tag Reader
emoji: 🏷️
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
app_port: 7860
---

# Lenta Price Tag Reader

Автоматическое распознавание ценников с видеопотока робота (Lenta Tech / Changellenge 2026).
```

### 4. Запушить

```bash
git add .
git commit -m "initial deploy"
git push
```

HF Space начнёт сборку автоматически. Статус сборки — на вкладке **Logs**.

---

## Подводные камни

| Проблема | Решение |
|----------|---------|
| Сборка падает на `libgl1-mesa-glx` | заменить на `libgl1` |
| PaddleOCR не скачивается при сборке | добавить `--timeout 300` в pip install |
| Первый запуск долгий (>5 мин) | модели предзагружены в Dockerfile — не должно быть |
| OOM при обработке длинного видео | в `.env` поставить `FRAME_STRIDE_MS=300`, `YOLO_IMGSZ=960` |
| `streamlit: command not found` | убедиться что `PATH` содержит `/home/user/.local/bin` |

---

## Ссылка для презентации

После успешного деплоя ссылка будет вида:
```
https://huggingface.co/spaces/<your-username>/lenta-price-reader
```

Добавить её в README.md репозитория GitHub и в последний слайд презентации.
