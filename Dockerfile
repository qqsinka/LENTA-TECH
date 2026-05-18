FROM --platform=linux/amd64 python:3.11-slim
# Above is the modification to make it run on Apple Silicon
# FROM python:3.11-slim


WORKDIR /app

# 1. Added curl (required for your HEALTHCHECK to actually work!)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libzbar0 \
    libgl1 libglx-mesa0 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. Copy application files BEFORE downloading models
COPY .env.example .env

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/ui/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
