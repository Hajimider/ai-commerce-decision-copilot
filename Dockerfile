FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY config ./config
COPY sql ./sql
COPY eval ./eval

RUN pip install --upgrade pip && pip install -e .

EXPOSE 8000

CMD ["uvicorn", "commerce_copilot.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
