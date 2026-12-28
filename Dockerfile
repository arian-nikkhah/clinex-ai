# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CLINEX_DATA_DIR=/app/data \
    CLINEX_PROJECT_ROOT=/app

WORKDIR /app

# Create dedicated non-root runtime user (P2-A11)
RUN addgroup --system clinex && adduser --system --ingroup clinex --home /home/clinex clinex

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic
COPY data/specialties.json data/clinical_bridges.json ./data/
COPY data/processed/medication_lexicon_cache.json ./data/processed/medication_lexicon_cache.json

RUN pip install --upgrade pip && pip install . \
    && chown -R clinex:clinex /app

USER clinex

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/ready', timeout=3).read()"]

CMD ["uvicorn", "clinex_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
