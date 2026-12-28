# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic
COPY data/specialties.json data/clinical_bridges.json ./data/

RUN pip install --upgrade pip && pip install .

EXPOSE 8000

CMD ["uvicorn", "clinex_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
