FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    NBTI_DB_PATH=/app/data/nbti_draw_break.db \
    NBTI_HOST=0.0.0.0 \
    NBTI_PORT=18487

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY docs ./docs
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 18487

CMD ["python3", "-m", "nbti_draw_break.cli", "serve", "--host", "0.0.0.0", "--port", "18487"]
