FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV ATLASSERVE_DB=/app/outputs/atlas.db
ENV ATLASSERVE_MODEL_DIR=/app/outputs/reranker

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p outputs

EXPOSE 8000
CMD ["uvicorn", "atlasserve.api:app", "--host", "0.0.0.0", "--port", "8000"]
