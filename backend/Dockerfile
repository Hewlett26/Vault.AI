# Runs on Hugging Face Spaces (Docker SDK, port 7860) or any container host.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ml.txt
COPY app ./app
ENV MODEL_CACHE_DIR=/data/models PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app_factory --factory --host 0.0.0.0 --port ${PORT}"]
