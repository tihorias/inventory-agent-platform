# POS simulator as a Cloud Run Job (build from the repo root):
#   docker buildx build --platform linux/amd64 -f streaming/Dockerfile -t <registry>/pos-simulator --push .
FROM python:3.12-slim
RUN pip install --no-cache-dir pandas==3.1.2 pyarrow numpy==2.5.5 google-cloud-pubsub==2.44.1 \
    google-cloud-storage==3.18.1 google-cloud-bigquery==3.47.2
WORKDIR /app
COPY streaming /app/streaming
RUN useradd --create-home --uid 10001 app
USER app
ENTRYPOINT ["python", "-m", "streaming.pos_simulator"]
