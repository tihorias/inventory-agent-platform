# Vertex AI custom prediction container for the LightGBM demand model.
#   docker buildx build --platform linux/amd64 -t <registry>/lgbm-serving:latest --push serving/
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir lightgbm==4.7.0 pandas==3.1.2 numpy==2.5.5 google-cloud-storage==3.18.1
COPY app.py /app/app.py
RUN useradd --create-home --uid 10001 app
USER app
CMD ["python", "/app/app.py"]
