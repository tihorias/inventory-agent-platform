# Dashboard image for Cloud Run. Build from the REPO ROOT (it needs agent/ too):
#   docker buildx build --platform linux/amd64 -f dashboard/Dockerfile -t <image> .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/dashboard:/app/agent

WORKDIR /app
COPY dashboard/requirements.txt /app/dashboard/requirements.txt
RUN pip install --no-cache-dir -r /app/dashboard/requirements.txt

# The LangGraph agent package (the chat) + the dashboard itself.
COPY agent/inventory_agent /app/agent/inventory_agent
COPY dashboard /app/dashboard

RUN useradd --create-home --uid 10001 app
USER app
WORKDIR /app/dashboard

# One worker keeps one data cache; threads serve requests (chat calls wait on
# Gemini, so a few threads keep the site responsive meanwhile).
CMD exec gunicorn --bind :${PORT:-8080} --workers 1 --threads 8 --timeout 120 app:app
