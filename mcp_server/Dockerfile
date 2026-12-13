# MCP server image for Cloud Run.
# Build from the REPO ROOT (it needs ml/ too):
#   docker buildx build --platform linux/amd64 -f mcp_server/Dockerfile -t <image> .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/ml \
    MODEL_DIR=/app/ml/models

WORKDIR /app
COPY mcp_server/requirements.txt /app/mcp_server/requirements.txt
RUN pip install --no-cache-dir -r /app/mcp_server/requirements.txt

# Only what the server needs: the ML package + model files + the server code.
COPY ml/inventory_ml /app/ml/inventory_ml
COPY ml/models /app/ml/models
COPY mcp_server /app/mcp_server

# Don't run as root.
RUN useradd --create-home --uid 10001 app
USER app

# Cloud Run sends traffic to $PORT (8080 by default).
CMD ["python", "-m", "mcp_server.server"]
