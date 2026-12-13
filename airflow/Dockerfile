# -----------------------------------------------------------------------------
# Custom Airflow image = official Airflow 3 image + our Python dependencies.
#
# The same image runs locally (Docker Compose) today and on the GCP VM on
# Day 4, so "it works on my machine" also means "it works in the cloud".
# -----------------------------------------------------------------------------
ARG AIRFLOW_VERSION=3.3.2
FROM apache/airflow:${AIRFLOW_VERSION}

# Re-declare after FROM so it's usable in the RUN steps below.
ARG AIRFLOW_VERSION=3.3.2

COPY requirements.txt /requirements.txt

# Airflow publishes a "constraints" file per release: a list of exact package
# versions tested together. Installing with it prevents pip from upgrading
# something Airflow depends on and breaking the scheduler in subtle ways.
# Pinning apache-airflow itself stops pip from swapping the Airflow version.
RUN PY_VER="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" && \
    pip install --no-cache-dir \
      "apache-airflow==${AIRFLOW_VERSION}" \
      -r /requirements.txt \
      --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PY_VER}.txt"

# -----------------------------------------------------------------------------
# Day 2: a SEPARATE virtualenv for the ML + agent tasks.
#
# LightGBM, LangChain/LangGraph and the MCP client have their own dependency
# trees. Installing them next to Airflow risks version conflicts with
# Airflow's constraints. Instead, those tasks use @task.external_python with
# /opt/ml-venv/bin/python: same container, isolated packages. (The same idea
# as KubernetesPodOperator, without needing Kubernetes.)
# -----------------------------------------------------------------------------
USER root
# LightGBM needs the OpenMP runtime (libgomp), which the slim base image lacks.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*
COPY requirements-ml.txt /requirements-ml.txt
# Same Python as Airflow (external_python passes arguments by pickling them,
# which needs matching Python versions).
RUN python -m venv /opt/ml-venv && \
    /opt/ml-venv/bin/pip install --no-cache-dir -r /requirements-ml.txt && \
    chmod -R a+rX /opt/ml-venv
# Day 3: training, Vertex AI registry/experiments and monitoring.
COPY requirements-mlops.txt /requirements-mlops.txt
RUN python -m venv /opt/mlops-venv && \
    /opt/mlops-venv/bin/pip install --no-cache-dir -r /requirements-mlops.txt && \
    chmod -R a+rX /opt/mlops-venv
USER airflow
