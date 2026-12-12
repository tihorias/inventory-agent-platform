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
