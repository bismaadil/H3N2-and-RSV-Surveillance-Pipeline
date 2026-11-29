# CPU-only core runtime. Large data snapshots, results and model caches
# are staged by Nextflow as task inputs and are deliberately not baked in.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/h3n2-rsv

# Install ps for Nextflow task metrics.
RUN apt-get update \
    && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.lock \
    && python -m pip check

COPY config.yaml ./config.yaml
COPY data/reference ./data/reference
COPY main.nf nextflow.config nextflow ./
COPY Dockerfile Dockerfile.esm Makefile requirements-esm.lock ./
COPY .devcontainer ./.devcontainer
COPY modules ./modules
COPY subworkflows ./subworkflows
COPY docs ./docs
COPY scripts ./scripts
COPY src ./src
COPY tests ./tests

CMD ["python", "-m", "pytest", "-q"]
