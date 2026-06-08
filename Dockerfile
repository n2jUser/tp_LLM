# ── Build stage — compile llama-cpp-python with OpenBLAS ─────────────────────
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libopenblas-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt .

# OpenBLAS accelerates matrix operations on CPU — significant inference speedup
ENV CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"
ENV FORCE_CMAKE=1

RUN pip install --no-cache-dir --prefix=/install \
    llama-cpp-python==0.3.2 \
    --no-binary llama-cpp-python

RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Runtime stage — minimal image ─────────────────────────────────────────────
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

# 1. On récupère d'abord toutes les dépendances (dont SpaCy)
COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser app/ ./app/

# 2. Maintenant que SpaCy est présent, on télécharge le modèle
RUN python -m spacy download fr_core_news_sm

# 3. On passe enfin à l'utilisateur limité
USER appuser

EXPOSE 8080