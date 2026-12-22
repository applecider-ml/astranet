# ASTRANet inference image: package, twelve ensemble checkpoints, and ASTRANet-Sentinel bundle.

FROM python:3.12-slim-bookworm

ARG WEIGHTS_URL=https://github.com/applecider-ml/astranet/releases/latest/download/astranet_checkpoints.tar.gz
ARG NOVELTY_URL=https://github.com/applecider-ml/astranet/releases/latest/download/novelty.joblib

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    ASTRANET_MODELS=/opt/astranet/models

WORKDIR /src
COPY . .

RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install ".[novelty]" "scikit-learn==1.8.0" requests \
    && mkdir -p /opt/astranet \
    && python tools/fetch_weights.py --url "$WEIGHTS_URL" --novelty-url "$NOVELTY_URL" --dest /opt/astranet \
    && rm -f /opt/astranet/astranet_checkpoints.tar.gz \
    && chmod -R a+rX /opt/astranet \
    && rm -rf /src

RUN python -c "from astranet.predict import Ensemble; from astranet.novelty import Novelty; import astranet.report, matplotlib; Ensemble.from_dir('/opt/astranet/models', device='cpu'); Novelty.load('/opt/astranet/models/novelty.joblib'); print('astranet ok')"

WORKDIR /work
CMD ["python", "-m", "astranet.skyportal", "--help"]
