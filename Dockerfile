FROM python:3.11-slim

ARG UID=1000
ARG GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/clipper \
    HF_HOME=/home/clipper/.cache/huggingface \
    TORCH_HOME=/home/clipper/.cache/torch \
    XDG_CACHE_HOME=/home/clipper/.cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libass9 \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid "${GID}" clipper \
    && useradd --uid "${UID}" --gid "${GID}" \
        --create-home --shell /bin/bash clipper \
    && mkdir -p "${HF_HOME}" "${TORCH_HOME}" \
    && chown -R clipper:clipper /home/clipper

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY caption_config.json ./

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 \
    && pip install --no-cache-dir .

USER clipper

CMD ["clipper", "run"]
