# ========== Base ==========
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    TRANSFORMERS_CACHE=/cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv git ca-certificates \
  && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

# ========== Workdir & files ==========
WORKDIR /app

# 요구사항 먼저 복사해서 캐시 히트 극대화
COPY requirements.txt /app/requirements.txt

# ========== Python deps ==========
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cu121 \
        torch && \
    pip install -r /app/requirements.txt

# 앱 및 환경 파일 복사
COPY app.py /app/app.py
COPY .env /app/.env

# 기본 ENV (필요 시 .env로 덮어쓰기)
ENV MODEL_PATH=/app/models/Qwen2.5-Coder-7B-Instruct \
    DEFAULT_MODEL_ID=Qwen/Qwen2.5-Coder-7B-Instruct \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

EXPOSE 9000

# Healthcheck (선택)
# HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
#     CMD wget -qO- http://127.0.0.1:9000/v1/models || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]
