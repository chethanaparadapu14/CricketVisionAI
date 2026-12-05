FROM node:22-bookworm-slim AS frontend

WORKDIR /frontend

COPY web_v19/frontend/ ./

RUN npm ci && npm run build


FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 libgomp1 \
    ca-certificates nginx \
    && rm -rf /var/lib/apt/lists/*

COPY --from=frontend /usr/local/bin/node /usr/local/bin/node

WORKDIR /app

COPY requirements-runtime.txt ./

RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1 torchvision==0.29.1

RUN python -m pip install --no-cache-dir \
    -r requirements-runtime.txt

COPY . .

COPY --from=frontend /frontend/ /app/web_v19/frontend/

RUN useradd -m -u 1000 app \
    && mkdir -p /home/app/cricketvision \
    && chown -R app:app /app /home/app/cricketvision

USER app

ENV HOME=/home/app \
    CUDA_VISIBLE_DEVICES="" \
    CV_OCR_PROFILE=auto \
    CV_DATA_DIR=/home/app/cricketvision/data \
    CV_RUNTIME_HOME=/home/app/cricketvision/runtime \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["python", "deployment/start_public.py"]
