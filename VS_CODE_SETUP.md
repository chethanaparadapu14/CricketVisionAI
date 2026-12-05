# CricketVision AI — Local VS Code Setup

Recommended Windows environment: WSL2 with Ubuntu.

The existing launcher uses Linux process management.
Native Windows execution has not been verified.

## Prerequisites

- WSL2 and Ubuntu on Windows
- VS Code with WSL support
- Python 3.13
- Node.js 22 and npm
- FFmpeg
- Sufficient RAM and disk space

## Ubuntu system dependencies

sudo apt update
sudo apt install ffmpeg libgl1 libglib2.0-0 libgomp1

## Create the Python environment

python3.13 -m venv .venv
source .venv/bin/activate

## Install CPU runtime

python -m pip install --upgrade pip

python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.14.1 torchvision==0.29.1

python -m pip install -r requirements-runtime.txt

## Build the frontend

cd web_v19/frontend
npm ci
npm run build
cd ../..

## Create an empty private workspace

python deployment/make_empty_data.py \
  --data-dir runtime_data

## Start the application

python run_release.py \
  --python "$(which python)" \
  --data-dir runtime_data \
  --runtime-home runtime_data/runtime \
  --cpu

Open http://localhost:5180

For GPU mode, install compatible GPU-enabled PyTorch
and omit --cpu. Do not replace the original model files.

OCR models may download during the first analysis.

The CPU benchmark took approximately five minutes
for a 30-second cricket clip on the tested Colab CPU.
Actual laptop performance may differ.

Browser history is session-based and is not an account.

## Docker alternative

docker build -t cricketvision-ai .
docker volume create cricketvision-data

docker run --rm -p 127.0.0.1:7860:7860 \
  -v cricketvision-data:/home/app/cricketvision \
  cricketvision-ai

Open http://localhost:7860

Fresh dependency installation, Docker builds and
Windows/WSL operation still require verification.
