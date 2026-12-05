
# CricketVision AI — Release Candidate 2.0

Automated wicket-taking delivery analysis using
scoreboard OCR, YOLO detection and advanced ball tracking.

## Application components

- React / Vite / TypeScript frontend
- FastAPI inference backend
- Four original trained models
- Persistent completed-job registry
- Adaptive pitch calibration service
- PDF, Excel and ZIP report service
- Unified application launcher

## Setup

Install compatible Python and Node.js versions.
Review environment_inventory.json and
gpu_dependencies.json.

Install the matching GPU-enabled PyTorch packages
for the target hardware before installing the
application dependencies.

    pip install -r requirements-runtime.txt

Install the required system libraries and FFmpeg.

Prepare OCR model caches or allow supported
model downloads during initialization.

Build the frontend:

    cd web_v19/frontend
    npm ci
    npm run build
    cd ../..

Check the release configuration:

    python run_release.py --check

Start all application services:

    python run_release.py

Open:

    http://127.0.0.1:5173

The launcher supports --python, --data-dir,
--runtime-home and --cpu options.

## Deployment

The current launcher binds services to localhost.

Production hosting requires a secure reverse proxy,
authentication, persistent storage, suitable compute
resources and a supervised application process.

Do not expose private analysis data or internal
service ports directly to the public internet.

## Private data

The private_data directory contains archived videos,
completed analyses and calibration evidence.

Do not upload it to GitHub.

## Validation limitations

Three distinct video files passed functional analysis.
Independent ground-truth accuracy is not established.

Pitch coordinates are conditional estimates.
Physical calibration and ground contact remain unverified.

A populated multi-delivery heatmap has not yet been
validated on a real test video.

This release candidate still requires clean-start,
fresh-job persistence, security and deployment tests.
