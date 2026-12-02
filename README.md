# CricketVision AI

Automated Wicket-Taking Delivery Analysis Using
Computer Vision.

## Development status

Version: v1.4 Development

This academic research application analyzes supported
broadcast cricket footage using scoreboard detection,
OCR, wicket-candidate identification, delivery
localization, ball tracking and conditional geometry.

## Core technologies

- Python
- YOLO
- PaddleOCR
- OpenCV
- PyTorch
- Scikit-learn
- Streamlit
- Pandas
- Plotly

## Environment

The application currently targets Linux.

A compatible Python environment, FFmpeg and FFprobe
are required for complete video analysis.

A CUDA-compatible GPU is recommended for accelerated
video inference. CPU processing is supported by the
backend device-selection logic but complete CPU
performance has not been established.

## Installation

Install operating system dependencies listed in
packages.txt.

Install Python dependencies:

```bash
python -m pip install -r requirements-full.txt
```

The four original trained model artifacts are included
in this project repository. Their paths and
SHA-256 checksums are listed in MODEL_MANIFEST.json.

PaddleOCR pretrained assets may require a separate
initial download from their configured model provider.

Use only trusted model artifacts and verify their
SHA-256 checksums before loading them.

## Launch full application

```bash
python launch.py --mode full
```

Open http://127.0.0.1:8501 in your browser.

The launcher generates portable configuration files.

## Project collaboration repository

This repository contains the complete application source
and all four original trained project models.

Authorized collaborators can clone the repository,
install compatible dependencies and launch the application.

Historical cricket footage, generated replay videos,
saved analysis results and private credentials are excluded.

Saved demonstration mode requires separately installed,
authorized demonstration assets and configuration.

## Collaboration workflow

- Keep main as the reviewed development baseline.
- Create separate branches for new experiments.
- Test changes before merging them into main.
- Preserve model checksums and validation evidence.
- Do not publish private footage or credentials.
- Do not redistribute model weights further without
  appropriate authorization.

## Supported input

Supported broadcast footage with readable scoreboards.

Accepted upload containers: MP4, MOV, AVI and MKV.

The current application upload limit is 300 MB.

Support for every scoreboard layout, match type or
video resolution is not guaranteed.

## Validation status

- Seven cached scoreboard datasets evaluated.
- Zero cached regression errors.
- Two fresh-process cached integration tests passed.
- Nine diagnostic unit tests passed.
- Nine automated Streamlit interface tests passed.
- Four trained model artifacts preserved.

Fresh end-to-end video inference with v1.4 and
independent visual accuracy validation remain pending.

## Limitations

Detected wickets, trajectories and bounces are
automatically generated candidates.

Physical measurements require sufficient geometric
evidence and independent validation.

Unavailable wicket counts must not be interpreted
as zero wickets.

This is a development version, not a certified
production sports measurement system.

## Permissions

Use only footage you have permission to process.

Source code ownership and distribution terms must be
confirmed by the project contributors before public
publication.

Third-party dependencies and model artifacts remain
subject to their respective licenses.


## Streamlit Cloud deployment

The public website uses streamlit_app.py as its entry point.

Python version: 3.13.

The project overview is publicly accessible.
Video analysis is initially restricted to authorized testers.

Public repository visibility does not itself grant a license
to reuse or redistribute third-party code or model artifacts.

See STREAMLIT_DEPLOYMENT.md for deployment details.

Fresh hosted inference and independent accuracy validation
remain pending.
