# CricketVision AI — Deployment Guide

## Streamlit Community Cloud

Connect the existing GitHub repository using:

- Repository: CricketVisionAI
- Branch: main
- Main application file: streamlit_app.py

Use a Python runtime compatible with the pinned dependencies
in requirements.txt.

Install the system dependencies listed in packages.txt.

Set the following secret in the Streamlit application settings:

```toml
CV_ANALYSIS_ACCESS_CODE = "replace-with-a-private-long-access-code"
```

Use a unique private access code of at least 16 characters.
Never commit the actual secret to GitHub.

The original application interface is publicly accessible.
The access code unlocks hosted video processing.

## Hosted operation

- Effective upload limit: 50 MB.
- Maximum video duration: approximately 90 seconds.
- Default processing mode: Fast CPU OCR (experimental).
- Main backend timeout: 25 minutes.
- One main analysis at a time.

These limits reduce resource pressure but do not guarantee
successful inference on free hosting.

OCR model assets may be downloaded on their first use.
The hosting environment requires sufficient RAM, storage,
CPU capacity and network connectivity for these dependencies.

Long videos may take hours to process on CPU.

## Local or capable self-hosted deployment

Install the appropriate compatible dependencies and FFmpeg.

Prepare the portable application configuration:

```bash
python prepare.py
```

Launch the original application locally:

```bash
python launch.py --mode full --host 127.0.0.1 --port 8501
```

The local upload interface permits up to 1024 MB.
Actual processing depends on available system resources.

## Saved analyses

Previous analyses remain available in the active browser
session through My saved analyses.

Use the highlights archive download to retain generated
media and selected reports outside the website.

Permanent account-based online storage is not implemented.
Session history may disappear after a browser reload,
server restart or disconnection.

## Validation

See RELEASE_VALIDATION.md for the measured test results,
limitations and remaining verification requirements.
