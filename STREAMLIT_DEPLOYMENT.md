# CricketVision AI - Streamlit Cloud

Development version: v1.4

## Deployment settings

- Branch: main
- Main file: streamlit_app.py
- Python: 3.13
- Runtime: CPU

## Access control

The project overview is public.

Video analysis is disabled until the administrator
configures CV_ANALYSIS_ACCESS_CODE using Streamlit Secrets.

Use a unique access code of at least 16 characters.
Never commit this access code to GitHub.

Authorized users should use only permitted cricket footage.

## Initial resource limits

- Maximum cloud upload size: 50 MB.
- CPU thread limits configured.
- Existing application analysis lock retained.
- No historical demonstration footage included.

The original application help text may mention 300 MB.
The cloud configuration enforces the lower 50 MB limit.

## Important limitations

- Cloud inference performance remains unverified.
- The access code is an initial shared-access safeguard,
  not enterprise authentication or comprehensive rate limiting.
- Uploaded footage and generated results may remain on disk.
- Automatic retention and cleanup require further validation.
- Do not use sensitive or confidential video footage.
- Public unrestricted upload is not enabled initially.
- No GPU is expected on the initial free cloud deployment.

## Local development

The original launch.py workflow remains unchanged.
The cloud-specific entry point is streamlit_app.py.
