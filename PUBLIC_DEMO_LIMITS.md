# CricketVision AI — Long-video deployment

Public demonstration defaults:

- Video duration: 300 seconds (5 minutes).
- Maximum upload: 256 MiB.
- Maximum resolution: 720p.
- Nominal frame rate: up to 30 FPS.
- Worker timeout: 4500 seconds (75 minutes).
- One active analysis at a time.
- Startup cleanup of stored jobs older than 8 hours.
- Approximate 2 GiB job-storage admission threshold.

Configurable environment variables:

CV_PUBLIC_MAX_DURATION=300
CV_PUBLIC_TIMEOUT_SECONDS=4500
CV_PUBLIC_MAX_BYTES=268435456
CV_PUBLIC_MAX_STORAGE=2147483648

Example experimental ten-minute configuration:

CV_PUBLIC_MAX_DURATION=600
CV_PUBLIC_TIMEOUT_SECONDS=9000

Increase limits only after validating hosting resources.

Local VS Code execution does not activate these new
public duration and worker-timeout restrictions.
The existing API upload-size limit still applies.

The application scans longer videos for candidate
wickets and analyzes localized delivery intervals.

Five-minute and ten-minute synthetic upload metadata
tests do not establish successful long-video AI inference.

Actual long-video processing, hosting resource limits,
browser verification and independent analytical
accuracy still require validation.

Storage cleanup runs at public application startup,
not continuously. The admission threshold is not
a hard disk quota.
