
from pathlib import Path

import subprocess
import hashlib
import argparse
import json

parser = argparse.ArgumentParser()

parser.add_argument("--data-dir", required=True)

args = parser.parse_args()

data = Path(args.data_dir).resolve()

data.mkdir(parents=True, exist_ok=True)

results = data / "saved_results"

results.mkdir(exist_ok=True)

(data / "jobs").mkdir(exist_ok=True)

(data / "seed_calibration").mkdir(exist_ok=True)

video = data / "saved_video.mp4"

result = results / "unified_results.json"

if video.exists() and result.exists():

    print("Existing application data preserved.")

    raise SystemExit(0)

if video.exists() or result.exists():

    raise RuntimeError(
        "Incomplete existing seed data. Review before replacing."
    )

# Blank synthetic video, not cricket match footage.
subprocess.run(
    [
        "ffmpeg", "-v", "error",
        "-f", "lavfi",
        "-i", "color=c=black:s=320x240:r=25",
        "-t", "1",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(video)
    ],
    check=True
)

digest = hashlib.sha256(
    video.read_bytes()
).hexdigest()

payload = {
    "schema_version": "1.0",
    "application": "CricketVision AI",
    "analysis_status": "No video analyzed yet",
    "source": {
        "video": str(video),
        "sha256": digest,
        "fps": 25.0,
        "width": 320,
        "height": 240
    },
    "scoreboard": {
        "processed_samples": 0,
        "format": None,
        "adapter": None,
        "innings_boundaries": [],
        "wicket_candidates": 0
    },
    "summary": {
        "localized_deliveries": 0,
        "legacy_observations": 0,
        "advanced_observations": 0,
        "advanced_events_available": 0,
        "advanced_events_unavailable": 0,
        "advanced_trajectories": 0,
        "advanced_provisional_bounces": 0,
        "context_clips": 0,
        "processing_seconds": 0.0
    },
    "advanced_engine": {},
    "legacy_quality": {},
    "events": [],
    "validation": {
        "advanced_geometry_available": False,
        "physical_bounce_accuracy_verified": False,
        "independent_accuracy_verified": False,
        "production_approved": False
    }
}

result.write_text(
    json.dumps(payload, indent=2)
)

print("Synthetic empty workspace: CREATED")
print("Private historical videos: NOT REQUIRED")
