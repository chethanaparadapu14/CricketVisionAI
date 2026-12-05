
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from fastapi import FastAPI, HTTPException

import subprocess
import threading
import hashlib
import datetime
import math
import json
import csv
import sys
import re
import os

cfg = json.loads(
    Path(os.environ["CV_PITCH_SERVICE_CONFIG"]).read_text()
)

app = FastAPI(title="CricketVision Pitch Intelligence")

executor = ThreadPoolExecutor(max_workers=1)

lock = threading.Lock()

states = {}

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def resolve(key, digest):

    if not re.fullmatch(r"[a-f0-9]{64}", digest):

        raise HTTPException(400, "Invalid source checksum")

    if key == "saved":

        results = Path(cfg["saved_results_dir"])
        video = Path(cfg["saved_source_video"])

    elif re.fullmatch(r"[a-f0-9]{32}", key):

        job = Path(cfg["live_jobs_dir"]) / key

        video = job / "input.mp4"

        found = list(
            (job / "analysis_job").glob(
                "results_*/unified_results.json"
            )
        )

        if len(found) != 1:

            raise HTTPException(
                404, "Completed analysis not available"
            )

        results = found[0].parent

    else:

        raise HTTPException(400, "Invalid analysis ID")

    unified = results / "unified_results.json"

    if not unified.is_file() or not video.is_file():

        raise HTTPException(404, "Analysis assets missing")

    payload = json.loads(unified.read_text())

    if payload["source"]["sha256"] != digest:

        raise HTTPException(409, "Source checksum mismatch")

    return results, video, payload


def read_positions(directory, payload):

    report_path = directory / "adaptive_geometry_report.json"

    report = json.loads(report_path.read_text())

    position_path = directory / "conditional_bounce_positions.csv"

    rows = []

    if position_path.is_file():

        with position_path.open(newline="") as handle:

            rows = list(csv.DictReader(handle))

    counts = Counter(row["event_id"] for row in rows)

    valid_events = {
        event["event_id"] for event in payload["events"]
    }

    result = []

    for row in rows:

        event = row["event_id"]

        if event not in valid_events or counts[event] != 1:

            continue

        lateral = float(row["lateral_m"])
        distance = float(row["distance_m"])
        frame = int(row["frame_index"])

        if not (
            math.isfinite(lateral)
            and math.isfinite(distance)
            and -1.52 <= lateral <= 1.52
            and 0 <= distance <= 20.12
        ):
            continue

        matching = [
            item for item in report
            if item.get("event_id") == event
            and item.get("bounce_frame") == frame
            and item.get("projection_accepted") is True
        ]

        if len(matching) != 1:

            continue

        attempts = [
            attempt
            for attempt in matching[0].get("attempts", [])
            if attempt.get("accepted") is True
        ]

        # Require at least two supporting reference frames.
        if len(attempts) < 2:

            continue

        consistent = sum(
            attempt.get("camera_diagnostics", {}).get(
                "consistent_focal_assumptions"
            ) is True
            for attempt in attempts
        )

        result.append({
            "event_id": event,
            "frame_index": frame,
            "lateral_m": lateral,
            "distance_m": distance,
            "accepted_references": len(attempts),
            "camera_consistent_references": consistent,
            "calibration_verified": False,
            "ground_contact_verified": False,
            "coordinate_system":
                "conditional_ground_plane_metres",
            "tracking_source": "legacy_bounce_review",
            "orientation_assumption":
                "Far end is batting end"
        })

    # Expose actual rejection evidence without relaxing geometry checks.
    mapped_ids = {item["event_id"] for item in result}
    diagnostics = []
    for item in report:
        event_id = item.get("event_id")
        if event_id not in valid_events or event_id in mapped_ids:
            continue
        accepted = sum(a.get("accepted") is True for a in item.get("attempts", []))
        reason = item.get("reason") or (
            "Fewer than two accepted reference frames" if accepted < 2
            else "Projection did not meet publication checks"
        )
        diagnostics.append({"event_id": event_id, "bounce_frame": item.get("bounce_frame"),
                            "accepted_references": accepted, "reason": str(reason)})
    advanced_candidate_deliveries = sum(bool((event.get("advanced") or {}).get("provisional_bounces"))
                                        for event in payload["events"])

    return {
        "status": "completed",
        "positions": result,
        "advanced_candidate_deliveries": advanced_candidate_deliveries,
        "diagnostics": diagnostics,
        "reason": ("No candidate met the existing legacy geometry publication checks" if not result else None),
        "calibration_cases": len(report),
        "calibration_verified": False,
        "ground_contact_verified": False,
        "heatmap_available": len(result) >= 2,
        "source_sha256": payload["source"]["sha256"]
    }


def run_calibration(identity, key, digest):

    try:

        with lock:

            states[identity] = {"status": "running"}

        results, video, payload = resolve(key, digest)

        if sha256_file(video) != digest:

            raise RuntimeError("Video checksum mismatch")

        required = [
            results / "delivery_analysis/bounce_candidates.csv",
            results /
                "delivery_analysis/quality_review/bounce_review.csv",
            results / "phase57_tracking/fresh_track_points.csv"
        ]

        if not all(path.is_file() for path in required):

            value = {
                "status": "completed",
                "positions": [],
                "reason": "Required calibration evidence unavailable",
                "heatmap_available": False,
                "source_sha256": digest
            }

        else:

            stamp = datetime.datetime.now(
                datetime.timezone.utc
            ).strftime("%Y%m%d_%H%M%S_%f")

            output = Path(cfg["cache"]) / key / stamp

            output.mkdir(parents=True, exist_ok=False)

            env = os.environ.copy()

            env.update({
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1"
            })

            with (output / "execution.log").open("w") as log:

                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        cfg["worker"],
                        str(output),
                        str(video),
                        str(results)
                    ],
                    cwd=cfg["repository"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    check=True
                )

            value = read_positions(output, payload)

            (output / "published_positions.json").write_text(
                json.dumps(value, indent=2)
            )

        with lock:

            states[identity] = value

    except Exception as error:

        print("Calibration error:", repr(error), flush=True)

        with lock:

            states[identity] = {
                "status": "failed",
                "reason": "Calibration could not be completed",
                "positions": [],
                "source_sha256": digest
            }


@app.get("/analytics/health")
def health():

    return {
        "status": "ok",
        "service": "adaptive_pitch_calibration",
        "device": "cpu"
    }


@app.get("/analytics/pitch/{key}")
def get_pitch(key: str, sha256: str):

    _, _, payload = resolve(key, sha256)

    identity = (key, sha256)

    with lock:

        if identity in states:

            return states[identity]

        if (
            key == cfg["seed_job"]
            and sha256 == cfg["seed_sha256"]
        ):

            value = read_positions(
                Path(cfg["seed_directory"]),
                payload
            )

            states[identity] = value

            return value

        return {
            "status": "idle",
            "positions": [],
            "source_sha256": sha256
        }


@app.post("/analytics/pitch/{key}")
def start_pitch(key: str, sha256: str):

    current = get_pitch(key, sha256)

    identity = (key, sha256)

    if current["status"] == "completed":

        return current

    with lock:

        state = states.get(identity, {})

        if state.get("status") in {"queued", "running"}:

            return state

        if any(
            item.get("status") in {"queued", "running"}
            for item in states.values()
        ):

            raise HTTPException(
                409, "Calibration service busy"
            )

        states[identity] = {
            "status": "queued",
            "positions": [],
            "source_sha256": sha256
        }

        executor.submit(
            run_calibration, identity, key, sha256
        )

        return states[identity]
