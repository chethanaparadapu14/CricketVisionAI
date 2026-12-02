
import cv2
import json
import math
import subprocess

from pathlib import Path


def validate_video(path):

    path = Path(path)

    report = {
        "valid": False,
        "declared_frames": None,
        "decoded_frames": 0,
        "ffprobe_frames": None,
        "reason": None
    }

    cap = None

    try:

        if not path.is_file() or path.stat().st_size == 0:

            report["reason"] = "Empty or missing video"

            return report

        probe = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames",
                "-of", "json",
                str(path)
            ],
            capture_output=True,
            text=True,
            timeout=60
        )

        if probe.returncode != 0:

            report["reason"] = "Unreadable video container"

            return report

        streams = json.loads(probe.stdout).get(
            "streams", []
        )

        if not streams:

            report["reason"] = "No video stream available"

            return report

        declared = streams[0].get("nb_frames")

        if declared is not None and str(declared).isdigit():

            report["ffprobe_frames"] = int(declared)

        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():

            report["reason"] = "Video decoder cannot open input"

            return report

        expected = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = float(
            cap.get(cv2.CAP_PROP_FPS)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        report.update({
            "declared_frames": expected,
            "fps": fps,
            "width": width,
            "height": height
        })

        if (
            expected <= 0
            or not math.isfinite(fps)
            or fps <= 0
            or width <= 0
            or height <= 0
        ):

            report["reason"] = "Invalid video metadata"

            return report

        if (
            report["ffprobe_frames"] is not None
            and report["ffprobe_frames"] != expected
        ):

            report["reason"] = "Conflicting video frame counts"

            return report

        decoded = 0

        while cap.grab():

            decoded += 1

            if decoded > expected:
                break

        report["decoded_frames"] = decoded

        if decoded != expected:

            report["reason"] = (
                f"Incomplete video decoding: "
                f"{decoded}/{expected} frames"
            )

            return report

        report["valid"] = True

        report["reason"] = "Complete frame decoding passed"

        return report

    except (
        OSError,
        ValueError,
        RuntimeError,
        cv2.error,
        subprocess.SubprocessError
    ) as error:

        report["reason"] = (
            "Video integrity verification failed: "
            + type(error).__name__
        )

        return report

    finally:

        if cap is not None:
            cap.release()
