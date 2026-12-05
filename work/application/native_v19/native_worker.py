
import sys
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ultralytics import YOLO

from cricket_upstream_stage_v1 import (
    collect_window_evidence,
    window_frames
)

from cricket_native_evidence_v1 import (
    collect_native_evidence
)

from automatic_phase_selector import (
    select_trajectory
)


def json_default(value):

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(str(type(value)))


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            default=json_default
        ),
        encoding="utf-8"
    )


def run(video, refined_file, ball_path, pitch_path, output):

    output.mkdir(parents=True, exist_ok=False)

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot decode source video")

        fps = float(cap.get(cv2.CAP_PROP_FPS))

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    finally:

        cap.release()

    report = {

        "engine": "Native trajectory V1.9 experimental",

        "fps": fps,

        "width": width,

        "height": height,

        "events": [],

        "physical_contact_verified": False

    }

    if (width, height) != (1280, 720):

        report["status"] = "Unsupported resolution"

        save_json(output / "report.json", report)

        return report

    if not math.isfinite(fps) or fps <= 0:

        raise ValueError("Invalid source FPS")

    refined = pd.read_csv(refined_file)

    required = {

        "event_id",

        "refined_start",

        "refined_end"

    }

    if not required.issubset(refined.columns):

        raise ValueError("Missing localization columns")

    if refined["event_id"].duplicated().any():

        raise ValueError("Duplicate delivery IDs")

    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    report["device"] = device

    ball_model = YOLO(str(ball_path))

    pitch_model = YOLO(str(pitch_path))

    for index, row in enumerate(
        refined.to_dict("records"), 1
    ):

        event_id = str(row["event_id"])

        started = time.perf_counter()

        event_output = output / f"event_{index:04d}"

        event_output.mkdir()

        result_summary = {"event_id": event_id}

        try:

            start = float(row["refined_start"])

            end = float(row["refined_end"])

            first, last = window_frames(
                start, end, fps, count
            )

            # Bound experimental inference cost.
            if end - start > 12:

                raise ValueError(
                    "Delivery exceeds experimental 12-second limit"
                )

            print(
                "Advanced tracking:",
                event_id,
                first,
                last,
                flush=True
            )

            window = {

                "event_id": event_id,

                "search_start": start,

                "search_end": end

            }

            segment = {

                "event_id": event_id,

                "refined_start_frame": first,

                "refined_end_frame": last

            }

            temporal, dense = collect_window_evidence(

                video,

                window,

                ball_model=ball_model,

                pitch_model=pitch_model,

                device=device,

                batch_size=4

            )

            native, repeat = collect_native_evidence(

                video,

                segment,

                temporal,

                ball_model=ball_model,

                device=device,

                batch_size=4

            )

            assert native["frame_index"].tolist() == (
                list(range(first, last))
            )

            result = select_trajectory(

                native,

                repeat,

                event_id,

                fps,

                width,

                height

            )

            points = result["selected_points"]

            bounces = result["accepted_bounces"]

            lookup = {

                int(r["frame_index"]): r["ball_boxes"]

                for r in native.to_dict("records")

            }

            for point in points:

                frame = int(point["frame"])

                assert first <= frame < last

                assert any(

                    abs(
                        point["x"] - b["center_x"]
                    ) < 1e-5

                    and

                    abs(
                        point["y"] - b["center_y"]
                    ) < 1e-5

                    for b in lookup[frame]

                ), "Unsupported track observation"

            native.to_json(

                event_output / "native_evidence.json",

                orient="records"

            )

            repeat.to_csv(

                event_output / "repeat_audit.csv",

                index=False

            )

            dense.to_csv(

                event_output / "camera_evidence.csv",

                index=False

            )

            save_json(

                event_output / "trajectory_result.json",

                result

            )

            result_summary.update({

                "status": result["status"],

                "source_start_frame": first,

                "source_end_frame_exclusive": last,

                "retained_points": len(points),

                "provisional_bounce_frame": (

                    int(bounces[0]["candidate_frame"])

                    if bounces else None

                ),

                "physical_contact_verified": False

            })

        except Exception as exc:

            result_summary.update({

                "status": "Advanced analysis unavailable",

                "error": str(exc),

                "retained_points": None,

                "provisional_bounce_frame": None

            })

        result_summary["processing_seconds"] = round(

            time.perf_counter() - started,

            3

        )

        report["events"].append(result_summary)

        save_json(

            event_output / "summary.json",

            result_summary

        )

        print(result_summary, flush=True)

    report["status"] = "Experimental analysis completed"

    report["failed_events"] = sum(

        r["status"] == "Advanced analysis unavailable"

        for r in report["events"]

    )

    save_json(output / "report.json", report)

    return report


if __name__ == "__main__":

    run(*[Path(p) for p in sys.argv[1:]])
