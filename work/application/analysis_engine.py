
import numpy as np
import pandas as pd


BOUNCE_COLUMNS = [
    "event_id",
    "frame_index",
    "timestamp",
    "x",
    "y",
    "ball_confidence",
    "approach_px_per_sec",
    "departure_px_per_sec",
    "pitch_supported",
    "pitch_confidence",
    "bbox_relative_x",
    "bbox_relative_y",
    "status"
]


def analyze_deliveries(
    points,
    detections,
    tracking_summary,
    width,
    height,
    fps
):

    bounce_candidates = []
    summaries = []

    for _, event in tracking_summary.iterrows():

        event_id = event["event_id"]

        track = points[
            points["event_id"] == event_id
        ].sort_values("frame_index").reset_index(
            drop=True
        )

        source = detections[
            detections["event_id"] == event_id
        ]

        frame_lookup = {
            int(row.frame_index): row
            for row in source.itertuples(index=False)
        }

        event_candidates = []

        # Screen vertical direction changes.
        # These are not confirmed ground contacts.

        for i in range(2, len(track) - 2):

            window = track.iloc[i-2:i+3]

            if window["scene_id"].nunique() != 1:
                continue

            a, b, c, d, e = [
                window.iloc[j]
                for j in range(5)
            ]

            gaps = np.diff(
                window["timestamp"].to_numpy()
            )

            if np.any(gaps <= 0):
                continue

            if np.any(gaps > 0.15):
                continue

            if min(
                b.confidence,
                c.confidence,
                d.confidence
            ) < 0.45:
                continue

            # Positive image Y points downward.

            approach = (
                (c.y - a.y)
                / (c.timestamp - a.timestamp)
            )

            departure = (
                (e.y - c.y)
                / (e.timestamp - c.timestamp)
            )

            minimum_change = height * 0.015

            if not (
                c.y > b.y
                and c.y > d.y
                and c.y - a.y >= minimum_change
                and c.y - e.y >= minimum_change
                and approach > 0
                and departure < 0
            ):
                continue

            frame = frame_lookup.get(
                int(c.frame_index)
            )

            pitch_boxes = (
                frame.pitch_boxes
                if frame is not None
                else []
            )

            matching_boxes = []

            for box in pitch_boxes:

                x1, y1, x2, y2 = box["xyxy"]

                if (
                    box["confidence"] >= 0.50
                    and x1 <= c.x <= x2
                    and y1 <= c.y <= y2
                    and x2 > x1
                    and y2 > y1
                ):

                    matching_boxes.append(box)

            if matching_boxes:

                pitch = max(
                    matching_boxes,
                    key=lambda p: p["confidence"]
                )

                x1, y1, x2, y2 = pitch["xyxy"]

                rel_x = (
                    (c.x - x1) / (x2 - x1)
                )

                rel_y = (
                    (c.y - y1) / (y2 - y1)
                )

                pitch_conf = pitch["confidence"]

                status = (
                    "Pitch-supported bounce candidate"
                )

            else:

                rel_x = None
                rel_y = None
                pitch_conf = None

                status = (
                    "Direction change - pitch unverified"
                )

            candidate = {
                "event_id": event_id,
                "frame_index": int(c.frame_index),
                "timestamp": float(c.timestamp),
                "x": float(c.x),
                "y": float(c.y),
                "ball_confidence": float(c.confidence),
                "approach_px_per_sec": float(approach),
                "departure_px_per_sec": float(departure),
                "pitch_supported": bool(matching_boxes),
                "pitch_confidence": pitch_conf,
                "bbox_relative_x": rel_x,
                "bbox_relative_y": rel_y,
                "status": status
            }

            event_candidates.append(candidate)
            bounce_candidates.append(candidate)

        supported = [
            c for c in event_candidates
            if c["pitch_supported"]
        ]

        if len(supported) == 1:

            selected = supported[0]

            bounce_status = (
                "Single supported candidate - review"
            )

        elif len(supported) > 1:

            selected = None

            bounce_status = (
                "Multiple candidates - ambiguous"
            )

        else:

            selected = None

            bounce_status = (
                "Insufficient bounce evidence"
            )

        track_duration = (
            float(
                track.timestamp.iloc[-1]
                - track.timestamp.iloc[0]
            )
            if len(track) >= 2
            else 0.0
        )

        summaries.append({
            "event_id": event_id,
            "track_points": len(track),
            "strong_points": int(
                (track.confidence >= 0.45).sum()
            ),
            "track_duration": track_duration,
            "scene_count": track.scene_id.nunique(),
            "mean_confidence": (
                float(track.confidence.mean())
                if len(track)
                else None
            ),
            "bounce_candidates": len(event_candidates),
            "pitch_supported_candidates": len(supported),
            "bounce_timestamp": (
                selected["timestamp"]
                if selected
                else None
            ),
            "pitching_x": (
                selected["x"]
                if selected
                else None
            ),
            "pitching_y": (
                selected["y"]
                if selected
                else None
            ),
            "bounce_status": bounce_status,
            "line": "Not calibrated",
            "length": "Not calibrated",
            "coordinates": "Image pixels",
            "physical_contact_verified": False
        })

    return (
        pd.DataFrame(summaries),
        pd.DataFrame(
            bounce_candidates,
            columns=BOUNCE_COLUMNS
        )
    )
