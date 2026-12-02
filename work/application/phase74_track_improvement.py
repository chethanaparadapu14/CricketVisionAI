
import cv2
import sys
import json
import math
import numpy as np
import pandas as pd

from pathlib import Path

from ball_tracker import select_ball_track
from association_engine import validate_associations

WEB_DIR = Path(sys.argv[1])
OUTPUT_DIR = Path(sys.argv[2])

config = json.loads(
    (WEB_DIR / "config.json").read_text()
)

POINT_COLUMNS = [
    "event_id",
    "scene_id",
    "frame_index",
    "timestamp",
    "x",
    "y",
    "confidence",
    "point_type"
]

all_audits = []

# ==========================================================
# PROCESS BOTH SAVED DEMONSTRATION MATCHES
# ==========================================================

for match_index, (name, result) in enumerate(
    config["demos"].items(), 1
):

    print("\n" + "=" * 60)
    print("MATCH:", name)
    print("=" * 60)

    root = Path(result["results_directory"])
    tracks = root / "phase57_tracking"

    output = OUTPUT_DIR / f"match_{match_index:02d}"
    output.mkdir(exist_ok=True)

    # Load original detector observations.

    detections = pd.read_pickle(
        tracks / "fresh_detections.pkl"
    )

    original_points = pd.read_csv(
        tracks / "fresh_track_points.csv",
        float_precision="round_trip"
    )

    original_summary = pd.read_csv(
        tracks / "fresh_tracking_summary.csv"
    )

    events = pd.read_csv(
        root / "wicket_candidates.csv"
    )

    scores = pd.read_csv(
        root / "normalized_ocr.csv"
    )

    assert not events.event_id.duplicated().any()

    # Recover original video properties.

    videos = list(
        Path(Path(__file__).resolve().parent.parent / "input_cache").glob(
            result["video_sha256"][:20] + ".*"
        )
    )

    assert len(videos) == 1, (
        "Cached source video unavailable or ambiguous: "
        + name
    )

    cap = cv2.VideoCapture(str(videos[0]))

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    assert fps > 0 and width > 0 and height > 0

    diagonal = math.hypot(width, height)

    print("Resolution:", width, "x", height)
    print("FPS:", fps)
    print("Cached detection frames:", len(detections))
    print("Original track points:", len(original_points))

    selected_points = []
    audit_rows = []

    # ======================================================
    # TRACK QUALITY EVALUATION
    # ======================================================

    def evaluate(event_id, scene_id, track, scene):

        if not track:

            return {
                "points": 0,
                "passed": False,
                "reason": "No observations"
            }

        xy = np.array(
            [[p[1], p[2]] for p in track],
            dtype=float
        )

        duration = (
            track[-1][0] - track[0][0]
        ) / fps

        movement = np.linalg.norm(
            np.diff(xy, axis=0),
            axis=1
        ).sum() / diagonal

        displacement = np.linalg.norm(
            xy[-1] - xy[0]
        ) / diagonal

        spread = np.linalg.norm(
            xy.max(axis=0) - xy.min(axis=0)
        ) / diagonal

        mean_confidence = float(
            np.mean([p[3] for p in track])
        )

        strong = sum(
            p[3] >= 0.45 for p in track
        )

        nearby = scene[
            scene.frame_index.between(
                track[0][0] - round(fps * 0.3),
                track[-1][0] + round(fps * 0.3)
            )
        ]

        pitch_support = (
            float(nearby.pitch_detected.mean())
            if not nearby.empty
            else 0.0
        )

        summary = pd.DataFrame([{
            "event_id": event_id,
            "track_points": len(track),
            "track_start": track[0][0] / fps,
            "track_end": track[-1][0] / fps,
            "pitch_support": pitch_support
        }])

        event = events[
            events.event_id == event_id
        ]

        association = validate_associations(
            event,
            summary,
            scores
        ).iloc[0]

        association_status = association[
            "association_status"
        ]

        reasons = []

        if len(track) < 5:
            reasons.append("Too few observations")

        if strong < 3:
            reasons.append("Weak detector evidence")

        if duration < 0.25 or duration > 1.2:
            reasons.append("Duration outside screening range")

        if pitch_support < 0.30:
            reasons.append("Insufficient pitch support")

        if spread < 0.025:
            reasons.append("Spatially clustered detections")

        if displacement / max(movement, 1e-9) < 0.35:
            reasons.append("Low net movement")

        if association_status != "Score association compatible":
            reasons.append(association_status)

        # Avoid reusing the same footage interval
        # as another detected wicket.

        start = track[0][0] / fps
        end = track[-1][0] / fps

        for other in original_summary.itertuples(
            index=False
        ):

            if other.event_id == event_id:
                continue

            if other.track_points == 0:
                continue

            overlap = max(
                0.0,
                min(end, other.track_end)
                - max(start, other.track_start)
            )

            minimum_duration = min(
                end - start,
                other.track_end - other.track_start
            )

            if (
                minimum_duration > 0
                and overlap / minimum_duration >= 0.5
            ):

                reasons.append(
                    "Overlaps another wicket track"
                )
                break

        ranking_score = (
            2.0 * mean_confidence
            + 3.0 * pitch_support
            + min(spread * 10, 2)
            + min(len(track), 15) * 0.1
        )

        return {
            "scene_id": int(scene_id),
            "points": len(track),
            "duration": duration,
            "confidence": mean_confidence,
            "pitch_support": pitch_support,
            "spread": spread,
            "displacement": displacement,
            "association": association_status,
            "ranking_score": ranking_score,
            "passed": not reasons,
            "reason": (
                "; ".join(reasons)
                if reasons
                else "Preliminary screening passed"
            )
        }

    # ======================================================
    # RECOVER ALTERNATIVE TRACKS
    # ======================================================

    for event_id in events.event_id:

        group = detections[
            detections.event_id == event_id
        ]

        old = original_points[
            original_points.event_id == event_id
        ].sort_values("frame_index")

        original_track = list(
            old[
                ["frame_index", "x", "y", "confidence"]
            ].itertuples(index=False, name=None)
        )

        original_scene = (
            int(old.iloc[0].scene_id)
            if not old.empty
            else -1
        )

        original_quality = evaluate(
            event_id,
            original_scene,
            original_track,
            group[group.scene_id == original_scene]
        )

        if old.scene_id.nunique() > 1:

            original_quality["passed"] = False
            original_quality["reason"] = (
                "Multiple scene identifiers"
            )

        selected_track = original_track
        selected_scene = original_scene
        selected_quality = original_quality

        decision = "Retained original"
        alternatives = []

        # Search only when baseline screening fails.

        if not original_quality["passed"]:

            for scene_id, scene in group.groupby(
                "scene_id"
            ):

                scene = scene.sort_values("frame_index")

                if len(scene) < 5:
                    continue

                # Full-scene candidate plus sliding windows.

                windows = [scene]

                first = int(scene.frame_index.min())
                last = int(scene.frame_index.max())

                step = max(1, round(fps * 0.25))
                span = round(fps * 1.2)

                for start in range(first, last + 1, step):

                    window = scene[
                        scene.frame_index.between(
                            start,
                            start + span
                        )
                    ]

                    if len(window) >= 5:
                        windows.append(window)

                seen = set()

                for window in windows:

                    candidate = select_ball_track(
                        window,
                        width,
                        height,
                        fps
                    )

                    if not candidate:
                        continue

                    signature = tuple(
                        (p[0], p[1], p[2])
                        for p in candidate
                    )

                    if signature in seen:
                        continue

                    seen.add(signature)

                    quality = evaluate(
                        event_id,
                        scene_id,
                        candidate,
                        scene
                    )

                    if quality["passed"]:

                        alternatives.append((
                            quality["ranking_score"],
                            candidate,
                            int(scene_id),
                            quality
                        ))

            if alternatives:

                _, selected_track, selected_scene, selected_quality = max(
                    alternatives,
                    key=lambda item: item[0]
                )

                decision = "Alternative proposed"

            else:

                decision = "Unresolved - review required"

                # Do not present rejected detections
                # as a reliable replacement track.

                selected_track = []

        # Save original detector coordinates only.

        for frame, x, y, confidence in selected_track:

            selected_points.append({
                "event_id": event_id,
                "scene_id": selected_scene,
                "frame_index": int(frame),
                "timestamp": frame / fps,
                "x": float(x),
                "y": float(y),
                "confidence": float(confidence),
                "point_type": "Observed detection"
            })

        audit_rows.append({
            "match": name,
            "event_id": event_id,
            "original_points": len(original_track),
            "original_screen_passed": original_quality["passed"],
            "original_reason": original_quality["reason"],
            "proposed_points": len(selected_track),
            "proposed_screen_passed": selected_quality["passed"],
            "original_pitch_support": original_quality.get(
                "pitch_support", np.nan
            ),
            "proposed_pitch_support": (
                selected_quality.get("pitch_support", np.nan)
                if selected_track
                else np.nan
            ),
            "original_association": original_quality.get(
                "association", "Unavailable"
            ),
            "proposed_association": (
                selected_quality.get("association", "Unavailable")
                if selected_track
                else "No accepted proposal"
            ),
            "passing_alternatives": len(alternatives),
            "decision": decision
        })

        print(
            event_id,
            "|", len(original_track),
            "->", len(selected_track),
            "|", decision,
            flush=True
        )

    audit = pd.DataFrame(audit_rows)

    proposals = pd.DataFrame(
        selected_points,
        columns=POINT_COLUMNS
    )

    # ======================================================
    # VERIFY ALL PROPOSED COORDINATES
    # ======================================================


    from collections import defaultdict

    # Index detector observations by event, scene and frame.

    observed = defaultdict(list)

    for row in detections.itertuples(index=False):

        key = (
            row.event_id,
            int(row.scene_id),
            int(row.frame_index)
        )

        for box in row.ball_boxes:

            observed[key].append((
                float(box["center_x"]),
                float(box["center_y"]),
                float(box["confidence"])
            ))

    coordinate_tolerance = 1e-6
    confidence_tolerance = 1e-8

    exact_matches = 0
    precision_corrections = 0
    unmatched = []

    rejected_events = set()

    # Validate every proposed point.

    for idx, row in proposals.iterrows():

        key = (
            row["event_id"],
            int(row["scene_id"]),
            int(row["frame_index"])
        )

        candidates = observed.get(key, [])

        valid = []

        for x, y, confidence in candidates:

            dx = abs(x - float(row["x"]))
            dy = abs(y - float(row["y"]))

            dc = abs(
                confidence - float(row["confidence"])
            )

            if (
                dx <= coordinate_tolerance
                and dy <= coordinate_tolerance
                and dc <= confidence_tolerance
            ):

                valid.append((
                    dx + dy + dc,
                    x,
                    y,
                    confidence
                ))

        if not valid:

            rejected_events.add(row["event_id"])

            nearest_error = min(
                (
                    math.hypot(
                        x - float(row["x"]),
                        y - float(row["y"])
                    )
                    for x, y, confidence in candidates
                ),
                default=float("nan")
            )

            unmatched.append({
                "event_id": row["event_id"],
                "scene_id": row["scene_id"],
                "frame_index": row["frame_index"],
                "x": row["x"],
                "y": row["y"],
                "confidence": row["confidence"],
                "cached_candidates": len(candidates),
                "nearest_coordinate_error": nearest_error
            })

            continue

        error, x, y, confidence = min(valid)

        if error == 0:

            exact_matches += 1

        else:

            precision_corrections += 1

        # Restore the actual detector values.
        # No interpolated coordinates are created.

        proposals.at[idx, "x"] = x
        proposals.at[idx, "y"] = y
        proposals.at[idx, "confidence"] = confidence

    print("\nCOORDINATE VALIDATION")

    print("Exact matches:", exact_matches)

    print(
        "Precision corrections:",
        precision_corrections
    )

    print(
        "Genuinely unmatched observations:",
        len(unmatched)
    )

    # Preserve diagnostic evidence.

    mismatch_columns = [
        "event_id",
        "scene_id",
        "frame_index",
        "x",
        "y",
        "confidence",
        "cached_candidates",
        "nearest_coordinate_error"
    ]

    pd.DataFrame(
        unmatched,
        columns=mismatch_columns
    ).to_csv(
        output / "coordinate_validation_audit.csv",
        index=False
    )

    # Reject entire affected proposals rather than
    # silently deleting individual observations.

    if rejected_events:

        print(
            "Tracks withheld:",
            sorted(rejected_events)
        )

        proposals = proposals[
            ~proposals.event_id.isin(rejected_events)
        ].copy()

        mask = audit.event_id.isin(rejected_events)

        audit.loc[mask, "proposed_points"] = 0

        audit.loc[
            mask, "proposed_screen_passed"
        ] = False

        audit.loc[
            mask, "proposed_pitch_support"
        ] = np.nan

        audit.loc[
            mask, "proposed_association"
        ] = "Coordinate provenance unavailable"

        audit.loc[
            mask, "decision"
        ] = "Unresolved - coordinate validation failed"

    # Final exact validation after precision correction.

    for row in proposals.itertuples(index=False):

        key = (
            row.event_id,
            int(row.scene_id),
            int(row.frame_index)
        )

        value = (
            float(row.x),
            float(row.y),
            float(row.confidence)
        )

        assert value in observed[key], (
            "Final detector provenance check failed"
        )

    print("Final coordinate provenance check: PASSED")

    assert not proposals.duplicated(
        ["event_id", "frame_index"]
    ).any()

    # Save separately. Never overwrite previous results.

    audit.to_csv(
        output / "trajectory_recovery_audit.csv",
        index=False
    )

    proposals.to_csv(
        output / "proposed_track_points.csv",
        index=False
    )

    all_audits.append(audit)

    print("\nMATCH SUMMARY")

    print(
        audit.decision.value_counts().to_string()
    )

    print("All proposed coordinates verified against cache")

# ==========================================================
# COMBINED EVALUATION
# ==========================================================

combined = pd.concat(
    all_audits,
    ignore_index=True
)

combined.to_csv(
    OUTPUT_DIR / "combined_recovery_audit.csv",
    index=False
)

print("\n" + "=" * 60)
print("PHASE 74 - COMBINED RESULTS")
print("=" * 60)

print("Wicket candidates:", len(combined))

print(
    "Original screening passed:",
    int(combined.original_screen_passed.sum())
)

print(
    "Proposed screening passed:",
    int(combined.proposed_screen_passed.sum())
)

print(combined.decision.value_counts().to_string())

print("\nPrevious results: PRESERVED")
print("Original backend: UNCHANGED")
print("Invented ball coordinates: NONE")
print("Independent tracking accuracy: NOT YET VERIFIED")
print("Reports:", OUTPUT_DIR)
print("PHASE 74 CANDIDATE EVALUATION COMPLETE")
