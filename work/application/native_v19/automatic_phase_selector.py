
import numpy as np

from cricket_trajectory_stage_v2 import (
    temporal_policy,
    track_ball_v3,
    split_sections54,
    supported_section54,
    track_metrics54,
    estimate_bounce54
)

# Experimental generic quality thresholds.
# No event-specific frame numbers or manual windows.

MIN_CONTEXT_POINTS = 3
CONTEXT_SECONDS = 0.20
MIN_VERTICAL_MOVEMENT = 3.0
MIN_SELECTION_RATIO = 1.25


def flag(value):

    return str(value).strip().lower() in {
        "true", "1", "1.0"
    }


def select_trajectory(
    native,
    repeat,
    event_id,
    fps,
    width,
    height
):

    if (width, height) != (1280, 720):

        return {
            "status": "Unsupported resolution",
            "selected_points": [],
            "accepted_bounces": []
        }

    policy = temporal_policy(fps)

    native = native[
        native["event_id"] == event_id
    ].copy()

    repeat = repeat[
        repeat["event_id"] == event_id
    ].copy()

    exact = {
        (event_id, int(r["current_frame"]))
        for r in repeat.to_dict("records")
        if flag(r["exact_repeat"])
    }

    near = {
        (event_id, int(r["current_frame"]))
        for r in repeat.to_dict("records")
        if flag(r["possible_near_repeat"])
    }

    hypotheses = track_ball_v3(
        native,
        policy
    )

    candidates = []

    diagonal = float(
        np.hypot(width, height)
    )

    # Evaluate every supported section.

    for hypothesis_rank, hypothesis in enumerate(
        hypotheses, 1
    ):

        sections = split_sections54(
            hypothesis["track"],
            policy
        )

        for section_id, points in enumerate(
            sections, 1
        ):

            if not supported_section54(points):
                continue

            metrics = track_metrics54(points)

            duration = (
                points[-1]["frame"] -
                points[0]["frame"]
            ) / fps

            if duration <= 0:
                continue

            mean_confidence = float(
                np.mean([
                    p["confidence"]
                    for p in points
                ])
            )

            movement_rate = (
                metrics["movement"] / duration
            )

            # Confidence-weighted image movement.
            # This is not physical ball velocity.

            selection_score = (
                mean_confidence *
                movement_rate /
                diagonal
            )

            candidates.append({

                "hypothesis_rank": hypothesis_rank,

                "section_id": section_id,

                "first_frame": int(
                    points[0]["frame"]
                ),

                "last_frame": int(
                    points[-1]["frame"]
                ),

                "observations": len(points),

                "mean_confidence": mean_confidence,

                "movement_px": float(
                    metrics["movement"]
                ),

                "movement_rate_px_s": float(
                    movement_rate
                ),

                "selection_score": float(
                    selection_score
                ),

                "points": points

            })

    candidates.sort(
        key=lambda r: r["selection_score"],
        reverse=True
    )

    if not candidates:

        return {
            "status": "No supported trajectory",
            "selected_points": [],
            "accepted_bounces": [],
            "section_inventory": []
        }

    selected = candidates[0]

    # Compare against genuinely different temporal
    # sections, rather than duplicate hypotheses.

    selected_frames = {
        p["frame"] for p in selected["points"]
    }

    alternatives = []

    for candidate in candidates[1:]:

        frames = {
            p["frame"] for p in candidate["points"]
        }

        overlap = len(
            frames & selected_frames
        ) / max(1, min(
            len(frames),
            len(selected_frames)
        ))

        if overlap < 0.5:
            alternatives.append(candidate)

    selection_ratio = None

    if alternatives:

        selection_ratio = (
            selected["selection_score"] /
            max(
                alternatives[0]["selection_score"],
                1e-12
            )
        )

    ambiguous = (
        selection_ratio is not None and
        selection_ratio < MIN_SELECTION_RATIO
    )

    points = selected["points"]

    # ========================================================
    # 3. BOUNCE QUALITY GATE
    # ========================================================

    raw_bounces = estimate_bounce54(
        event_id,
        points,
        exact,
        near,
        policy
    )

    point_lookup = {
        int(p["frame"]): p for p in points
    }

    context_frames = max(
        1,
        int(round(CONTEXT_SECONDS * fps))
    )

    accepted = []
    rejected = []

    for bounce in raw_bounces:

        frame = int(
            bounce["candidate_frame"]
        )

        before = point_lookup[
            int(bounce["before_frame"])
        ]

        after = point_lookup[
            int(bounce["after_frame"])
        ]

        current = point_lookup[frame]

        # Count distinct temporal evidence conservatively
        # by excluding flagged repeated observations.

        before_context = [
            p for p in points
            if frame-context_frames
            <= p["frame"] < frame
            and (event_id, p["frame"])
            not in (exact | near)
        ]

        after_context = [
            p for p in points
            if frame < p["frame"]
            <= frame+context_frames
            and (event_id, p["frame"])
            not in (exact | near)
        ]

        incoming_y = float(
            current["y"] - before["y"]
        )

        outgoing_y = float(
            after["y"] - current["y"]
        )

        reasons = []

        if len(before_context) < MIN_CONTEXT_POINTS:

            reasons.append(
                "Insufficient distinct incoming observations"
            )

        if len(after_context) < MIN_CONTEXT_POINTS:

            reasons.append(
                "Insufficient distinct outgoing observations"
            )

        # Conservative image-space check for the
        # currently supported broadcast camera view.

        if not (
            incoming_y >= MIN_VERTICAL_MOVEMENT
            and outgoing_y <= -MIN_VERTICAL_MOVEMENT
        ):

            reasons.append(
                "No supported downward-to-upward reversal"
            )

        if ambiguous:

            reasons.append(
                "Ambiguous trajectory selection"
            )

        result = {

            **bounce,

            "incoming_vertical_displacement":
                incoming_y,

            "outgoing_vertical_displacement":
                outgoing_y,

            "distinct_before_points":
                len(before_context),

            "distinct_after_points":
                len(after_context),

            "rejection_reasons": reasons,

            "physical_contact_verified": False

        }

        if reasons:
            rejected.append(result)
        else:
            accepted.append(result)

    for rank, result in enumerate(accepted, 1):

        result["original_rank"] = result["rank"]

        result["rank"] = rank

    if ambiguous:

        status = "Ambiguous trajectory"

    elif accepted:

        status = "Provisional bounce candidate"

    else:

        status = "Trajectory recovered; bounce unresolved"

    return {

        "status": status,

        "selected_hypothesis":
            selected["hypothesis_rank"],

        "selected_section":
            selected["section_id"],

        "selection_ratio": selection_ratio,

        "selected_points": points,

        "section_inventory": [

            {
                k: v for k, v in row.items()
                if k != "points"
            }

            for row in candidates

        ],

        "accepted_bounces": accepted,

        "rejected_bounces": rejected,

        "automatic_selection": True,

        "physical_contact_verified": False

    }
