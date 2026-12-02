
import pandas as pd

from association_engine import validate_associations
from temporal_geometry import estimate_temporal


def analyze_quality(
    video_path,
    events,
    normalized_ocr,
    tracking,
    bounces,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    association = validate_associations(
        events,
        tracking["summary"],
        normalized_ocr
    )

    association.to_csv(
        output_dir / "association_audit.csv",
        index=False
    )

    review = bounces.merge(
        association[
            [
                "event_id",
                "association_status",
                "geometry_status"
            ]
        ],
        on="event_id",
        how="left"
    )

    # Reject ambiguous multiple-bounce events.

    supported_count = (
        review.groupby("event_id")[
            "pitch_supported"
        ].transform("sum")
    )

    review["eligible_for_geometry_review"] = (
        review["pitch_supported"].eq(True)
        &
        review["geometry_status"].eq(
            "Geometry review eligible"
        )
        &
        supported_count.eq(1)
    )

    review.to_csv(
        output_dir / "bounce_review.csv",
        index=False
    )

    if review.empty:

        geometry = pd.DataFrame(
            columns=[
                "event_id",
                "frame_index",
                "eligible",
                "proposals",
                "supporting_frames",
                "distance_if_contact_m",
                "lateral_offset_if_contact_m",
                "provisional_length",
                "geometry_status",
                "calibration_verified",
                "ground_contact_verified"
            ]
        )

    else:

        geometry = estimate_temporal(
            video_path,
            review,
            tracking["detections"],
            output_dir / "geometry_images"
        )

    geometry.to_csv(
        output_dir / "geometry_estimates.csv",
        index=False
    )

    counts = {
        "score_compatible_tracks": int(
            association.association_status.eq(
                "Score association compatible"
            ).sum()
        ),
        "score_association_conflicts": int(
            association.association_status.eq(
                "Score association conflict"
            ).sum()
        ),
        "geometry_review_candidates": int(
            review.eligible_for_geometry_review.sum()
        ),
        "conditional_measurements": int(
            geometry.distance_if_contact_m.notna().sum()
        ),
        "multi_frame_measurements": int(
            geometry.geometry_status.eq(
                "Multi-frame conditional estimate"
            ).sum()
        ),
        "verified_physical_measurements": 0
    }

    return counts, association, geometry
