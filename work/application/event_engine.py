
import pandas as pd

from format_inference import infer_format_consensus
from innings_inference_v2 import infer_innings_boundaries
from reversal_detector import audit_score_anomalies
from scoreboard_pipeline import build_score_events


EVENT_COLUMNS = [
    "innings",
    "wickets_after",
    "score_before",
    "score_after",
    "refined_timestamp"
]



def cv_duration_aware_consensus(records):

    import math

    # Preserve the existing validator as the first route.

    standard = infer_format_consensus(records)

    if standard.get("inferred_format") is not None:
        return standard

    checks = standard.get("checks", {})

    failed = {
        key for key, passed in checks.items()
        if not passed
    }

    # Only address the confirmed temporal-coverage
    # limitation. Never bypass other failed checks.

    if failed != {"temporal_coverage"}:
        return standard

    if standard.get("global_agreement", 0) < 0.95:
        return standard

    if standard.get("conflicting_windows", 0) != 0:
        return standard

    if not records:
        return standard

    timestamps = [
        float(row["timestamp"])
        for row in records
    ]

    if not all(
        math.isfinite(t)
        for t in timestamps
    ):
        return standard

    start = min(timestamps)
    end = max(timestamps)

    span = end - start

    # Restrict adaptive validation to short clips.

    if not 15 <= span <= 60:
        return standard

    if len(set(timestamps)) < 20:
        return standard

    # Divide the full observation interval into
    # three approximately equal time windows.

    window_size = span / 3.0 + 0.000001

    shifted_records = [
        {
            **row,
            "timestamp": (
                float(row["timestamp"]) - start
            )
        }
        for row in records
    ]

    adaptive = infer_format_consensus(
        shifted_records,
        window_seconds=window_size,
        min_window_support=5,
        min_window_agreement=0.90,
        min_global_agreement=0.95,
        min_supporting_windows=3,
        min_distinct_scores=3
    )

    if adaptive.get("inferred_format") is None:
        return standard

    if adaptive["inferred_format"] != (
        standard["dominant_format"]
    ):
        return standard

    if adaptive["conflicting_windows"] != 0:
        return standard

    evidence = adaptive["evidence_df"]

    supported = evidence[
        evidence["format"]
        == adaptive["inferred_format"]
    ]

    # Require distinct observation timestamps,
    # rather than accepting repeated duplicate rows.

    if supported["timestamp"].nunique() < 20:
        return standard

    for window in range(3):

        observations = supported[
            supported["window"] == window
        ]

        if observations["timestamp"].nunique() < 5:
            return standard

    # Restore original timestamps in diagnostic tables.

    adaptive["evidence_df"] = (
        adaptive["evidence_df"].copy()
    )

    adaptive["evidence_df"]["timestamp"] += start

    adaptive["window_df"] = (
        adaptive["window_df"].copy()
    )

    for column in ["start", "end"]:

        if column in adaptive["window_df"]:

            adaptive["window_df"][column] += start

    adaptive.update({
        "validation_route": "Adaptive short-video consensus",
        "window_seconds": window_size,
        "observation_span_seconds": span,
        "standard_supporting_windows": standard[
            "supporting_windows"
        ]
    })

    print(
        "Adaptive short-video consensus: PASSED",
        flush=True
    )

    return adaptive


def identify_wicket_candidates(records, *, allow_chase_corroboration=False):

    records = sorted(
        records,
        key=lambda r: r["timestamp"]
    )

    consensus = cv_duration_aware_consensus(records)

    score_format = consensus["inferred_format"]

    if score_format is None:

        return {
            "status": "Unsupported or uncertain score format",
            "format": consensus,
            "events": pd.DataFrame(columns=EVENT_COLUMNS)
        }

    innings = infer_innings_boundaries(
        records,
        score_format,
        allow_chase_corroboration=(
            allow_chase_corroboration
            and score_format == "R-W"
        )
    )

    boundaries = innings["proposed_boundaries"]

    anomalies = audit_score_anomalies(
        innings["stable_scores"],
        records,
        boundaries
    )

    # Do not automatically certify reversals.
    # Preserve proposals for review.

    results = build_score_events(
        records,
        score_format=score_format,
        verified_boundaries=boundaries,
        verified_reversals=()
    )


    # Phase 60 temporal score recovery
    from score_recovery import recover_ambiguous_gaps

    improved_records, recovery_audit = (
        recover_ambiguous_gaps(
            records,
            score_format,
            boundaries,
            results
        )
    )

    if recovery_audit:

        results = build_score_events(
            improved_records,
            score_format=score_format,
            verified_boundaries=boundaries,
            verified_reversals=()
        )

    results["score_recovery_audit"] = recovery_audit

    events = results["candidate_events_df"].copy()

    if events.empty:

        events = events.reindex(
            columns=EVENT_COLUMNS + [
                "event_id",
                "event_status"
            ]
        )

    else:

        events["event_id"] = events.apply(
            lambda r:
                f"I{int(r.innings)}_W"
                f"{int(r.wickets_after):02d}",
            axis=1
        )

        events["event_status"] = "Potential wicket"

    return {
        "status": "Candidate analysis complete",
        "format": consensus,
        "innings": innings,
        "boundaries": boundaries,
        "anomalies": anomalies,
        "events": events,
        "details": results
    }
