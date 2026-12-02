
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


def identify_wicket_candidates(records):

    records = sorted(
        records,
        key=lambda r: r["timestamp"]
    )

    consensus = infer_format_consensus(records)

    score_format = consensus["inferred_format"]

    if score_format is None:

        return {
            "status": "Unsupported or uncertain score format",
            "format": consensus,
            "events": pd.DataFrame(columns=EVENT_COLUMNS)
        }

    innings = infer_innings_boundaries(
        records,
        score_format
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
