
"""Evidence-based reporting without changing AI decisions."""


def build_diagnostic(
    status,
    details,
    stage="",
    records=None,
    consensus=None,
    routes=None,
    integrity=None,
    device=None
):

    records = records or []
    consensus = consensus or {}
    routes = routes or {}
    integrity = integrity or {}

    detected = sum(
        str(r.get("scorecard_detected")).lower() == "true"
        for r in records
    )

    parsed = sum(
        r.get("raw_score") not in (None, "")
        for r in records
    )

    evidence = {
        "processed_samples": details.get(
            "processed_samples", len(records)
        ),
        "scorecard_positive_samples": detected,
        "raw_score_samples": parsed,
        "recognition_routes": dict(routes)
    }

    for key in [
        "inferred_format",
        "dominant_format",
        "global_agreement",
        "supporting_windows",
        "conflicting_windows",
        "distinct_scores"
    ]:

        value = consensus.get(key)

        if value is not None:

            if isinstance(value, str):
                evidence[key] = value

            elif key == "global_agreement":
                evidence[key] = float(value)

            else:
                evidence[key] = int(value)

    checks = consensus.get("checks", {})

    evidence["failed_primary_checks"] = [
        name for name, passed in checks.items()
        if not bool(passed)
    ]

    if integrity:

        evidence["video_integrity_verified"] = bool(
            integrity.get("valid")
        )

        evidence["repair_attempted"] = bool(
            integrity.get("repair_attempted")
        )

        evidence["repair_applied"] = bool(
            integrity.get("repair_applied")
        )

        for key in ["declared_frames", "decoded_frames"]:

            if integrity.get(key) is not None:

                evidence[key] = int(integrity[key])

    for key in [
        "wicket_candidates",
        "localized_deliveries",
        "tracked_deliveries",
        "ball_observations",
        "bounce_candidates",
        "verified_physical_measurements"
    ]:

        if details.get(key) is not None:

            evidence[key] = int(details[key])

    code = "CV-UNKNOWN"
    severity = "warning"

    message = (
        "Analysis status requires further review."
    )

    action = (
        "Review the saved diagnostic evidence."
    )

    if status == "Invalid or incomplete video":

        code = "CV-001"
        severity = "error"

        message = (
            integrity.get("reason")
            or details.get("input_validation_reason")
            or "Video integrity validation failed."
        )

        action = (
            "Upload a complete, undamaged video. "
            "No wicket count has been established."
        )

    elif status == "Incomplete OCR scan":

        code = "CV-013"

        message = (
            "The scoreboard scan did not finish."
        )

        action = (
            "Check runtime availability and processing logs "
            "before attempting analysis again."
        )

    elif status == "Unsupported or uncertain score format":

        if detected == 0:

            code = "CV-002"

            message = (
                "No scoreboard-positive samples were reported."
            )

            action = (
                "Check that the footage contains a visible "
                "broadcast scoreboard."
            )

        elif parsed == 0:

            code = "CV-003"

            message = (
                "Scoreboard regions were detected, but no "
                "raw scores were extracted."
            )

            action = (
                "Use footage with readable scoreboard text."
            )

        else:

            code = "CV-004"

            message = (
                "Score observations are available, but none "
                "of the attempted recognition routes "
                "established a supported result."
            )

            action = (
                "Review the recognition-route evidence and "
                "score-format checks. Do not interpret an "
                "unavailable wicket count as zero wickets."
            )

    elif status == "No supported wicket candidates":

        code = "CV-007"
        severity = "info"

        message = (
            "No sufficiently supported wicket candidates "
            "were established."
        )

        action = (
            "Review the footage and score transitions. "
            "This does not prove that no wickets occurred."
        )

    elif status == (
        "Wicket candidates found; localization unavailable"
    ):

        code = "CV-008"

        message = (
            "Wicket candidates are available, but their "
            "bowling deliveries could not be localized reliably."
        )

        action = (
            "Review the candidate timestamps. "
            "Unsupported trajectories remain unavailable."
        )

    elif status == "Candidate analysis complete":

        wickets = details.get("wicket_candidates")
        localized = details.get("localized_deliveries")
        tracked = details.get("tracked_deliveries")

        partial = (
            wickets is not None
            and (
                (
                    localized is not None
                    and localized < wickets
                )
                or (
                    tracked is not None
                    and tracked < wickets
                )
            )
        )

        if partial:

            code = "CV-PARTIAL"
            severity = "warning"

            message = (
                "Candidate analysis completed with partial "
                "delivery localization or tracking coverage."
            )

        else:

            code = "CV-COMPLETE"
            severity = "info"

            message = (
                "Candidate analysis completed."
            )

        action = (
            "Review candidate wickets, available trajectories "
            "and conditional measurements. Independent "
            "visual verification is still required."
        )

    return {
        "schema_version": 1,
        "code": code,
        "severity": severity,
        "stage": stage,
        "device": device,
        "message": str(message),
        "recommended_action": action,
        "evidence": evidence
    }
