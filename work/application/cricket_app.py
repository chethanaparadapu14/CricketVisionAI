

if __name__ == "__main__":
    from ocr_runtime_profile import configure_ocr_profile
    configure_ocr_profile()

import sys
import json
import time
import shutil
import hashlib
import importlib.metadata as md

from pathlib import Path
from datetime import datetime


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def analyze_video(video_path, base, output_dir):

    import pandas as pd
    import torch

    inference_device = (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    print("Inference device:", inference_device, flush=True)

    BASE = Path(base)

    VIDEO = Path(video_path)

    OUTPUT = Path(output_dir)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    assert VIDEO.is_file(), "Input video not found"

    sys.path.insert(
        0,
        str(BASE / "pipeline")
    )

    from scoreboard_pipeline import (
        load_models,
        process_cricket_frame,
        scan_video
    )

    from event_engine import identify_wicket_candidates
    from delivery_engine import locate_and_extract
    from tracking_engine import track_deliveries
    from analysis_engine import analyze_deliveries
    from context_engine import extract_context_clips

    started = time.perf_counter()

    current_stage = "Initialization"
    records = []
    integrity = {}
    primary_consensus = {}

    recognition_routes = {
        "combined": "Not attempted",
        "split": "Not attempted",
        "team_aware": "Not attempted"
    }

    def stage(message):

        nonlocal current_stage
        current_stage = message

        print(
            "\n" + "=" * 60,
            flush=True
        )

        print(message, flush=True)

        print("=" * 60, flush=True)

    def finish(status, **details):

        result = {
            "input_video": VIDEO.name,
            "video_sha256": video_hash,
            "status": status,
            "processing_seconds": round(
                time.perf_counter() - started,
                3
            ),
            "results_directory": str(results_dir),
            **details
        }

        from analysis_diagnostics import build_diagnostic

        try:

            result["diagnostics"] = build_diagnostic(
                status=status,
                details=details,
                stage=current_stage,
                records=records,
                consensus=primary_consensus,
                routes=recognition_routes,
                integrity=integrity,
                device=inference_device
            )

        except Exception:

            result["diagnostics"] = {
                "code": "CV-DIAGNOSTIC",
                "severity": "warning",
                "stage": current_stage,
                "message": "Detailed diagnostics unavailable.",
                "recommended_action": "Review server logs.",
                "evidence": {}
            }

        # Phase 115: Publish unified analytical results.

        if result.get("status") == "Candidate analysis complete":

            try:

                from unified_results import publish_unified_results

                unified_path, unified_payload = publish_unified_results(
                    result,
                    results_dir
                )

                result["unified_results"] = {

                    "status": "Published",

                    "schema_version": unified_payload["schema_version"],

                    "path": unified_path.name

                }

                print(
                    "UNIFIED ANALYTICAL RESULTS: PUBLISHED",
                    flush=True
                )

            except Exception as publication_error:

                result["unified_results"] = {

                    "status": "Unavailable",

                    "error": str(publication_error)

                }

                print(

                    "Unified publication warning:",

                    publication_error,

                    flush=True

                )

        else:

            result["unified_results"] = {

                "status": "Not applicable"

            }

        (OUTPUT / "application_result.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8"
        )

        stage("FINAL APPLICATION SUMMARY")

        print(json.dumps(result, indent=2))

        return result

    # -----------------------------------
    # Stage 1: Prepare input
    # -----------------------------------

    stage("STAGE 1 - VIDEO PREPARATION")

    video_hash = sha256(VIDEO)

    local_dir = Path(
        Path(__file__).resolve().parent.parent / "input_cache"
    )

    local_dir.mkdir(exist_ok=True)

    local_video = local_dir / (
        video_hash[:20] + VIDEO.suffix
    )

    if (
        not local_video.exists()
        or sha256(local_video) != video_hash
    ):

        shutil.copy2(VIDEO, local_video)

    assert sha256(local_video) == video_hash

    scorecard_path = (
        BASE / "models/scorecard/best.pt"
    )

    configuration = {
        "video_sha256": video_hash,
        "scorecard_sha256": sha256(scorecard_path),
        "scoreboard_pipeline_sha256": sha256(
            BASE / "pipeline/scoreboard_pipeline.py"
        ),
        "detector": "PP-OCRv6_medium_det",
        "recognizer": "PP-OCRv6_medium_rec",
        "sampling_fps": 2.0,
        "engine": "transformers",
        "device": inference_device,
        "versions": {
            package: md.version(package)
            for package in [
                "ultralytics",
                "paddleocr",
                "paddlex",
                "numpy",
                "torch",
                "transformers",
                "opencv-contrib-python"
            ]
        }
    }

    from scoreboard_pipeline import get_ocr_profile

    configuration.update(
        get_ocr_profile(inference_device)
    )

    print(
        "OCR profile:",
        configuration["ocr_profile"],
        flush=True
    )


    model_id = hashlib.sha256(
        json.dumps(
            configuration,
            sort_keys=True
        ).encode()
    ).hexdigest()

    results_dir = OUTPUT / (
        "results_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    results_dir.mkdir()

    (results_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    print("Input:", VIDEO.name)
    print("Fingerprint verified:", video_hash)

    # -----------------------------------
    # Stage 2: Full-video OCR
    # -----------------------------------


    stage("STAGE 1B - VIDEO INTEGRITY CHECK")

    from video_input_guard import validate_video


    from video_robustness_engine import (
        prepare_video_input
    )

    local_video, integrity = prepare_video_input(
        local_video,
        results_dir / "input_normalization"
    )

    if integrity.get("repair_applied"):

        configuration["effective_video_sha256"] = (
            sha256(local_video)
        )

        configuration["input_normalization"] = (
            "Lossless container repair"
        )

        model_id = hashlib.sha256(
            json.dumps(
                configuration,
                sort_keys=True
            ).encode()
        ).hexdigest()

        print(
            "Automatic video repair: PASSED",
            flush=True
        )



    (results_dir / "video_integrity.json").write_text(
        json.dumps(integrity, indent=2),
        encoding="utf-8"
    )

    configuration["video_integrity_verified"] = (
        integrity["valid"]
    )

    (results_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )

    if not integrity["valid"]:

        print("Video integrity:", integrity["reason"])

        return finish(
            "Invalid or incomplete video",
            processed_samples=0,
            wicket_candidates=None,
            video_integrity_verified=False,
            input_validation_reason=integrity["reason"]
        )

    print("Complete video decoding: PASSED")


    stage("STAGE 2 - CONTINUOUS OCR")

    scorecard_model, ocr = load_models(
        scorecard_path,
        device=inference_device
    )

    def processor(frame):

        return process_cricket_frame(
            frame,
            scorecard_model,
            ocr,
            device=inference_device
        )

    checkpoint = OUTPUT / (
        "ocr_" + model_id[:20] + ".pkl"
    )

    scan = scan_video(
        video_path=local_video,
        checkpoint_path=checkpoint,
        processor=processor,
        model_id=model_id,
        sampling_fps=2.0,
        save_every=25,
        max_samples=None
    )

    records = scan["records"]

    pd.DataFrame(records).to_csv(
        results_dir / "ocr_observations.csv",
        index=False
    )

    if not scan["complete"]:

        return finish(
            "Incomplete OCR scan",
            processed_samples=len(records)
        )

    # Release OCR models before tracking.

    del processor, scorecard_model, ocr

    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -----------------------------------
    # Stage 3: Wicket identification
    # -----------------------------------

    stage("STAGE 3 - WICKET IDENTIFICATION")

    from score_semantics import recognize_combined_scoreboard

    event_result, score_selection_audit = (
        recognize_combined_scoreboard(records)
    )

    (results_dir / "score_selection_audit.json").write_text(
        json.dumps(
            score_selection_audit,
            indent=2,
            default=str
        )
    )

    innings_candidates = event_result.get(
        "innings", {}
    ).get("candidates_df")

    chase_audit = (
        innings_candidates.attrs.get(
            "chase_corroboration_audit", []
        )
        if innings_candidates is not None
        else []
    )

    (results_dir / "innings_chase_audit.json").write_text(
        json.dumps(
            chase_audit,
            indent=2,
            default=str
        )
    )

    primary_consensus = event_result.get("format", {})

    recognition_routes["combined"] = event_result["status"]


    if event_result["status"] == "Unsupported or uncertain score format":

        from split_scoreboard_support import (
            attempt_split_fallback
        )

        fallback = attempt_split_fallback(
            local_video,
            records,
            inference_device,
            OUTPUT,
            results_dir,
            model_id
        )

        recognition_routes["split"] = (
            "Accepted"
            if fallback is not None
            else "No accepted result"
        )

        if fallback is not None:

            event_result = fallback

            configuration["scoreboard_adapter"] = (
                "Split scoreboard"
            )

            configuration["score_source"] = (
                "Automatic split scoreboard fallback"
            )

            configuration["split_adapter_sha256"] = sha256(
                Path(__file__).with_name(
                    "split_scoreboard_adapter.py"
                )
            )

            configuration["split_support_sha256"] = sha256(
                Path(__file__).with_name(
                    "split_scoreboard_support.py"
                )
            )

            (results_dir / "configuration.json").write_text(
                json.dumps(configuration, indent=2)
            )

            print("Split scoreboard temporal validation: PASSED")

            import gc

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()




    # Phase 96 - Team-aware scoreboard fallback

    if event_result["status"] == "Unsupported or uncertain score format":

        from split_scoreboard_support import split_route_evidence

        split_eligible = bool(
            split_route_evidence(records)["eligible"]
        )

        recognition_routes["split_eligible"] = split_eligible

        if split_eligible:
            recognition_routes["team_aware"] = (
                "Bypassed by existing split routing"
            )

        if not split_eligible:

            from team_aware_scoreboard import team_aware_fallback

            team_result = team_aware_fallback(records)

            recognition_routes["team_aware"] = (
                "Accepted"
                if team_result is not None
                else "No accepted result"
            )

            if team_result is not None:

                event_result = team_result

                configuration["scoreboard_adapter"] = (
                    "Team-aware scoreboard"
                )

                configuration["team_adapter_sha256"] = sha256(
                    Path(__file__).with_name(
                        "team_aware_scoreboard.py"
                    )
                )

                (results_dir / "configuration.json").write_text(
                    json.dumps(configuration, indent=2)
                )

                print(
                    "Team-aware scoreboard: ACTIVATED",
                    flush=True
                )

    # Phase 95 - Conservative terminal wicket recovery

    from terminal_recovery_engine import (
        apply_terminal_recovery
    )

    event_result = apply_terminal_recovery(
        event_result,
        local_video,
        inference_device,
        results_dir / "terminal_recovery"
    )

    events = event_result["events"]

    events.to_csv(
        results_dir / "wicket_candidates.csv",
        index=False
    )

    if event_result["status"] != (
        "Candidate analysis complete"
    ):

        return finish(
            event_result["status"],
            processed_samples=len(records),
            wicket_candidates=None
        )

    boundaries = event_result["boundaries"]

    normalized_ocr = (
        event_result["details"]["corrected_df"]
    )

    normalized_ocr.to_csv(
        results_dir / "normalized_ocr.csv",
        index=False
    )

    event_result["innings"]["candidates_df"].to_csv(
        results_dir / "innings_candidates.csv",
        index=False
    )

    event_result["anomalies"]["anomalies_df"].to_csv(
        results_dir / "score_anomalies.csv",
        index=False
    )


    # Phase 60 recovery evidence

    recovery_rows = event_result[
        "details"
    ].get("score_recovery_audit", [])

    pd.DataFrame(
        recovery_rows,
        columns=[
            "timestamp",
            "score",
            "support",
            "original_status",
            "reason"
        ]
    ).to_csv(
        results_dir / "score_recovery_audit.csv",
        index=False
    )

    print(
        "Recovered score states:",
        len(recovery_rows)
    )

    print("Innings boundaries:", boundaries)

    print("Potential wickets:", len(events))

    if events.empty:

        return finish(
            "No supported wicket candidates",
            wicket_candidates=0
        )

    # -----------------------------------
    # Stage 4: Delivery extraction
    # -----------------------------------

    stage("STAGE 4 - DELIVERY EXTRACTION")

    config = json.loads(
        (BASE / "pipeline/config.json").read_text()
    )

    delivery = locate_and_extract(
        video_path=local_video,
        normalized_ocr=normalized_ocr,
        events=events,
        boundaries=boundaries,
        config=config,
        output_dir=results_dir / "delivery_clips"
    )

    for key, value in delivery.items():

        if isinstance(value, pd.DataFrame):

            value.to_csv(
                results_dir / f"{key}.csv",
                index=False
            )

    refined = delivery["refined"]

    extracted = delivery["extracted"]

    extracted_count = (
        int((extracted["status"] == "Success").sum())
        if extracted is not None
        and not extracted.empty
        else 0
    )

    if refined.empty:

        return finish(
            "Wicket candidates found; localization unavailable",
            wicket_candidates=len(events),
            localized_deliveries=0
        )

    # -----------------------------------
    # Stage 5: Fresh tracking
    # -----------------------------------

    stage("STAGE 5 - FRESH BALL AND PITCH TRACKING")

    tracking = track_deliveries(
        BASE,
        results_dir,
        refined,
        local_video
    )

    # -----------------------------------
    # Stage 6: Delivery analysis
    # -----------------------------------


    # Phase 63 automatic track recovery

    from recovery_engine import recover_tracks

    tracking, recovery_audit = recover_tracks(
        BASE,
        results_dir,
        refined,
        local_video,
        events,
        delivery["plan"],
        tracking
    )

    import os as _native_engine_os
    if _native_engine_os.environ.get("CV_NATIVE_V19") == "1":
        from advanced_tracking_engine import run_advanced_tracking
        print('ADVANCED NATIVE TRACKING V1.9', flush=True)
        run_advanced_tracking(BASE, results_dir, refined, local_video)


    print("\nAUTOMATIC TRACK RECOVERY")

    print(
        recovery_audit.to_string(index=False)
    )

    stage("STAGE 6 - DELIVERY ANALYSIS")

    analysis_dir = results_dir / "delivery_analysis"

    analysis_dir.mkdir(exist_ok=True)

    analysis, bounces = analyze_deliveries(
        tracking["points"],
        tracking["detections"],
        tracking["summary"],
        tracking["width"],
        tracking["height"],
        tracking["fps"]
    )

    analysis.to_csv(
        analysis_dir / "delivery_analysis.csv",
        index=False
    )

    bounces.to_csv(
        analysis_dir / "bounce_candidates.csv",
        index=False
    )

    # -----------------------------------
    # Stage 7: Context clips
    # -----------------------------------


    # Phase 68 integrated quality analysis

    stage("STAGE 6B - ASSOCIATION AND GEOMETRY")

    from quality_engine import analyze_quality

    quality_counts, association, geometry = analyze_quality(
        local_video,
        events,
        normalized_ocr,
        tracking,
        bounces,
        analysis_dir / "quality_review"
    )

    print(json.dumps(quality_counts, indent=2))

    stage("STAGE 7 - WICKET CONTEXT CLIPS")

    contexts = extract_context_clips(
        analysis_dir,
        refined,
        tracking["points"],
        events,
        tracking["info"],
        tracking["fps"],
        local_video
    )

    return finish(
        "Candidate analysis complete",
        processed_samples=len(records),
        inferred_format=event_result[
            "format"
        ]["inferred_format"],
        innings_boundaries=boundaries,
        scoreboard_adapter=event_result.get(
            "scoreboard_adapter", "Combined scoreboard"
        ),
        wicket_candidates=len(events),
        localized_deliveries=len(refined),
        extracted_delivery_clips=extracted_count,
        tracked_deliveries=int(
            (
                tracking["summary"]["track_points"] > 0
            ).sum()
        ),
        ball_observations=len(tracking["points"]),
        bounce_candidates=len(bounces),
        pitch_supported_candidates=int(
            bounces["pitch_supported"].sum()
        ),
        context_clips=int(
            (contexts["status"] == "Success").sum()
        ),
        **quality_counts,
        verified_wickets=None,
        verified_bounces=None,
        calibrated_line_length=False,
        visual_validation="Required"
    )


if __name__ == "__main__":

    analyze_video(
        video_path=sys.argv[1],
        base=sys.argv[2],
        output_dir=sys.argv[3]
    )
