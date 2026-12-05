
import csv
import json
import math

from pathlib import Path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def read_csv(path):

    with Path(path).open(
        encoding="utf-8",
        newline=""
    ) as handle:

        return list(csv.DictReader(handle))


def clean_json(value):

    if isinstance(value, float):

        return value if math.isfinite(value) else None

    if isinstance(value, dict):

        return {
            k: clean_json(v)
            for k, v in value.items()
        }

    if isinstance(value, list):

        return [clean_json(v) for v in value]

    return value


def index_events(rows):

    indexed = {}

    for row in rows:

        event_id = str(row["event_id"])

        if event_id in indexed:

            raise ValueError(
                f"Duplicate event: {event_id}"
            )

        indexed[event_id] = row

    return indexed


def build_unified_results(application_result, results_dir):

    root = Path(results_dir)

    refined = read_csv(
        root / "refined.csv"
    )

    index_events(refined)

    legacy_rows = read_csv(

        root /
        "phase57_tracking/fresh_tracking_summary.csv"

    )

    legacy_index = index_events(legacy_rows)

    status_file = root / "native_v19_status.json"

    report_file = root / "native_v19/report.json"

    advanced_status = (
        read_json(status_file)
        if status_file.is_file()
        else {}
    )

    advanced_report = {}

    if (

        advanced_status.get("status") ==
        "Experimental analysis completed"

        and report_file.is_file()

    ):

        advanced_report = read_json(report_file)

    advanced_rows = advanced_report.get(
        "events", []
    )

    index_events(advanced_rows)

    advanced_index = {}

    for index, row in enumerate(advanced_rows, 1):

        advanced_index[str(row["event_id"])] = (
            index, row
        )

    events = []

    for row in refined:

        event_id = str(row["event_id"])

        legacy = legacy_index.get(event_id)

        event = {

            "event_id": event_id,

            "localization": {

                "start_seconds": float(
                    row["refined_start"]
                ),

                "end_seconds": float(
                    row["refined_end"]
                )

            },

            "legacy": {

                "fresh_observations": (

                    int(float(legacy["track_points"]))

                    if legacy is not None else None

                ),

                "status": (

                    legacy.get("status")

                    if legacy is not None
                    else "Unavailable"

                )

            },

            "advanced": {

                "status": "Unavailable",

                "observations": None,

                "trajectory": [],

                "provisional_bounces": [],

                "rejected_bounces": [],

                "physical_contact_verified": False

            }

        }

        if event_id in advanced_index:

            index, advanced = advanced_index[event_id]

            relative = (
                Path("native_v19") /
                f"event_{index:04d}"
            )

            result_file = (
                root / relative /
                "trajectory_result.json"
            )

            event["advanced"]["status"] = (
                advanced["status"]
            )

            if advanced["status"] == (
                "Advanced analysis unavailable"
            ):

                event["advanced"]["error"] = (
                    advanced.get("error")
                )

            else:

                result = read_json(result_file)

                event_summary = read_json(
                    root / relative / "summary.json"
                )

                assert str(
                    event_summary["event_id"]
                ) == event_id

                points = result["selected_points"]

                bounces = result["accepted_bounces"]

                assert len(points) == (
                    advanced["retained_points"]
                )

                frames = [
                    int(p["frame"])
                    for p in points
                ]

                assert frames == sorted(set(frames))

                for point in points:

                    assert all(
                        math.isfinite(float(point[k]))
                        for k in ["x", "y", "confidence"]
                    )

                for bounce in bounces:

                    assert int(
                        bounce["candidate_frame"]
                    ) in frames

                top_frame = (
                    int(bounces[0]["candidate_frame"])
                    if bounces else None
                )

                assert top_frame == (
                    advanced["provisional_bounce_frame"]
                )

                event["advanced"].update({

                    "observations": len(points),

                    "trajectory": points,

                    "provisional_bounces": bounces,

                    "rejected_bounces": result.get(
                        "rejected_bounces", []
                    ),

                    "top_provisional_bounce_frame":
                        top_frame,

                    "coordinate_system":
                        "Original image pixels",

                    "selection_ratio": result.get(
                        "selection_ratio"
                    ),

                    "source_start_frame":
                        advanced["source_start_frame"],

                    "source_end_frame_exclusive":
                        advanced[
                            "source_end_frame_exclusive"
                        ],

                    "processing_seconds":
                        advanced["processing_seconds"],

                    "evidence_directory":
                        relative.as_posix()

                })

        events.append(event)

    # Never count legacy observations as advanced ones.

    available = [

        event["advanced"]

        for event in events

        if event["advanced"]["observations"] is not None

    ]

    payload = {

        "schema_version": "1.0",

        "application": "CricketVision AI V1.9",

        "analysis_status": application_result["status"],

        "source": {

            "video": application_result.get("input_video"),

            "sha256": application_result.get("video_sha256"),

            "fps": advanced_report.get("fps"),

            "width": advanced_report.get("width"),

            "height": advanced_report.get("height")

        },

        "scoreboard": {

            "processed_samples":
                application_result.get("processed_samples"),

            "format":
                application_result.get("inferred_format"),

            "adapter":
                application_result.get("scoreboard_adapter"),

            "innings_boundaries":
                application_result.get("innings_boundaries"),

            "wicket_candidates":
                application_result.get("wicket_candidates")

        },

        "summary": {

            "localized_deliveries": len(events),

            "legacy_observations":
                application_result.get("ball_observations"),

            "advanced_observations": (

                sum(
                    row["observations"]
                    for row in available
                )

                if available else None

            ),

            "advanced_events_available": len(available),

            "advanced_events_unavailable":
                len(events) - len(available),

            "advanced_trajectories": (

                sum(
                    row["observations"] > 0
                    for row in available
                )

                if available else None

            ),

            "advanced_provisional_bounces": (

                sum(
                    len(row["provisional_bounces"])
                    for row in available
                )

                if available else None

            ),

            "context_clips":
                application_result.get("context_clips"),

            "processing_seconds":
                application_result.get("processing_seconds")

        },

        "advanced_engine": {

            "status": advanced_status.get(
                "status", "Not enabled"
            ),

            "device": advanced_report.get("device"),

            "experimental": True

        },

        "legacy_quality": {

            "score_compatible_tracks":
                application_result.get(
                    "score_compatible_tracks"
                ),

            "score_association_conflicts":
                application_result.get(
                    "score_association_conflicts"
                ),

            "geometry_review_candidates":
                application_result.get(
                    "geometry_review_candidates"
                ),

            "conditional_measurements":
                application_result.get(
                    "conditional_measurements"
                ),

            "verified_physical_measurements":
                application_result.get(
                    "verified_physical_measurements"
                ),

            "engine": "Legacy analysis"

        },

        "events": events,

        "validation": {

            "advanced_geometry_available": False,

            "physical_bounce_accuracy_verified": False,

            "independent_accuracy_verified": False,

            "production_approved": False

        }

    }

    return clean_json(payload)


def publish_unified_results(application_result, results_dir):

    root = Path(results_dir)

    payload = build_unified_results(
        application_result,
        root
    )

    destination = root / "unified_results.json"

    temporary = root / "unified_results.json.tmp"

    temporary.write_text(

        json.dumps(
            payload,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"

    )

    temporary.replace(destination)

    return destination, payload
