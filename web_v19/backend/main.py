
import os
import json

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse


def create_app(results_dir, source_video):

    root = Path(results_dir).resolve()
    video = Path(source_video).resolve()

    app = FastAPI(
        title="CricketVision AI API",
        version="1.9.0"
    )

    def load_results():

        path = root / "unified_results.json"

        if not path.is_file():
            raise HTTPException(
                status_code=503,
                detail="Analytical results unavailable"
            )

        try:

            data = json.loads(
                path.read_text(encoding="utf-8")
            )

            if data.get("schema_version") != "1.0":
                raise ValueError("Unsupported schema")

            return data

        except (ValueError, OSError):

            raise HTTPException(
                status_code=503,
                detail="Unable to read analytical results"
            )

    def get_delivery(event_id):

        data = load_results()

        for event in data["events"]:

            if event["event_id"] == event_id:
                return event

        raise HTTPException(
            status_code=404,
            detail="Delivery not found"
        )

    @app.get("/api/health")
    def health():

        return {
            "status": "ok",
            "application": "CricketVision AI",
            "version": "1.9.0",
            "mode": "saved-analysis",
            "results_available": (
                root / "unified_results.json"
            ).is_file(),
            "live_analysis_enabled": False
        }

    @app.get("/api/results")
    def results():

        return load_results()

    @app.get("/api/summary")
    def summary():

        data = load_results()

        return {
            "source": data["source"],
            "scoreboard": data["scoreboard"],
            "summary": data["summary"],
            "validation": data["validation"]
        }

    @app.get("/api/deliveries")
    def deliveries():

        data = load_results()

        return [
            {
                "event_id": event["event_id"],
                "localization": event["localization"],
                "legacy": event["legacy"],
                "advanced_status":
                    event["advanced"]["status"],
                "advanced_observations":
                    event["advanced"]["observations"],
                "top_provisional_bounce_frame":
                    event["advanced"].get(
                        "top_provisional_bounce_frame"
                    )
            }
            for event in data["events"]
        ]

    @app.get("/api/deliveries/{event_id}")
    def delivery(event_id: str):

        return get_delivery(event_id)

    @app.get("/api/deliveries/{event_id}/trajectory")
    def trajectory(event_id: str):

        from web_v19.backend.camera_trajectory import make_trail

        event = get_delivery(event_id)

        source = load_results()["source"]

        aligned = make_trail(
            video,
            event,
            int(source["width"]),
            int(source["height"])
        )

        return {**event["advanced"], **aligned}

    @app.get("/api/deliveries/{event_id}/bounce-frame")
    def bounce_frame(event_id: str):
        from web_v19.backend.assisted_frame import selected_bounce_frame
        return selected_bounce_frame(load_results(), video, event_id)

    @app.get("/api/deliveries/{event_id}/context")
    def context_video(event_id: str):

        get_delivery(event_id)

        clips = (
            root / "delivery_analysis/context_clips"
        ).resolve()

        path = (
            clips / f"{event_id}_context.mp4"
        ).resolve()

        if (
            not path.is_relative_to(clips)
            or not path.is_file()
        ):

            raise HTTPException(
                status_code=404,
                detail="Context clip unavailable"
            )

        return FileResponse(
            path,
            media_type="video/mp4"
        )

    @app.get("/api/video")
    def source_video_file():

        if not video.is_file():

            raise HTTPException(
                status_code=404,
                detail="Source video unavailable"
            )

        return FileResponse(
            video,
            media_type="video/mp4"
        )

    @app.get("/api/export")
    def export_results():

        load_results()

        return FileResponse(
            root / "unified_results.json",
            media_type="application/json",
            filename="CricketVision_Analysis.json"
        )

    return app


def app_from_env():

    return create_app(
        os.environ["CV_RESULTS_DIR"],
        os.environ["CV_SOURCE_VIDEO"]
    )
