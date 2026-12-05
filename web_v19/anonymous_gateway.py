
from fastapi import FastAPI, Request
from fastapi.responses import (
    JSONResponse, StreamingResponse
)

from collections import deque

import asyncio
import secrets
import httpx
import json
import time
import re

app = FastAPI(
    docs_url=None,
    redoc_url=None,
    openapi_url=None
)


import os
import sqlite3
from pathlib import Path

BASE = "http://127.0.0.1:" + os.environ.get(
    "CV_FRONTEND_PORT", "5173"
)


COOKIE = "__Host-cv_session"

MAX_BYTES = 256 * 1024 * 1024

SESSION_SECONDS = 8 * 60 * 60


state_path = Path(os.environ["CV_PUBLIC_STATE"])

state_path.parent.mkdir(
    parents=True, exist_ok=True
)

database = sqlite3.connect(
    str(state_path),
    isolation_level=None
)

os.chmod(state_path, 0o600)

database.execute("""
CREATE TABLE IF NOT EXISTS state (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY(namespace, key)
)
""")


class PersistentMap:

    def __init__(self, namespace):

        self.namespace = namespace

    def get(self, key, default=None):

        row = database.execute(
            "SELECT value FROM state "
            "WHERE namespace=? AND key=?",
            (self.namespace, key)
        ).fetchone()

        return json.loads(row[0]) if row else default

    def __setitem__(self, key, value):

        database.execute(
            "INSERT OR REPLACE INTO state "
            "VALUES (?, ?, ?)",
            (
                self.namespace,
                key,
                json.dumps(value)
            )
        )

    def pop(self, key, default=None):

        value = self.get(key, default)

        database.execute(
            "DELETE FROM state "
            "WHERE namespace=? AND key=?",
            (self.namespace, key)
        )

        return value

    def items(self):

        rows = database.execute(
            "SELECT key, value FROM state "
            "WHERE namespace=?",
            (self.namespace,)
        ).fetchall()

        return [
            (key, json.loads(value))
            for key, value in rows
        ]

    def __len__(self):

        return database.execute(
            "SELECT COUNT(*) FROM state "
            "WHERE namespace=?",
            (self.namespace,)
        ).fetchone()[0]


class PersistentUploadQueue(deque):

    def __init__(self):

        self.store = PersistentMap("quota")

        super().__init__(
            self.store.get("uploads", [])
        )

    def append(self, value):

        super().append(value)

        self.store["uploads"] = list(self)

    def popleft(self):

        value = super().popleft()

        self.store["uploads"] = list(self)

        return value


sessions = PersistentMap("sessions")

owners = PersistentMap("owners")

analysis_metadata = PersistentMap("analysis_metadata")


uploads = PersistentUploadQueue()

session_uploads = PersistentMap("session_uploads")


upload_lock = asyncio.Lock()


def error(message, status):

    return JSONResponse(
        {"detail": message},
        status_code=status
    )


def empty_results():

    return {
        "schema_version": "1.9",
        "application": "CricketVision AI",
        "analysis_status": "Upload a video to begin",
        "source": {
            "video": "",
            "sha256": "",
            "fps": 0,
            "width": 0,
            "height": 0
        },
        "scoreboard": {
            "processed_samples": 0,
            "format": "",
            "adapter": "",
            "innings_boundaries": [],
            "wicket_candidates": []
        },
        "summary": {
            "localized_deliveries": 0,
            "legacy_observations": 0,
            "advanced_observations": 0,
            "advanced_events_available": 0,
            "advanced_events_unavailable": 0,
            "advanced_trajectories": 0,
            "advanced_provisional_bounces": 0,
            "context_clips": 0,
            "processing_seconds": 0
        },
        "advanced_engine": {},
        "legacy_quality": {},
        "events": [],
        "validation": {
            "advanced_geometry_available": False,
            "physical_bounce_accuracy_verified": False,
            "independent_accuracy_verified": False,
            "production_approved": False
        }
    }


@app.api_route(
    "/{path:path}",
    methods=["GET", "HEAD", "POST"]
)
async def gateway(path: str, request: Request):

    now = time.time()

    sid = request.cookies.get(COOKIE, "")

    valid = sessions.get(sid, 0) > now

    fresh = False

    if not path and request.method == "GET":

        if not valid:

            for key, expiry in list(sessions.items()):

                if expiry <= now:
                    sessions.pop(key, None)

            if len(sessions) >= 1000:

                return error(
                    "Session capacity reached", 503
                )

            sid = secrets.token_urlsafe(32)

            sessions[sid] = now + SESSION_SECONDS

            fresh = True

            valid = True

    static = (
        not path
        or re.fullmatch(
            r"assets/[A-Za-z0-9_.-]+", path
        )
        or path in {
            "favicon.ico", "vite.svg"
        }
    )

    if not valid and not static:

        return error(
            "Open the website first", 401
        )

    if request.method == "POST":

        if request.headers.get(
            "sec-fetch-site"
        ) not in {
            None, "none", "same-origin"
        }:

            return error(
                "Cross-origin request denied", 403
            )


    if path == "api/history" and request.method == "GET":

        entries = []

        for job_id, owner in owners.items():

            if owner != sid:
                continue

            metadata = analysis_metadata.get(job_id, {})

            entries.append({
                "job_id": job_id,
                "filename": metadata.get(
                    "filename", "Analysis " + job_id[:8]
                ),
                "created_at": metadata.get("created_at", 0),
                "upload_bytes": metadata.get("upload_bytes", 0)
            })

        entries.sort(
            key=lambda item: item["created_at"],
            reverse=True
        )

        entries = entries[:50]

        async with httpx.AsyncClient(
            timeout=10,
            trust_env=False
        ) as client:

            async def get_status(item):

                try:

                    response = await client.get(
                        BASE + "/api/jobs/" + item["job_id"]
                    )

                    if response.status_code == 200:

                        payload = response.json()

                        item["status"] = payload.get(
                            "status", "unknown"
                        )

                        item["current_stage"] = payload.get(
                            "current_stage"
                        )

                        item["results_available"] = payload.get(
                            "results_available", False
                        )

                    else:

                        item["status"] = "unavailable"
                        item["results_available"] = False

                except httpx.HTTPError:

                    item["status"] = "unavailable"
                    item["results_available"] = False

                return item

            entries = await asyncio.gather(
                *(get_status(item) for item in entries)
            )

        return JSONResponse(
            {"analyses": entries},
            headers={"Cache-Control": "no-store"}
        )

    removal = re.fullmatch(
        r"api/history/([a-f0-9]{32})/remove",
        path
    )

    if removal and request.method == "POST":

        job_id = removal.group(1)

        if owners.get(job_id) != sid:

            return error("Analysis not found", 404)

        async with httpx.AsyncClient(
            timeout=10,
            trust_env=False
        ) as client:

            response = await client.get(
                BASE + "/api/jobs/" + job_id
            )

        if response.status_code != 200:

            return error("Analysis unavailable", 409)

        if response.json().get("status") in {
            "uploading", "queued", "running"
        }:

            return error(
                "Cannot remove an active analysis", 409
            )

        # Revoke browser access without deleting backend files.
        # Physical data cleanup is a separate retention task.

        owners.pop(job_id, None)
        analysis_metadata.pop(job_id, None)

        return JSONResponse({"removed": True})


    if path == "api/results":

        return JSONResponse(empty_results())

    if path == "api/summary":

        return JSONResponse(
            empty_results()["summary"]
        )

    if path == "api/deliveries":

        return JSONResponse([])

    if path == "api/health":

        return JSONResponse({
            "status": "ok",
            "application": "CricketVision AI",
            "mode": "anonymous-live-analysis",
            "results_available": False,
            "live_analysis_enabled": True
        })

    if path == "analytics/pitch/saved":

        return JSONResponse({
            "status": "completed",
            "positions": [],
            "calibration_cases": 0,
            "calibration_verified": False,
            "ground_contact_verified": False,
            "heatmap_available": False,
            "source_sha256": ""
        })

    # Fresh uploads are limited to one per session
    # per five minutes and six globally per hour.

    if path == "api/jobs" and request.method == "POST":

        try:

            size = int(
                request.headers.get("content-length", "0")
            )

        except ValueError:

            return error("Invalid upload size", 400)

        if size <= 0 or size > MAX_BYTES:

            return error(
                "Upload must be between 1 byte and 256 MiB",
                413
            )

        if request.headers.get(
            "content-type", ""
        ).split(";")[0] not in {
            "video/mp4", "application/octet-stream"
        }:

            return error("MP4 video required", 415)

        async with upload_lock:

            now = time.time()

            while uploads and now - uploads[0] >= 3600:

                uploads.popleft()

            if len(uploads) >= 6:

                return error(
                    "Hourly demo upload limit reached", 429
                )

            previous = session_uploads.get(
                sid, float("-inf")
            )

            if now - previous < 300:

                return error(
                    "Please wait before another upload", 429
                )

            async with httpx.AsyncClient(
                timeout=httpx.Timeout(
                    300, connect=5
                ),
                trust_env=False
            ) as client:

                response = await client.post(
                    BASE + "/api/jobs",
                    headers={
                        "content-type":
                            request.headers["content-type"],
                        "content-length": str(size)
                    },
                    content=request.stream()
                )

            payload = response.json()

            if response.status_code == 202:

                job_id = payload["job_id"]

                owners[job_id] = sid

                from urllib.parse import unquote

                filename = unquote(
                    request.headers.get("x-cv-filename", "")
                )

                filename = filename.replace(chr(92), "/")
                filename = filename.split("/")[-1]
                filename = "".join(
                    c for c in filename if c.isprintable()
                )[:120]

                analysis_metadata[job_id] = {
                    "filename": filename or (
                        "Analysis " + job_id[:8]
                    ),
                    "created_at": time.time(),
                    "upload_bytes": size
                }


                uploads.append(now)

                session_uploads[sid] = now

            return JSONResponse(
                payload,
                status_code=response.status_code
            )

    # Only the session that uploaded a video
    # may access its results and reports.

    job = re.fullmatch(
        r"api/jobs/([a-f0-9]{32})"
        r"(?:/(?:results|video|export|deliveries"
        r"(?:/[A-Za-z0-9_-]+"
        r"(?:/context|/trajectory|/bounce-frame)?)?))?",
        path
    )

    pitch = re.fullmatch(
        r"analytics/pitch/([a-f0-9]{32})",
        path
    )

    report = re.fullmatch(
        r"reports/([a-f0-9]{32})/(pdf|xlsx|zip)",
        path
    )

    match = job or pitch or report

    if match:

        if owners.get(match.group(1)) != sid:

            return error("Analysis not found", 404)

    elif not static and path not in {
        "api/jobs/capabilities",
        "api/release/health",
        "analytics/health",
        "reports/health"
    }:

        return error("Resource not available", 404)

    if request.method == "POST" and not pitch:

        return error("Method not allowed", 405)

    target = BASE + "/" + path

    if pitch or report:

        digest = request.query_params.get("sha256", "")

        if not re.fullmatch(
            r"[a-f0-9]{64}", digest
        ):

            return error("Invalid source checksum", 400)

        target += "?sha256=" + digest

    allowed = {
        "range",
        "if-range",
        "accept",
        "if-none-match",
        "if-modified-since"
    }

    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() in allowed
    }

    headers["accept-encoding"] = "identity"

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(300, connect=5),
        trust_env=False
    )

    try:

        upstream = await client.send(
            client.build_request(
                request.method,
                target,
                headers=headers
            ),
            stream=True
        )

    except httpx.HTTPError:

        await client.aclose()

        return error(
            "Application temporarily unavailable", 502
        )

    forwarded = {
        "content-type",
        "content-length",
        "content-range",
        "content-disposition",
        "accept-ranges",
        "content-encoding",
        "etag"
    }

    response_headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() in forwarded
    }

    response_headers["cache-control"] = "private, no-store"

    response_headers["referrer-policy"] = "no-referrer"

    response_headers["x-content-type-options"] = "nosniff"

    async def stream():

        try:

            async for chunk in upstream.aiter_raw():

                yield chunk

        finally:

            await upstream.aclose()
            await client.aclose()

    response = StreamingResponse(
        stream(),
        status_code=upstream.status_code,
        headers=response_headers
    )

    if fresh:

        response.set_cookie(
            COOKIE,
            sid,
            max_age=SESSION_SECONDS,
            secure=True,
            httponly=True,
            samesite="lax",
            path="/"
        )

    return response

# Public deployment resource safeguards.

import os as _cv_os

if _cv_os.environ.get("CV_PUBLIC_LIMITS") == "1":

    from web_v19.public_limits import PublicLimits

    app = PublicLimits(app)

