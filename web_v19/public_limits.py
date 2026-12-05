
"""Configurable long-video demonstration safeguards."""

from pathlib import Path
from fractions import Fraction

import asyncio
import tempfile
import subprocess
import sqlite3
import shutil
import time
import json
import math
import re
import os

MAX_BYTES = int(
    os.environ.get(
        "CV_PUBLIC_MAX_BYTES",
        str(256 * 1024**2)
    )
)

MAX_DURATION = float(
    os.environ.get(
        "CV_PUBLIC_MAX_DURATION", "300"
    )
)

MAX_STORAGE = int(
    os.environ.get(
        "CV_PUBLIC_MAX_STORAGE",
        str(2 * 1024**3)
    )
)

MAX_JOBS = 12

RETENTION_SECONDS = 8 * 3600

assert 0 < MAX_BYTES <= 256 * 1024**2

assert math.isfinite(MAX_DURATION)

assert MAX_DURATION > 0

assert MAX_STORAGE >= MAX_BYTES


def inspect_video(path):

    with open(path, "rb") as handle:

        if b"ftyp" not in handle.read(64):

            raise ValueError("A valid MP4 is required.")

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-protocol_whitelist", "file,pipe",
            "-f", "mov",
            "-show_entries",
            "format=duration:"
            "stream=codec_type,width,height,"
            "avg_frame_rate,duration",
            "-of", "json",
            str(path)
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True
    )

    payload = json.loads(result.stdout)

    streams = [
        stream
        for stream in payload.get("streams", [])
        if stream.get("codec_type") == "video"
    ]

    if len(streams) != 1:

        raise ValueError(
            "Exactly one video stream is required."
        )

    stream = streams[0]

    width = int(stream["width"])

    height = int(stream["height"])

    fps = float(
        Fraction(stream["avg_frame_rate"])
    )

    durations = [
        float(payload["format"]["duration"])
    ]

    if stream.get("duration") not in {
        None, "N/A"
    }:

        durations.append(
            float(stream["duration"])
        )

    if not all(
        math.isfinite(value) and value > 0
        for value in durations
    ):

        raise ValueError("Invalid video duration.")

    duration = max(durations)

    if duration > MAX_DURATION:

        raise ValueError(
            f"Maximum public video duration: "
            f"{MAX_DURATION / 60:g} minutes."
        )

    if (
        min(width, height) <= 0
        or max(width, height) > 1280
        or min(width, height) > 720
    ):

        raise ValueError(
            "Public demo supports up to 720p."
        )

    if not math.isfinite(fps) or not 0 < fps <= 30.1:

        raise ValueError(
            "Public demo supports nominal frame rates "
            "up to 30 FPS."
        )

    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps
    }


def check_capacity():

    data = Path(
        os.environ["CV_PUBLIC_STATE"]
    ).parent

    jobs = data / "jobs"

    directories = [
        path for path in jobs.iterdir()
        if path.is_dir()
        and not path.is_symlink()
        and re.fullmatch(
            r"[a-f0-9]{32}", path.name
        )
    ]

    if len(directories) >= MAX_JOBS:

        raise ValueError(
            "Public demo storage is currently full."
        )

    total = sum(
        path.stat().st_size
        for directory in directories
        for path in directory.rglob("*")
        if path.is_file()
        and not path.is_symlink()
    )

    if total + MAX_BYTES > MAX_STORAGE:

        raise ValueError(
            "Server storage admission limit reached."
        )

    if shutil.disk_usage(data).free < 1024**3:

        raise ValueError(
            "Insufficient server storage."
        )


async def reply(send, status, message):

    payload = json.dumps({
        "detail": message,
        "error": message
    }).encode()

    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"cache-control", b"no-store")
        ]
    })

    await send({
        "type": "http.response.body",
        "body": payload
    })


class PublicLimits:

    def __init__(self, app):

        self.app = app

        self.lock = asyncio.Lock()

    async def __call__(self, scope, receive, send):

        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path", "").rstrip("/")
                != "/api/jobs"
        ):

            await self.app(scope, receive, send)

            return

        headers = dict(scope.get("headers", []))

        try:

            length = int(
                headers.get(b"content-length", b"0")
            )

        except ValueError:

            length = 0

        if not 0 < length <= MAX_BYTES:

            await reply(
                send, 413,
                f"Maximum upload size: "
                f"{MAX_BYTES / 1024**2:g} MiB."
            )

            return

        if b"__Host-cv_session=" not in headers.get(
            b"cookie", b""
        ):

            await reply(
                send, 403,
                "Open the website before uploading."
            )

            return

        if self.lock.locked():

            await reply(
                send, 429,
                "Another upload is being validated."
            )

            return

        async with self.lock:

            try:

                await asyncio.to_thread(check_capacity)

            except ValueError as error:

                await reply(send, 503, str(error))

                return

            with tempfile.NamedTemporaryFile(
                suffix=".mp4"
            ) as temporary:

                received = 0

                deadline = time.monotonic() + 300

                try:

                    while True:

                        remaining = (
                            deadline - time.monotonic()
                        )

                        if remaining <= 0:

                            raise asyncio.TimeoutError()

                        message = await asyncio.wait_for(
                            receive(),
                            timeout=remaining
                        )

                        if message["type"] == "http.disconnect":

                            return

                        chunk = message.get("body", b"")

                        received += len(chunk)

                        if received > length:

                            await reply(
                                send, 413,
                                "Upload exceeds declared size."
                            )

                            return

                        temporary.write(chunk)

                        if not message.get(
                            "more_body", False
                        ):

                            break

                except asyncio.TimeoutError:

                    await reply(
                        send, 408,
                        "Upload time limit exceeded."
                    )

                    return

                if received != length:

                    await reply(
                        send, 400,
                        "Incomplete upload."
                    )

                    return

                temporary.flush()

                try:

                    await asyncio.to_thread(
                        inspect_video,
                        temporary.name
                    )

                except ValueError as error:

                    await reply(send, 422, str(error))

                    return

                except Exception:

                    await reply(
                        send, 422,
                        "Invalid or unsupported video metadata."
                    )

                    return

                temporary.seek(0)

                unread = received

                async def replay():

                    nonlocal unread

                    if unread <= 0:

                        return await receive()

                    chunk = temporary.read(
                        min(unread, 1024 * 1024)
                    )

                    unread -= len(chunk)

                    return {
                        "type": "http.request",
                        "body": chunk,
                        "more_body": unread > 0
                    }

                # Existing session ownership,
                # authentication and job queue are retained.

                await self.app(scope, replay, send)


def cleanup_at_startup(data):

    data = Path(data).resolve()

    jobs = data / "jobs"

    if not jobs.is_dir():

        return 0

    removed = []

    now = time.time()

    for directory in jobs.iterdir():

        if (
            directory.is_symlink()
            or not directory.is_dir()
            or not re.fullmatch(
                r"[a-f0-9]{32}", directory.name
            )
        ):

            continue

        latest = max(
            [directory.stat().st_mtime] + [
                path.stat().st_mtime
                for path in directory.rglob("*")
                if path.is_file()
                and not path.is_symlink()
            ]
        )

        if now - latest < RETENTION_SECONDS:

            continue

        job_id = directory.name

        shutil.rmtree(directory)

        registry = (
            jobs / ".completed_registry"
            / (job_id + ".json")
        )

        registry.unlink(missing_ok=True)

        removed.append(job_id)

    database = data / "anonymous_sessions.sqlite3"

    if removed and database.is_file():

        with sqlite3.connect(database) as connection:

            for job_id in removed:

                connection.execute(
                    "DELETE FROM state "
                    "WHERE namespace IN "
                    "('owners', 'analysis_metadata') "
                    "AND key = ?",
                    (job_id,)
                )

    return len(removed)
