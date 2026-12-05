
from pathlib import Path
from functools import lru_cache
from fastapi.responses import JSONResponse

from web_v19.backend.live_app import app_from_env
from web_v19.backend.main import create_app

import tempfile
import hashlib
import json
import os
import re

PATTERN = re.compile(
    r"^/api/jobs/([a-f0-9]{32})(/.*)?$"
)


def checksum(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


class PersistentJobMiddleware:

    def __init__(self, app):

        self.app = app

        self.jobs = Path(os.environ["CV_JOBS_DIR"])

        self.registry = self.jobs / ".completed_registry"

        self.registry.mkdir(exist_ok=True)

    def assets(self, job_id):

        directory = self.jobs / job_id

        video = directory / "input.mp4"

        found = list(
            (directory / "analysis_job").glob(
                "results_*/unified_results.json"
            )
        )

        if len(found) != 1 or not video.is_file():

            return None

        return video, found[0]

    def register(self, job_id, status):

        if not (
            status.get("status") == "completed"
            and status.get("results_available") is True
        ):

            return

        assets = self.assets(job_id)

        if not assets:

            return

        video, results = assets

        payload = json.loads(results.read_text())

        digest = payload["source"]["sha256"]

        if checksum(video) != digest:

            return

        record = {
            "job_id": job_id,
            "source_sha256": digest,
            "status_payload": status,
            "provenance": "live_api_completed_status",
            "results_sha256": checksum(results)
        }

        fd, name = tempfile.mkstemp(
            dir=self.registry,
            suffix=".tmp"
        )

        with os.fdopen(fd, "w") as handle:

            json.dump(record, handle, indent=2)

        os.replace(
            name,
            self.registry / f"{job_id}.json"
        )

    def recover(self, job_id):

        path = self.registry / f"{job_id}.json"

        if not path.is_file():

            return None

        record = json.loads(path.read_text())

        assets = self.assets(job_id)

        if not assets:

            return None

        video, results = assets

        if record["job_id"] != job_id:

            return None

        if checksum(results) != record["results_sha256"]:

            return None

        status = record["status_payload"]

        if not (
            status.get("status") == "completed"
            and status.get("results_available") is True
        ):

            return None

        return record, video, results

    @lru_cache(maxsize=8)
    def archived_app(self, results, video):

        return create_app(
            Path(results),
            Path(video)
        )

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":

            return await self.app(scope, receive, send)

        match = PATTERN.fullmatch(scope["path"])

        if not match or scope["method"] != "GET":

            return await self.app(scope, receive, send)

        job_id = match.group(1)
        suffix = match.group(2) or ""

        recovered = self.recover(job_id)

        if recovered:

            record, video, results = recovered

            if not suffix:

                response = JSONResponse(
                    record["status_payload"]
                )

                return await response(
                    scope, receive, send
                )

            if (
                suffix in {
                    "/results", "/video",
                    "/export", "/deliveries"
                }
                or suffix.startswith("/deliveries/")
            ):

                archived = self.archived_app(
                    str(results.parent),
                    str(video)
                )

                redirected = dict(scope)

                redirected["path"] = "/api" + suffix

                redirected["raw_path"] = (
                    redirected["path"].encode("utf-8")
                )

                return await archived(
                    redirected, receive, send
                )

        # Preserve normal live inference operations.

        if suffix:

            return await self.app(scope, receive, send)

        # Automatically persist future completed jobs when
        # the existing website polls their completed status.

        chunks = []
        response_status = None

        async def capture(message):

            nonlocal response_status

            if message["type"] == "http.response.start":

                response_status = message["status"]

            elif message["type"] == "http.response.body":

                if response_status == 200:

                    chunks.append(message.get("body", b""))

                    if not message.get("more_body", False):

                        try:

                            status = json.loads(
                                b"".join(chunks)
                            )

                            self.register(job_id, status)

                        except Exception as error:

                            print(
                                "Job persistence warning:",
                                repr(error),
                                flush=True
                            )

            await send(message)

        return await self.app(
            scope, receive, capture
        )


def persistent_app_from_env():

    return PersistentJobMiddleware(
        app_from_env()
    )
