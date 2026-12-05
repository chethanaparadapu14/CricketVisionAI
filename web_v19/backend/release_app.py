
from pathlib import Path
from contextlib import suppress

from web_v19.backend.persistent_live_app import (
    persistent_app_from_env
)

import asyncio
import httpx
import re
import os


def release_app_from_env():

    persistent = persistent_app_from_env()

    inner = persistent.app

    jobs = Path(os.environ["CV_JOBS_DIR"])

    registry = jobs / ".completed_registry"

    monitor_state = {
        "cycles": 0,
        "running": False,
        "last_error": None
    }

    monitor_task = None

    terminal_failures = set()

    async def monitor_completed_jobs():

        monitor_state["running"] = True

        transport = httpx.ASGITransport(
            app=persistent,
            raise_app_exceptions=False
        )

        try:

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://internal"
            ) as client:

                while True:

                    try:

                        for directory in jobs.iterdir():

                            if not directory.is_dir():

                                continue

                            job_id = directory.name

                            if not re.fullmatch(
                                r"[a-f0-9]{32}", job_id
                            ):

                                continue

                            if job_id in terminal_failures:

                                continue

                            if (
                                registry / f"{job_id}.json"
                            ).is_file():

                                continue

                            response = await client.get(
                                f"/api/jobs/{job_id}"
                            )

                            # The persistence middleware registers
                            # completed jobs when status is requested.

                            if response.status_code == 200:

                                status = response.json().get(
                                    "status"
                                )

                                if status in {
                                    "failed",
                                    "cancelled",
                                    "canceled"
                                }:

                                    terminal_failures.add(job_id)

                        monitor_state["cycles"] += 1

                        monitor_state["last_error"] = None

                    except Exception as error:

                        monitor_state["last_error"] = str(error)

                        print(
                            "Persistence monitor warning:",
                            repr(error),
                            flush=True
                        )

                    await asyncio.sleep(3)

        finally:

            monitor_state["running"] = False

    async def startup():

        nonlocal monitor_task

        monitor_task = asyncio.create_task(
            monitor_completed_jobs()
        )

    async def shutdown():

        if monitor_task is not None:

            monitor_task.cancel()

            with suppress(asyncio.CancelledError):

                await monitor_task

    from contextlib import asynccontextmanager

    original_lifespan = inner.router.lifespan_context

    @asynccontextmanager
    async def release_lifespan(app):

        async with original_lifespan(app) as state:

            await startup()

            try:

                yield state

            finally:

                await shutdown()

    inner.router.lifespan_context = release_lifespan

    @inner.get("/api/release/health")
    def release_health():

        return {
            "status": "ok",
            "persistent_job_history": True,
            "automatic_completion_monitor": dict(
                monitor_state
            ),
            "registered_jobs": len(
                list(registry.glob("*.json"))
            )
        }

    return persistent
