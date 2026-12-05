
import os
import sys
import re
import json
import uuid
import signal
import hashlib
import threading
import subprocess

from pathlib import Path
from functools import lru_cache

from fastapi import Request, HTTPException
from fastapi.responses import FileResponse

from main import create_app


MAX_UPLOAD_BYTES = 256 * 1024 * 1024
JOB_TIMEOUT = 3600


def create_live_app(
    results_dir,
    source_video,
    jobs_dir,
    backend_script,
    model_base
):

    app = create_app(results_dir, source_video)

    jobs_root = Path(jobs_dir).resolve()
    jobs_root.mkdir(parents=True, exist_ok=True)

    backend_script = Path(backend_script).resolve()
    model_base = Path(model_base).resolve()

    jobs = {}
    lock = threading.Lock()

    active_states = {
        "uploading", "queued", "running"
    }

    def update(job_id, **values):

        with lock:
            jobs[job_id].update(values)

    def get_job(job_id):

        with lock:

            if job_id not in jobs:

                raise HTTPException(
                    status_code=404,
                    detail="Analysis job not found"
                )

            return dict(jobs[job_id])

    def job_root(job_id):

        return jobs_root / job_id

    def read_payload(job_id):

        job = get_job(job_id)

        if job["status"] != "completed":

            raise HTTPException(
                status_code=409,
                detail="Analytical results are not ready"
            )

        path = Path(job["results_dir"])

        return json.loads(
            (path / "unified_results.json").read_text()
        )

    # --------------------------------------------------------
    # REAL AI BACKEND EXECUTION
    # --------------------------------------------------------

    def execute_job(job_id):

        root = job_root(job_id)

        output = root / "analysis_job"

        update(job_id, status="running")

        environment = os.environ.copy()

        environment.update({

            "PYTHONDONTWRITEBYTECODE": "1",

            "PYTHONNOUSERSITE": "1",

            "CV_OCR_PROFILE": os.environ.get("CV_OCR_PROFILE", "auto"),

            "CV_NATIVE_V19": "1",

            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK":
                "True",

            "OMP_NUM_THREADS": "2",

            "MKL_NUM_THREADS": "2",

            "NUMEXPR_MAX_THREADS": "1",

            "NUMEXPR_NUM_THREADS": "1",

            "TOKENIZERS_PARALLELISM": "false"

        })

        command = (["timeout", "--kill-after=15s", str(int(os.environ.get("CV_PUBLIC_TIMEOUT_SECONDS", "4500"))) + "s"] + [

            sys.executable,

            "-B",

            "-u",

            str(backend_script),

            str(root / "input.mp4"),

            str(model_base),

            str(output)

        ] if os.environ.get("CV_PUBLIC_LIMITS") == "1" else [

            sys.executable,

            "-B",

            "-u",

            str(backend_script),

            str(root / "input.mp4"),

            str(model_base),

            str(output)

        ])

        try:

            with (root / "execution.log").open(
                "w", encoding="utf-8"
            ) as log:

                process = subprocess.Popen(

                    command,

                    env=environment,

                    cwd=str(
                        backend_script.parent.parent.parent
                    ),

                    stdout=log,

                    stderr=subprocess.STDOUT,

                    start_new_session=True

                )

                try:

                    exit_code = process.wait(
                        timeout=JOB_TIMEOUT
                    )

                except subprocess.TimeoutExpired:

                    os.killpg(
                        process.pid,
                        signal.SIGKILL
                    )

                    process.wait()

                    raise RuntimeError(
                        "Analysis exceeded processing limit"
                    )

            if exit_code != 0:

                raise RuntimeError(
                    f"Backend exited with code {exit_code}"
                )

            result_file = (
                output / "application_result.json"
            )

            result = json.loads(
                result_file.read_text()
            )

            if result.get("video_sha256") != (
                get_job(job_id)["sha256"]
            ):

                raise RuntimeError(
                    "Input fingerprint mismatch"
                )

            if result.get("status") != (
                "Candidate analysis complete"
            ):

                update(

                    job_id,

                    status="review_required",

                    analysis_status=result.get("status"),

                    results_available=False

                )

                return

            if result.get(
                "unified_results", {}
            ).get("status") != "Published":

                raise RuntimeError(
                    "Automatic result publication failed"
                )

            results = Path(
                result["results_directory"]
            ).resolve()

            if not results.is_relative_to(
                output.resolve()
            ):

                raise RuntimeError(
                    "Invalid analytical output directory"
                )

            payload = json.loads(

                (
                    results / "unified_results.json"
                ).read_text()

            )

            if payload.get("schema_version") != "1.0":

                raise RuntimeError(
                    "Unsupported analytical result schema"
                )

            if payload["source"]["sha256"] != (
                get_job(job_id)["sha256"]
            ):

                raise RuntimeError(
                    "Analytical source fingerprint mismatch"
                )

            update(

                job_id,

                status="completed",

                analysis_status=result["status"],

                results_available=True,

                results_dir=str(results)

            )

        except Exception as exc:

            (root / "error.txt").write_text(str(exc))

            update(

                job_id,

                status="failed",

                results_available=False,

                error="Analysis could not be completed"

            )

    # --------------------------------------------------------
    # UPLOAD ENDPOINT
    # --------------------------------------------------------

    from functools import lru_cache

    @lru_cache(maxsize=1)
    def processing_device():
        try:
            import torch
            return "CUDA GPU" if torch.cuda.is_available() else "CPU"
        except Exception:
            return "Unavailable"

    @app.get("/api/jobs/capabilities")
    def capabilities():

        return {

            "live_analysis_enabled": True,

            "maximum_upload_bytes": MAX_UPLOAD_BYTES,

            "maximum_parallel_jobs": 1,

            "upload_format": "raw MP4 request body",

            "progress_type": "actual processing stages",
            "processing_device": processing_device(),
            **({"public_max_duration_seconds": float(os.environ.get("CV_PUBLIC_MAX_DURATION", "300"))}
               if os.environ.get("CV_PUBLIC_LIMITS") == "1" else {})

        }

    @app.post("/api/jobs", status_code=202)
    async def upload_video(request: Request):

        content_type = request.headers.get(
            "content-type", ""
        ).split(";")[0].strip().lower()

        if content_type not in {

            "video/mp4",

            "application/octet-stream"

        }:

            raise HTTPException(
                status_code=415,
                detail="Upload an MP4 video"
            )

        length = request.headers.get("content-length")

        if length is not None:

            try:
                size = int(length)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid upload length"
                )

            if size <= 0:

                raise HTTPException(
                    status_code=400,
                    detail="Empty video upload"
                )

            if size > MAX_UPLOAD_BYTES:

                raise HTTPException(
                    status_code=413,
                    detail="Video exceeds upload limit"
                )

        job_id = uuid.uuid4().hex

        with lock:

            if any(

                j["status"] in active_states

                for j in jobs.values()

            ):

                raise HTTPException(
                    status_code=409,
                    detail="Another video is being processed"
                )

            jobs[job_id] = {

                "job_id": job_id,

                "status": "uploading",

                "results_available": False

            }

        root = job_root(job_id)

        total = 0

        checksum = hashlib.sha256()

        try:

            root.mkdir(exist_ok=False)

            partial = root / "input.part"

            with partial.open("wb") as handle:

                async for chunk in request.stream():

                    total += len(chunk)

                    if total > MAX_UPLOAD_BYTES:

                        raise HTTPException(
                            status_code=413,
                            detail="Video exceeds upload limit"
                        )

                    handle.write(chunk)

                    checksum.update(chunk)

            if total == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Empty upload"
                )

            partial.rename(root / "input.mp4")

            update(

                job_id,

                status="queued",

                upload_bytes=total,

                sha256=checksum.hexdigest()

            )

            worker = threading.Thread(

                target=execute_job,

                args=(job_id,),

                daemon=True

            )

            worker.start()

        except BaseException:

            import shutil

            shutil.rmtree(root, ignore_errors=True)

            with lock:
                jobs.pop(job_id, None)

            raise

        return {

            "job_id": job_id,

            "status": "queued",

            "status_url": f"/api/jobs/{job_id}"

        }

    # --------------------------------------------------------
    # REAL PROCESSING STATUS
    # --------------------------------------------------------

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):

        job = get_job(job_id)

        stage = None
        device = None

        log_path = (
            job_root(job_id) / "execution.log"
        )

        if log_path.is_file():

            with log_path.open("rb") as handle:

                handle.seek(
                    max(0, log_path.stat().st_size - 262144)
                )

                text = handle.read().decode(
                    "utf-8", errors="replace"
                )

            stages = re.findall(

                r"(?m)^(STAGE [0-9A-Z]+ - [^\r\n]+"
                r"|ADVANCED NATIVE TRACKING V1\.9)",

                text

            )

            if stages:
                stage = stages[-1]
            devices = re.findall(r"(?m)^Inference device:\s*(cpu|cuda(?::[0-9]+)?)\s*$", text)
            if devices:
                device = devices[-1]

        return {

            key: value

            for key, value in {

                **job,

                "current_stage": stage,
                "processing_device": device

            }.items()

            if key != "results_dir"

        }

    # --------------------------------------------------------
    # JOB-SPECIFIC ANALYTICAL RESULTS
    # --------------------------------------------------------

    @app.get("/api/jobs/{job_id}/results")
    def job_results(job_id: str):

        return read_payload(job_id)

    @app.get("/api/jobs/{job_id}/video")
    def job_video(job_id: str):

        get_job(job_id)

        path = job_root(job_id) / "input.mp4"

        if not path.is_file():

            raise HTTPException(
                status_code=404,
                detail="Source video unavailable"
            )

        return FileResponse(
            path, media_type="video/mp4"
        )

    @app.get("/api/jobs/{job_id}/deliveries/{event_id}")
    def job_delivery(job_id: str, event_id: str):

        payload = read_payload(job_id)

        for event in payload["events"]:

            if event["event_id"] == event_id:
                return event

        raise HTTPException(
            status_code=404,
            detail="Delivery not found"
        )

    @lru_cache(maxsize=32)
    def camera_trail(job_id: str, event_id: str):
        from web_v19.backend.camera_trajectory import make_trail
        payload = read_payload(job_id)
        event = job_delivery(job_id, event_id)
        src = payload['source']
        return make_trail(job_root(job_id) / 'input.mp4', event, int(src['width']), int(src['height']))

    @app.get("/api/jobs/{job_id}/deliveries/{event_id}/trajectory")
    def job_trajectory(job_id: str, event_id: str):
        return camera_trail(job_id, event_id)

    @app.get("/api/jobs/{job_id}/deliveries/{event_id}/bounce-frame")
    def job_bounce_frame(job_id: str, event_id: str):
        from web_v19.backend.assisted_frame import selected_bounce_frame
        return selected_bounce_frame(read_payload(job_id), job_root(job_id) / "input.mp4", event_id)

    @app.get(
        "/api/jobs/{job_id}/deliveries/{event_id}/context"
    )
    def job_context(job_id: str, event_id: str):

        job_delivery(job_id, event_id)

        job = get_job(job_id)

        clips = (

            Path(job["results_dir"]) /

            "delivery_analysis/context_clips"

        ).resolve()

        path = (
            clips / f"{event_id}_context.mp4"
        ).resolve()

        if not path.is_relative_to(clips) or not path.is_file():

            raise HTTPException(
                status_code=404,
                detail="Context video unavailable"
            )

        return FileResponse(
            path, media_type="video/mp4"
        )

    @app.get("/api/jobs/{job_id}/export")
    def job_export(job_id: str):

        read_payload(job_id)

        job = get_job(job_id)

        return FileResponse(

            Path(job["results_dir"]) /
            "unified_results.json",

            media_type="application/json",

            filename="CricketVision_Analysis.json"

        )

    return app


def app_from_env():

    return create_live_app(

        os.environ["CV_RESULTS_DIR"],

        os.environ["CV_SOURCE_VIDEO"],

        os.environ["CV_JOBS_DIR"],

        os.environ["CV_BACKEND_SCRIPT"],

        os.environ["CV_MODEL_BASE"]

    )
