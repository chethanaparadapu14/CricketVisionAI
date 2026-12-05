
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

import subprocess
import argparse
import hashlib
import socket
import signal
import shutil
import json
import time
import sys
import os

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web_v19"
FRONTEND = WEB / "frontend"

parser = argparse.ArgumentParser()

parser.add_argument("--check", action="store_true")
parser.add_argument("--cpu", action="store_true")

parser.add_argument(
    "--python",
    default=sys.executable
)

parser.add_argument(
    "--data-dir",
    default=str(ROOT / "private_data")
)

parser.add_argument("--runtime-home")

args = parser.parse_args()

api_port = int(os.environ.get("CV_API_PORT", "8000"))
pitch_port = int(os.environ.get("CV_PITCH_PORT", "8001"))
report_port = int(os.environ.get("CV_REPORT_PORT", "8002"))
frontend_port = int(os.environ.get("CV_FRONTEND_PORT", "5173"))
public_port = int(os.environ.get("CV_PUBLIC_PORT", "5180"))


DATA = Path(args.data_dir).resolve()

PYTHON = str(
    Path(args.python).absolute()
)

required = [
    ROOT / "benchmark/models/scorecard/best.pt",
    ROOT / "benchmark/models/pitch/best.pt",
    ROOT / "benchmark/models/ball/best.pt",
    ROOT / "work/application/bowling_phase_model.joblib",
    ROOT / "benchmark/pipeline/config.json",
    ROOT / "work/application/cricket_app.py",
    WEB / "backend/release_app.py",
    WEB / "pitch_service.py",
    WEB / "report_service.py",
    WEB / "anonymous_gateway.py",
    FRONTEND / "dist/index.html",
    DATA / "saved_video.mp4",
    DATA / "saved_results/unified_results.json"
]

for path in required:

    if not path.is_file():

        raise RuntimeError(
            f"Required release asset missing: {path}"
        )

print("Required application assets: VERIFIED")

if args.check:

    print("RELEASE CONFIGURATION CHECK: PASSED")

    sys.exit(0)

runtime_home = (
    Path(args.runtime_home).resolve()
    if args.runtime_home
    else DATA / "runtime_home"
)

runtime_home.mkdir(
    parents=True, exist_ok=True
)

jobs = DATA / "jobs"
jobs.mkdir(exist_ok=True)

cache = DATA / "pitch_cache"
cache.mkdir(exist_ok=True)

logs = DATA / "logs"
logs.mkdir(exist_ok=True)

env = dict(os.environ)

env.update({
    "HOME": str(runtime_home),
    "XDG_CACHE_HOME": str(runtime_home / ".cache"),
    "YOLO_CONFIG_DIR": str(runtime_home / "yolo_config"),
    "CV_RESULTS_DIR": str(DATA / "saved_results"),
    "CV_SOURCE_VIDEO": str(DATA / "saved_video.mp4"),
    "CV_JOBS_DIR": str(jobs),
    "CV_BACKEND_SCRIPT": str(
        ROOT / "work/application/cricket_app.py"
    ),
    "CV_MODEL_BASE": str(ROOT / "benchmark"),
    "CV_NATIVE_V19": "1",
    "CV_OCR_PROFILE": os.environ.get("CV_OCR_PROFILE", "auto"),
    "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false"
})

env["PYTHONPATH"] = os.pathsep.join([
    str(ROOT / "work/application"),
    str(ROOT / "benchmark/pipeline"),
    str(ROOT),
    str(WEB),
    str(WEB / "backend")
])


extra_pythonpath = os.environ.get("CV_EXTRA_PYTHONPATH")

if extra_pythonpath:

    env["PYTHONPATH"] += os.pathsep + extra_pythonpath

if args.cpu:


    env["CUDA_VISIBLE_DEVICES"] = ""

cpu_env = env.copy()

cpu_env.update({
    "CUDA_VISIBLE_DEVICES": "",
    "MPLBACKEND": "Agg"
})

pitch_config = {
    "repository": str(ROOT),
    "worker": str(
        ROOT / "work/application/conditional_pitch_worker.py"
    ),
    "cache": str(cache),
    "saved_results_dir": str(DATA / "saved_results"),
    "saved_source_video": str(DATA / "saved_video.mp4"),
    "live_jobs_dir": str(jobs),
    "seed_job": "67202830ce5c424b9c4e7cbf037b2f82",
    "seed_sha256":
        "99b23deaabdde3ceac999860baac6d7cf8"
        "baed6d05c366b3448e58eea72b1bac",
    "seed_directory": str(DATA / "seed_calibration")
}

config_path = DATA / "pitch_service_config.json"

config_path.write_text(
    json.dumps(pitch_config, indent=2)
)

pitch_env = cpu_env.copy()

pitch_env["CV_PITCH_SERVICE_CONFIG"] = str(
    config_path
)

# Do not start duplicate services.

for port in [api_port, pitch_port, report_port, frontend_port, public_port]:

    with socket.socket() as sock:

        if sock.connect_ex(
            ("127.0.0.1", port)
        ) == 0:

            raise RuntimeError(
                f"Port {port} already in use."
            )

vite = (
    FRONTEND /
    "node_modules/vite/bin/vite.js"
)

if not vite.is_file():

    raise RuntimeError(
        "Frontend dependencies missing. "
        "Run npm ci inside web_v19/frontend."
    )

opener = build_opener(ProxyHandler({}))

processes = []


def uvicorn(module, port, factory=False):

    command = [
        PYTHON, "-u", "-m", "uvicorn",
        module,
        "--host", "127.0.0.1",
        "--port", str(port)
    ]

    if factory:

        command.append("--factory")

    return command


def launch(name, command, cwd, environment, url):

    log = logs / f"{name}.log"

    with log.open("a") as handle:

        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

    processes.append((name, process))

    deadline = time.monotonic() + 90

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise RuntimeError(
                f"{name} failed. See {log}"
            )

        try:

            with opener.open(
                url, timeout=5
            ) as response:

                if response.status == 200:

                    print(name, "| HEALTHY", flush=True)

                    return

        except Exception:

            pass

        time.sleep(1)

    raise RuntimeError(
        f"{name} startup timed out. See {log}"
    )


def stop_all():

    for name, process in reversed(processes):

        if process.poll() is None:

            try:

                os.killpg(
                    process.pid, signal.SIGTERM
                )

                process.wait(timeout=20)

            except subprocess.TimeoutExpired:

                os.killpg(
                    process.pid, signal.SIGKILL
                )

                process.wait()

            except ProcessLookupError:

                pass


def handle_shutdown(signum, frame):

    raise KeyboardInterrupt


signal.signal(
    signal.SIGTERM, handle_shutdown
)

try:

    launch(
        "inference",
        uvicorn(
            "web_v19.backend.release_app:"
            "release_app_from_env",
            api_port, factory=True
        ),
        ROOT, env,
        f"http://127.0.0.1:{api_port}/api/release/health"
    )

    launch(
        "pitch",
        uvicorn("pitch_service:app", pitch_port),
        WEB, pitch_env,
        f"http://127.0.0.1:{pitch_port}/analytics/health"
    )

    launch(
        "reports",
        uvicorn("report_service:app", report_port),
        WEB, cpu_env,
        f"http://127.0.0.1:{report_port}/reports/health"
    )

    launch(
        "frontend",
        [
            "node", str(vite),
            "preview",
            "--host", "127.0.0.1",
            "--port", str(frontend_port),
            "--strictPort"
        ],
        FRONTEND, env,
        f"http://127.0.0.1:{frontend_port}/"
    )

    for endpoint in [
        "/api/release/health",
        "/api/jobs/capabilities",
        "/analytics/health",
        "/reports/health"
    ]:

        with opener.open(
            f"http://127.0.0.1:{frontend_port}" + endpoint,
            timeout=20
        ) as response:

            assert response.status == 200

    
    launch(
        "public_gateway",
        uvicorn("anonymous_gateway:app", public_port),
        WEB,
        {
            **cpu_env,
            "CV_FRONTEND_PORT": str(frontend_port),
            "CV_PUBLIC_STATE": str(
                DATA / "anonymous_sessions.sqlite3"
            )
        },
        f"http://127.0.0.1:{public_port}/"
    )

    print("\nCRICKETVISION AI: READY")

    print(f"Public gateway: http://127.0.0.1:{public_port}")
    print("Press Ctrl+C to stop.")

    while True:

        for name, process in processes:

            if process.poll() is not None:

                raise RuntimeError(
                    f"Service stopped: {name}"
                )

        time.sleep(2)

except KeyboardInterrupt:

    print("Stopping CricketVision AI...")

finally:

    stop_all()
