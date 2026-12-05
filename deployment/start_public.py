
from pathlib import Path

import subprocess
import requests
import signal
import time
import sys
import os

root = Path(__file__).resolve().parent.parent

data = Path(
    os.environ.get(
        "CV_DATA_DIR",
        str(root / "runtime_data")
    )
).resolve()

runtime = Path(
    os.environ.get(
        "CV_RUNTIME_HOME",
        str(data / "runtime")
    )
).resolve()

runtime.mkdir(parents=True, exist_ok=True)

import fcntl

data.mkdir(parents=True, exist_ok=True)

public_lock = (
    data / ".public_instance.lock"
).open("a")

fcntl.flock(
    public_lock.fileno(),
    fcntl.LOCK_EX | fcntl.LOCK_NB
)

sys.path.insert(0, str(root))

from web_v19.public_limits import cleanup_at_startup

timeout_seconds = int(
    os.environ.get(
        "CV_PUBLIC_TIMEOUT_SECONDS", "4500"
    )
)

assert timeout_seconds > 0

print(
    "Expired analyses removed:",
    cleanup_at_startup(data)
)



subprocess.run(
    [
        sys.executable,
        str(root / "deployment/make_empty_data.py"),
        "--data-dir", str(data)
    ],
    check=True
)

env = dict(os.environ)

env.update({
    "CUDA_VISIBLE_DEVICES": "",
    "CV_OCR_PROFILE": "auto",
    "CV_PUBLIC_PORT": "5180",
    "CV_PUBLIC_LIMITS": "1"
})

release = subprocess.Popen(
    [
        sys.executable,
        "-u",
        str(root / "run_release.py"),
        "--python", sys.executable,
        "--data-dir", str(data),
        "--runtime-home", str(runtime),
        "--cpu"
    ],
    cwd=root,
    env=env
)

proxy = None


def shutdown(signum=None, frame=None):

    for process in [proxy, release]:

        if process and process.poll() is None:

            process.terminate()


signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)

try:

    deadline = time.monotonic() + 180

    while True:

        if release.poll() is not None:

            raise RuntimeError(
                "Application startup failed."
            )

        try:

            response = requests.get(
                "http://127.0.0.1:5180/",
                timeout=3
            )

            if response.status_code == 200:

                break

        except requests.RequestException:

            pass

        if time.monotonic() >= deadline:

            raise RuntimeError(
                "Application startup timeout."
            )

        time.sleep(1)

    proxy = subprocess.Popen([
        "nginx",
        "-c", str(root / "deployment/nginx.conf"),
        "-g", "daemon off;"
    ])

    print("Public HTTP gateway: port 7860")

    while (
        release.poll() is None
        and proxy.poll() is None
    ):

        time.sleep(1)

finally:

    shutdown()

    for process in [proxy, release]:

        if process:

            try:

                process.wait(timeout=30)

            except subprocess.TimeoutExpired:

                process.kill()
                process.wait()
