
import os
import sys
import shutil
import argparse
import subprocess

from pathlib import Path

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(
    description="CricketVision AI launcher"
)

parser.add_argument(
    "--mode",
    choices=["demo", "full"],
    default="demo"
)

parser.add_argument(
    "--port",
    type=int,
    default=8501
)

parser.add_argument(
    "--host",
    default="127.0.0.1"
)

parser.add_argument(
    "--prepare-only",
    action="store_true"
)

args = parser.parse_args()

# Current application uses Linux file locking.

if not sys.platform.startswith("linux"):

    raise RuntimeError(
        "This package currently targets Linux."
    )

# Prepare configuration for the current location.

subprocess.check_call([

    sys.executable,

    str(ROOT / "prepare.py")

], cwd=str(ROOT))

if args.prepare_only:

    print("Portable configuration: READY")

    sys.exit(0)

# Check dependencies for the selected mode.

import streamlit
import pandas
import numpy
import altair
import plotly

if args.mode == "full":

    import torch
    import cv2
    import sklearn
    import joblib
    import ultralytics
    import paddleocr

    from paddleocr import PaddleOCR

    assert shutil.which("ffmpeg"), (
        "FFmpeg is required for full AI mode"
    )

    assert shutil.which("ffprobe"), (
        "FFprobe is required for full AI mode"
    )

    bundle = joblib.load(

        ROOT /
        "work/application/bowling_phase_model.joblib"
    )

    assert (

        bundle["sklearn_version"]
        == sklearn.__version__

    ), "Classifier version mismatch"

    for model in ["ball", "pitch", "scorecard"]:

        assert (

            ROOT /
            "benchmark/models" /
            model /
            "best.pt"

        ).is_file()

    print(
        "Inference device:",
        "GPU" if torch.cuda.is_available()
        else "CPU",
        flush=True
    )

env = os.environ.copy()

env["CRICKETVISION_MODE"] = args.mode

env["MPLBACKEND"] = "Agg"

print(
    "CricketVision AI mode:",
    args.mode,
    flush=True
)

command = [

    sys.executable,

    "-m",

    "streamlit",

    "run",

    str(ROOT / "work/website/app.py"),

    "--server.address", args.host,

    "--server.port", str(args.port),

    "--server.headless", "true",

    "--server.maxUploadSize", "300",

    "--server.enableCORS", "true",

    "--server.enableXsrfProtection", "true",

    "--browser.gatherUsageStats", "false"
]

sys.exit(

    subprocess.call(

        command,

        cwd=str(ROOT),

        env=env
    )
)

