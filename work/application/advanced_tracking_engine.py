
import os
import sys
import json
import subprocess

from pathlib import Path


def run_advanced_tracking(
    base,
    results_dir,
    refined,
    video
):

    base = Path(base)

    results_dir = Path(results_dir)

    output = results_dir / "native_v19"

    status_path = results_dir / "native_v19_status.json"

    worker = (

        Path(__file__).resolve().parent /

        "native_v19/native_worker.py"

    )

    refined_path = results_dir / "native_v19_input.csv"

    refined.to_csv(refined_path, index=False)

    try:

        env = os.environ.copy()

        env["PYTHONDONTWRITEBYTECODE"] = "1"

        completed = subprocess.run(

            [

                sys.executable,

                "-u",

                str(worker),

                str(video),

                str(refined_path),

                str(base / "models/ball/best.pt"),

                str(base / "models/pitch/best.pt"),

                str(output)

            ],

            env=env,

            timeout=3600

        )

        if completed.returncode != 0:

            raise RuntimeError(

                f"Advanced worker exit code: {completed.returncode}"

            )

        report = json.loads(

            (output / "report.json").read_text()

        )

        status = {

            "status": report["status"],

            "report": str(output / "report.json"),

            "failed_events": report.get("failed_events"),

            "legacy_results_replaced": False

        }

    except Exception as exc:

        status = {

            "status": "Advanced engine unavailable",

            "error": str(exc),

            "legacy_results_replaced": False

        }

    status_path.write_text(

        json.dumps(status, indent=2),

        encoding="utf-8"

    )

    return status
