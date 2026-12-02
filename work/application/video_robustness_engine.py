
import subprocess
import json
import hashlib

from pathlib import Path
from fractions import Fraction

from video_input_guard import validate_video


def fingerprint(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def frame_signatures(video):

    result = subprocess.run(
        [
            "ffmpeg",
            "-v", "error",
            "-xerror",
            "-err_detect", "explode",
            "-i", str(video),
            "-map", "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode", "passthrough",
            "-f", "framemd5",
            "-"
        ],
        capture_output=True,
        text=True,
        timeout=1800
    )

    if result.returncode != 0 or result.stderr.strip():

        raise RuntimeError(
            "Strict FFmpeg decoding failed"
        )

    timebase = None
    frames = []

    for line in result.stdout.splitlines():

        if line.startswith("#tb 0:"):

            timebase = Fraction(
                line.split(":", 1)[1].strip()
            )

        elif line.strip() and not line.startswith("#"):

            fields = [
                item.strip()
                for item in line.split(",")
            ]

            frames.append(
                (int(fields[2]), fields[-1])
            )

    if timebase is None or not frames:

        raise RuntimeError(
            "No valid decoded frame signatures"
        )

    first_pts = frames[0][0]

    return [
        (
            (pts - first_pts) * timebase,
            digest
        )
        for pts, digest in frames
    ]


def prepare_video_input(video, output_dir):

    video = Path(video)

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    initial = validate_video(video)

    report = {
        **initial,
        "original_validation": initial,
        "repair_attempted": False,
        "repair_applied": False,
        "decoded_frames_preserved": None,
        "relative_frame_timing_preserved": None
    }

    def finish(path):

        (
            output_dir /
            "input_normalization.json"
        ).write_text(
            json.dumps(report, indent=2)
        )

        return path, report

    # Healthy input: continue without repair

    if initial["valid"]:

        report["normalization_status"] = (
            "Original video accepted"
        )

        return finish(video)

    # Repair only small frame-count discrepancies

    expected = initial.get("declared_frames")
    decoded = initial.get("decoded_frames", 0)
    fps = initial.get("fps", 0)

    eligible = (
        str(initial.get("reason", "")).startswith(
            "Incomplete video decoding:"
        )
        and expected is not None
        and expected > 0
        and decoded > 0
        and fps > 0
    )

    if eligible:

        difference = expected - decoded

        eligible = (
            difference > 0
            and difference / expected <= 0.001
            and difference / fps <= 0.5
        )

    if not eligible:

        report["normalization_status"] = (
            "Input rejected - not eligible for safe repair"
        )

        return finish(video)

    report["repair_attempted"] = True

    repaired = (
        output_dir / "normalized_input.mp4"
    )

    try:

        original_hash = fingerprint(video)

        original_frames = frame_signatures(video)

        if len(original_frames) != decoded:

            raise RuntimeError(
                "Decoder frame counts disagree"
            )

        # Lossless remux: no video re-encoding

        remux = subprocess.run(
            [
                "ffmpeg",
                "-v", "error",
                "-xerror",
                "-y",
                "-i", str(video),
                "-map", "0:v:0",
                "-map", "0:a?",
                "-c", "copy",
                "-movflags", "+faststart",
                str(repaired)
            ],
            capture_output=True,
            text=True,
            timeout=1800
        )

        if (
            remux.returncode != 0
            or remux.stderr.strip()
        ):

            raise RuntimeError(
                "Lossless container repair failed"
            )

        repaired_frames = frame_signatures(
            repaired
        )

        if original_frames != repaired_frames:

            raise RuntimeError(
                "Decoded frames or frame timing changed"
            )

        final = validate_video(repaired)

        if not final["valid"]:

            raise RuntimeError(
                "Repaired video failed integrity check"
            )

        if (
            final["decoded_frames"]
            != len(original_frames)
        ):

            raise RuntimeError(
                "Repaired frame count mismatch"
            )

        if any(
            final.get(key) != initial.get(key)
            for key in ["fps", "width", "height"]
        ):

            raise RuntimeError(
                "Video properties changed"
            )

        if fingerprint(video) != original_hash:

            raise RuntimeError(
                "Original input unexpectedly changed"
            )

        report.update(final)

        report.update({
            "repair_applied": True,
            "decoded_frames_preserved": True,
            "relative_frame_timing_preserved": True,
            "original_sha256": original_hash,
            "normalized_sha256": fingerprint(repaired),
            "normalization_status": (
                "Lossless video repair successful"
            )
        })

        return finish(repaired)

    except Exception as error:

        repaired.unlink(missing_ok=True)

        report["valid"] = False

        report["normalization_status"] = (
            "Automatic repair failed - input rejected"
        )

        report["repair_error"] = (
            f"{type(error).__name__}: {error}"
        )

        return finish(video)
