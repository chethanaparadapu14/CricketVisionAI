
import cv2
import sys
import json
import shutil
import tempfile
import subprocess
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================================
# 1. REUSABLE ANNOTATED VIDEO GENERATOR
# ==========================================================

def generate_annotated_video(
    source_video,
    points,
    target,
    event_id,
    label,
    connect_points=False
):

    if points.empty:
        raise ValueError("No observations available")

    points = points.sort_values(
        "frame_index"
    ).reset_index(drop=True)

    assert not points.frame_index.duplicated().any()

    cap = cv2.VideoCapture(str(source_video))

    assert cap.isOpened()

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    assert fps > 0
    assert width > 0 and height > 0
    assert total_frames > 0

    first_point = int(points.frame_index.min())
    last_point = int(points.frame_index.max())

    first = max(
        0,
        first_point - round(fps * 0.40)
    )

    last = min(
        total_frames - 1,
        last_point + round(fps * 0.60)
    )

    point_map = {
        int(row.frame_index): row
        for row in points.itertuples(index=False)
    }

    # Output dimensions.

    W = 1280
    H = 720

    VIDEO_W = 960
    VIDEO_H = 540

    VIDEO_X = 0
    VIDEO_Y = 76

    PANEL_X = 980

    DARK = (32, 22, 12)
    WHITE = (235, 240, 245)
    MUTED = (165, 175, 185)
    GREEN = (150, 211, 52)
    AMBER = (50, 195, 255)

    color = GREEN if connect_points else AMBER

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    def text(
        canvas,
        value,
        position,
        size=0.55,
        color=WHITE,
        thickness=1
    ):

        cv2.putText(
            canvas,
            str(value),
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA
        )

    with tempfile.TemporaryDirectory() as temporary:

        raw_path = Path(temporary) / "raw.mp4"
        encoded_path = Path(temporary) / "encoded.mp4"

        writer = cv2.VideoWriter(
            str(raw_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (W, H)
        )

        assert writer.isOpened()

        history = []

        frames_written = 0
        rendered_observations = 0

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            first
        )

        try:

            # ==================================================
            # 2. DRAW VIDEO FRAME BY FRAME
            # ==================================================

            for frame_index in range(first, last + 1):

                ok, frame = cap.read()

                if not ok:

                    raise RuntimeError(
                        f"Decode failed: {frame_index}"
                    )

                assert abs(
                    cap.get(cv2.CAP_PROP_POS_FRAMES)
                    - frame_index - 1
                ) <= 0.5, "Frame position mismatch"

                canvas = np.full(
                    (H, W, 3),
                    DARK,
                    dtype=np.uint8
                )

                # Header.

                text(
                    canvas,
                    "CRICKETVISION AI",
                    (22, 32),
                    0.85,
                    GREEN,
                    2
                )

                text(
                    canvas,
                    "WICKET DELIVERY - TRACK REVIEW",
                    (22, 57),
                    0.45,
                    MUTED
                )

                text(
                    canvas,
                    event_id,
                    (1050, 35),
                    0.75,
                    WHITE,
                    2
                )

                # Preserve source aspect ratio.

                scale = min(
                    VIDEO_W / width,
                    VIDEO_H / height
                )

                resized_width = round(width * scale)
                resized_height = round(height * scale)

                resized = cv2.resize(
                    frame,
                    (resized_width, resized_height)
                )

                offset_x = (
                    VIDEO_X
                    + (VIDEO_W - resized_width) // 2
                )

                offset_y = (
                    VIDEO_Y
                    + (VIDEO_H - resized_height) // 2
                )

                canvas[
                    offset_y:offset_y + resized_height,
                    offset_x:offset_x + resized_width
                ] = resized

                current = point_map.get(frame_index)

                # Draw a marker ONLY when an actual
                # detector observation exists on this frame.

                if current is not None:

                    assert 0 <= current.x < width
                    assert 0 <= current.y < height

                    px = round(
                        offset_x + current.x * scale
                    )

                    py = round(
                        offset_y + current.y * scale
                    )

                    cv2.circle(
                        canvas,
                        (px, py),
                        12,
                        color,
                        2,
                        cv2.LINE_AA
                    )

                    cv2.circle(
                        canvas,
                        (px, py),
                        2,
                        WHITE,
                        -1
                    )

                    history.append(current)

                    rendered_observations += 1

                # ==================================================
                # 3. LIVE ANALYTICS PANEL
                # ==================================================

                text(
                    canvas,
                    "TRACK ANALYTICS",
                    (PANEL_X, 105),
                    0.60,
                    GREEN,
                    2
                )

                text(
                    canvas,
                    "Source timestamp",
                    (PANEL_X, 143),
                    0.45,
                    MUTED
                )

                text(
                    canvas,
                    f"{frame_index / fps:.3f} s",
                    (PANEL_X, 171),
                    0.75
                )

                text(
                    canvas,
                    "Observed points",
                    (PANEL_X, 209),
                    0.45,
                    MUTED
                )

                text(
                    canvas,
                    f"{len(history)} / {len(points)}",
                    (PANEL_X, 240),
                    0.80,
                    color,
                    2
                )

                text(
                    canvas,
                    "Current confidence",
                    (PANEL_X, 276),
                    0.45,
                    MUTED
                )

                confidence = (
                    f"{current.confidence:.1%}"
                    if current is not None
                    else "Not observed"
                )

                text(
                    canvas,
                    confidence,
                    (PANEL_X, 306),
                    0.65,
                    color
                )

                text(
                    canvas,
                    "IMAGE-SPACE PATH",
                    (PANEL_X, 350),
                    0.52,
                    GREEN,
                    2
                )

                # ==================================================
                # 4. PROGRESSIVE TRAJECTORY PANEL
                # ==================================================

                gx = PANEL_X
                gy = 365

                gw = 278
                gh = 170

                cv2.rectangle(
                    canvas,
                    (gx, gy),
                    (gx + gw, gy + gh),
                    (62, 48, 35),
                    -1
                )

                for fraction in [0.25, 0.50, 0.75]:

                    cv2.line(
                        canvas,
                        (gx + round(gw * fraction), gy),
                        (gx + round(gw * fraction), gy + gh),
                        (85, 70, 55),
                        1
                    )

                    cv2.line(
                        canvas,
                        (gx, gy + round(gh * fraction)),
                        (gx + gw, gy + round(gh * fraction)),
                        (85, 70, 55),
                        1
                    )

                # Fit the path extent while preserving
                # equal scaling in both image axes.

                xmin = float(points.x.min())
                xmax = float(points.x.max())

                ymin = float(points.y.min())
                ymax = float(points.y.max())

                span_x = max(1.0, xmax - xmin)
                span_y = max(1.0, ymax - ymin)

                graph_scale = min(
                    (gw - 24) / span_x,
                    (gh - 24) / span_y
                )

                center_x = (xmin + xmax) / 2
                center_y = (ymin + ymax) / 2

                def graph_point(p):

                    return (
                        round(
                            gx + gw / 2
                            + (p.x - center_x) * graph_scale
                        ),
                        round(
                            gy + gh / 2
                            + (p.y - center_y) * graph_scale
                        )
                    )

                if connect_points:

                    for a, b in zip(
                        history,
                        history[1:]
                    ):

                        same_scene = (
                            a.scene_id == b.scene_id
                        )

                        gap = (
                            b.frame_index - a.frame_index
                        ) / fps

                        if same_scene and 0 < gap <= 0.20001:

                            cv2.line(
                                canvas,
                                graph_point(a),
                                graph_point(b),
                                GREEN,
                                2,
                                cv2.LINE_AA
                            )

                for p in history:

                    cv2.circle(
                        canvas,
                        graph_point(p),
                        4,
                        color,
                        -1,
                        cv2.LINE_AA
                    )

                text(
                    canvas,
                    "Raw pixels - camera not corrected",
                    (PANEL_X, 558),
                    0.36,
                    MUTED
                )

                text(
                    canvas,
                    "No interpolated observations",
                    (PANEL_X, 580),
                    0.36,
                    MUTED
                )

                # ==================================================
                # 5. FOOTER AND OBSERVATION STATUS
                # ==================================================

                text(
                    canvas,
                    label,
                    (20, 649),
                    0.58,
                    color,
                    2
                )

                status = (
                    "Detector observation available"
                    if current is not None
                    else "No selected observation on this frame"
                )

                text(
                    canvas,
                    status,
                    (20, 674),
                    0.45,
                    WHITE
                )

                text(
                    canvas,
                    "Candidate evidence only - ball identity "
                    "and physical trajectory require validation",
                    (20, 698),
                    0.43,
                    MUTED
                )

                writer.write(canvas)

                frames_written += 1

        finally:

            cap.release()
            writer.release()

        assert frames_written == last - first + 1

        assert rendered_observations == len(points)

        # ==================================================
        # 6. CONVERT TO BROWSER-COMPATIBLE H.264
        # ==================================================

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", str(raw_path),
            "-an",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(encoded_path)
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True
        )

        # Verify encoded video.

        verify = cv2.VideoCapture(
            str(encoded_path)
        )

        assert verify.isOpened()

        encoded_frames = int(
            verify.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        encoded_fps = verify.get(
            cv2.CAP_PROP_FPS
        )

        ok, _ = verify.read()

        verify.release()

        assert ok
        assert encoded_frames == frames_written
        assert abs(encoded_fps - fps) < 0.05

        assert encoded_path.stat().st_size > 0

        staging = target.with_suffix(".tmp")

        shutil.copy2(
            encoded_path,
            staging
        )

        staging.replace(target)

    return {
        "observations": len(points),
        "frames": frames_written,
        "duration": frames_written / fps,
        "video": str(target),
        "size_bytes": target.stat().st_size,
        "verified_ball_identity": False
    }


# ==========================================================
# 7. GENERATE VIDEOS FOR BOTH DEMONSTRATION MATCHES
# ==========================================================

def main():

    WEB_DIR = Path(sys.argv[1])
    INPUT_DIR = Path(sys.argv[2])
    OUTPUT_DIR = Path(sys.argv[3])

    config = json.loads(
        (WEB_DIR / "config.json").read_text()
    )

    manifest = []
    website_index = {}

    for match_index, (name, result) in enumerate(
        config["demos"].items(), 1
    ):

        print("\n" + "=" * 60)
        print("MATCH:", name)
        print("=" * 60)

        root = Path(result["results_directory"])

        match_input = (
            INPUT_DIR / f"match_{match_index:02d}"
        )

        match_output = (
            OUTPUT_DIR / f"match_{match_index:02d}"
        )

        match_output.mkdir(exist_ok=True)

        original = pd.read_csv(
            root / "phase57_tracking/fresh_track_points.csv",
            float_precision="round_trip"
        )

        proposed = pd.read_csv(
            match_input / "proposed_track_points.csv",
            float_precision="round_trip"
        )

        audit = pd.read_csv(
            match_input / "trajectory_recovery_audit.csv"
        )

        videos = list(
            Path(Path(__file__).resolve().parent.parent / "input_cache").glob(
                result["video_sha256"][:20] + ".*"
            )
        )

        assert len(videos) == 1

        video = videos[0]

        event_index = {}

        for row in audit.itertuples(index=False):

            eid = row.event_id

            old = original[
                original.event_id == eid
            ]

            new = proposed[
                proposed.event_id == eid
            ]

            entry = {
                "decision": row.decision,
                "proposed_video": None,
                "original_video": None
            }

            # Proposed or retained screened track.

            if not new.empty:

                target = (
                    match_output /
                    f"{eid}_screened.mp4"
                )

                record = generate_annotated_video(
                    video,
                    new,
                    target,
                    eid,
                    "SCREENED CANDIDATE - REVIEW REQUIRED",
                    connect_points=True
                )

                manifest.append({
                    "match": name,
                    "event_id": eid,
                    "variant": "Screened candidate",
                    **record
                })

                entry["proposed_video"] = str(target)

            # Preserve baseline comparison for changed
            # and unresolved events.

            if (
                row.decision != "Retained original"
                and not old.empty
            ):

                target = (
                    match_output /
                    f"{eid}_original.mp4"
                )

                record = generate_annotated_video(
                    video,
                    old,
                    target,
                    eid,
                    "ORIGINAL DETECTIONS - DIAGNOSTIC REVIEW",
                    connect_points=False
                )

                manifest.append({
                    "match": name,
                    "event_id": eid,
                    "variant": "Original diagnostic",
                    **record
                })

                entry["original_video"] = str(target)

            event_index[eid] = entry

            print(
                eid,
                "|", row.decision,
                "| Video evidence generated",
                flush=True
            )

        website_index[str(root)] = event_index

    report = pd.DataFrame(manifest)

    report.to_csv(
        OUTPUT_DIR / "annotated_video_manifest.csv",
        index=False
    )

    assert report.video.is_unique

    assert all(
        Path(p).is_file()
        for p in report.video
    )

    index_path = (
        OUTPUT_DIR / "website_video_index.json"
    )

    index_path.write_text(
        json.dumps(website_index, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("PHASE 75 RESULTS")
    print("=" * 60)

    print(
        "Screened trajectory videos:",
        int(
            report.variant.eq(
                "Screened candidate"
            ).sum()
        )
    )

    print(
        "Original diagnostic videos:",
        int(
            report.variant.eq(
                "Original diagnostic"
            ).sum()
        )
    )

    print("Total videos:", len(report))

    print("H.264 conversion: PASSED")
    print("Frame validation: PASSED")
    print("Original analysis results: PRESERVED")
    print("Verified physical trajectories: NOT ESTABLISHED")

    print("Output directory:", OUTPUT_DIR)

    print("PHASE 75 VIDEO GENERATION COMPLETE")


if __name__ == "__main__":
    main()
