from ball_tracker import select_ball_track

def track_deliveries(BASE, DELIVERY_DIR, refined, local_match03, search_bounds=None, frame_stride=1):
    import cv2
    import torch

    inference_device = (
        0 if torch.cuda.is_available() else "cpu"
    )
    print("Tracking device:", inference_device, flush=True)
    import math
    import json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from pathlib import Path
    from ultralytics import YOLO
    from delivery_pipeline import (
        video_info,
        detect_local_cuts
    )

    print("=" * 60)
    print("PHASE 57 - FRESH BALL AND PITCH TRACKING")
    print("=" * 60)

    FRESH_TRACK_DIR = DELIVERY_DIR / "phase57_tracking"

    FRESH_TRACK_DIR.mkdir(exist_ok=True)

    assert callable(select_ball_track)

    # ---------------------------------------
    # 1. Load trained detection models
    # ---------------------------------------

    ball_model = YOLO(
        str(BASE / "models/ball/best.pt")
    )

    pitch_model = YOLO(
        str(BASE / "models/pitch/best.pt")
    )

    info = video_info(local_match03)

    fps = info["fps"]
    width = info["width"]
    height = info["height"]

    print("FPS:", fps)
    print("Resolution:", width, "x", height)

    STRIDE = frame_stride
    PRE_PADDING = 3.5
    POST_PADDING = 2.0

    fresh_detections = []
    fresh_track_points = []
    fresh_track_summary = []
    all_scene_candidates = []

    # ---------------------------------------
    # 2. Detection helper
    # ---------------------------------------

    def fresh_boxes(result):

        boxes = []

        for box in result.boxes:

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            boxes.append({
                "class": int(box.cls.item()),
                "xyxy": [x1, y1, x2, y2],
                "center_x": (x1 + x2) / 2,
                "center_y": (y1 + y2) / 2,
                "confidence": float(box.conf.item())
            })

        return boxes


    # ---------------------------------------
    # 3. Process automatic delivery windows
    # ---------------------------------------

    for _, event in refined.iterrows():

        event_id = event["event_id"]

        print("\nProcessing:", event_id, flush=True)

        core_start = float(event["core_start"])
        core_end = float(event["core_end"])

        start = max(
            0,
            min(
                float(event["refined_start"]),
                core_start - PRE_PADDING
            )
        )

        end = min(
            info["duration"],
            max(
                float(event["refined_end"]),
                core_end + POST_PADDING
            )
        )

        if search_bounds and event_id in search_bounds:

            lower, upper = search_bounds[event_id]

            start = max(start, lower)
            end = min(end, upper)

        assert end > start, f"Invalid recovery window: {event_id}"

        first = math.ceil(start * fps)
        last = min(
            info["frames"],
            math.ceil(end * fps)
        )

        # Detect camera changes using existing pipeline

        cuts = detect_local_cuts(
            local_match03,
            first / fps,
            last / fps,
            sample_stride=1
        )

        cut_frames = sorted({
            round(t * fps)
            for t in cuts
            if first < round(t * fps) < last
        })

        frames = []
        indices = []

        cap = cv2.VideoCapture(
            str(local_match03)
        )

        assert cap.isOpened()

        cap.set(cv2.CAP_PROP_POS_FRAMES, first)

        try:

            for n in range(first, last):

                ok, frame = cap.read()

                if not ok:
                    raise RuntimeError(
                        f"{event_id}: decode failed at {n}"
                    )

                if abs(
                    cap.get(cv2.CAP_PROP_POS_FRAMES)
                    - n - 1
                ) > 0.5:

                    raise RuntimeError(
                        "Source frame position mismatch"
                    )

                if (n - first) % STRIDE == 0:

                    frames.append(frame)
                    indices.append(n)

        finally:

            cap.release()

        assert frames, "No decoded frames"

        records = []

        # Batch inference for efficiency

        for offset in range(0, len(frames), 16):

            batch = frames[offset:offset+16]

            ball_results = ball_model.predict(
                source=batch,
                conf=0.15,
                imgsz=640,
                device=inference_device,
                verbose=False
            )

            pitch_results = pitch_model.predict(
                source=batch,
                conf=0.25,
                imgsz=640,
                device=inference_device,
                verbose=False
            )

            for j, (br, pr) in enumerate(
                zip(ball_results, pitch_results)
            ):

                n = indices[offset+j]

                bb = fresh_boxes(br)
                pb = fresh_boxes(pr)

                scene_id = int(
                    np.searchsorted(
                        cut_frames,
                        n,
                        side="right"
                    )
                )

                record = {
                    "event_id": event_id,
                    "scene_id": scene_id,
                    "frame_index": n,
                    "timestamp": n / fps,
                    "clip_timestamp": n / fps - start,
                    "ball_detected": bool(bb),
                    "pitch_detected": bool(pb),
                    "ball_count": len(bb),
                    "pitch_count": len(pb),
                    "ball_confidence": max(
                        [b["confidence"] for b in bb],
                        default=0.0
                    ),
                    "pitch_confidence": max(
                        [b["confidence"] for b in pb],
                        default=0.0
                    ),
                    "ball_boxes": bb,
                    "pitch_boxes": pb,
                    "both_detected": bool(bb and pb)
                }

                records.append(record)

        group = pd.DataFrame(records)

        fresh_detections.extend(records)

        # -----------------------------------
        # 4. Track separately inside each scene
        # -----------------------------------

        candidates = []

        for scene_id, scene in group.groupby(
            "scene_id"
        ):

            scene = scene.sort_values("frame_index")

            track = select_ball_track(
                scene,
                width,
                height,
                fps
            )

            if track is None or len(track) == 0:
                continue

            strong = sum(
                p[3] >= 0.45 for p in track
            )

            mean_conf = float(
                np.mean([p[3] for p in track])
            )

            track_start = track[0][0] / fps
            track_end = track[-1][0] / fps

            nearby = scene[
                scene["frame_index"].between(
                    track[0][0] - round(fps * 0.3),
                    track[-1][0] + round(fps * 0.3)
                )
            ]

            pitch_support = float(
                nearby["pitch_detected"].mean()
            )

            # Prefer supported tracks near the
            # automatically localized delivery core.

            distance = max(
                0.0,
                core_start - track_end,
                track_start - core_end
            )

            score = (
                strong
                + 2.0 * mean_conf
                + 3.0 * pitch_support
                - 0.5 * distance
            )

            candidate = {
                "event_id": event_id,
                "scene_id": int(scene_id),
                "track": track,
                "points": len(track),
                "strong_points": strong,
                "mean_confidence": mean_conf,
                "pitch_support": pitch_support,
                "track_start": track_start,
                "track_end": track_end,
                "selection_score": score
            }

            candidates.append(candidate)

        candidates.sort(
            key=lambda c: c["selection_score"],
            reverse=True
        )

        for rank, candidate in enumerate(
            candidates, 1
        ):

            all_scene_candidates.append({
                **{
                    k: v
                    for k, v in candidate.items()
                    if k != "track"
                },
                "rank": rank
            })

        if not candidates:

            fresh_track_summary.append({
                "event_id": event_id,
                "sampled_frames": len(group),
                "ball_frames": int(
                    group["ball_detected"].sum()
                ),
                "pitch_frames": int(
                    group["pitch_detected"].sum()
                ),
                "scene_candidates": 0,
                "track_points": 0,
                "status": "No reliable track candidate"
            })

            print("No reliable track candidate")

            continue

        selected = candidates[0]

        track = selected["track"]

        # Preserve original coordinates only

        for n, x, y, confidence in track:

            fresh_track_points.append({
                "event_id": event_id,
                "scene_id": selected["scene_id"],
                "frame_index": int(n),
                "timestamp": n / fps,
                "x": float(x),
                "y": float(y),
                "confidence": float(confidence),
                "point_type": "Observed detection"
            })

        fresh_track_summary.append({
            "event_id": event_id,
            "sampled_frames": len(group),
            "ball_frames": int(
                group["ball_detected"].sum()
            ),
            "pitch_frames": int(
                group["pitch_detected"].sum()
            ),
            "scene_candidates": len(candidates),
            "track_points": len(track),
            "strong_points": selected["strong_points"],
            "pitch_support": selected["pitch_support"],
            "track_start": selected["track_start"],
            "track_end": selected["track_end"],
            "camera_cuts": len(cut_frames),
            "status": "Track candidate - review required"
        })

        # -----------------------------------
        # 5. Visual evidence review sheet
        # -----------------------------------

        frame_map = dict(zip(indices, frames))

        tiles = []

        for n, x, y, confidence in track:

            frame = frame_map[int(n)].copy()

            cv2.circle(
                frame,
                (round(x), round(y)),
                13,
                (0, 255, 255),
                3
            )

            tile = cv2.resize(
                frame,
                (480, 270)
            )

            cv2.rectangle(
                tile,
                (0, 0),
                (480, 32),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                tile,
                f"{event_id} | {n/fps:.3f}s | {confidence:.2f}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            tiles.append(tile)

        while len(tiles) % 3:

            tiles.append(
                np.zeros(
                    (270, 480, 3),
                    dtype=np.uint8
                )
            )

        sheet = np.vstack([
            np.hstack(tiles[i:i+3])
            for i in range(0, len(tiles), 3)
        ])

        cv2.imwrite(
            str(
                FRESH_TRACK_DIR /
                f"{event_id}_fresh_review.jpg"
            ),
            sheet
        )

        # -----------------------------------
        # 6. Observed 2D trajectory
        # -----------------------------------

        xs = [p[1] for p in track]
        ys = [p[2] for p in track]

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.imshow(
            cv2.cvtColor(
                frame_map[int(track[0][0])],
                cv2.COLOR_BGR2RGB
            ),
            alpha=0.6
        )

        ax.plot(
            xs, ys,
            "--",
            color="cyan",
            alpha=0.8
        )

        ax.scatter(
            xs, ys,
            color="yellow",
            edgecolors="black",
            s=50
        )

        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)

        ax.set_title(
            f"{event_id} | Candidate image-space track"
        )

        ax.set_xlabel("Image X (pixels)")
        ax.set_ylabel("Image Y (pixels)")

        fig.savefig(
            FRESH_TRACK_DIR /
            f"{event_id}_fresh_trajectory.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            "Sampled frames:", len(group),
            "| Scene candidates:", len(candidates),
            "| Selected points:", len(track),
            "| Strong points:", selected["strong_points"],
            flush=True
        )

        del frames, frame_map, tiles, sheet

    # ---------------------------------------
    # 7. Save fresh inference evidence
    # ---------------------------------------

    fresh_detection_df = pd.DataFrame(
        fresh_detections
    )

    fresh_points_df = pd.DataFrame(
        fresh_track_points
    )

    fresh_summary_df = pd.DataFrame(
        fresh_track_summary
    )

    fresh_scene_df = pd.DataFrame(
        all_scene_candidates
    )

    fresh_detection_df.to_pickle(
        FRESH_TRACK_DIR / "fresh_detections.pkl"
    )

    fresh_detection_df.to_csv(
        FRESH_TRACK_DIR / "fresh_detections.csv",
        index=False
    )

    fresh_points_df.to_csv(
        FRESH_TRACK_DIR / "fresh_track_points.csv",
        index=False
    )

    fresh_summary_df.to_csv(
        FRESH_TRACK_DIR / "fresh_tracking_summary.csv",
        index=False
    )

    fresh_scene_df.to_csv(
        FRESH_TRACK_DIR / "scene_candidates.csv",
        index=False
    )

    (FRESH_TRACK_DIR / "tracking_configuration.json").write_text(
        json.dumps({
            "frame_stride": STRIDE,
            "ball_confidence": 0.15,
            "pitch_confidence": 0.25,
            "pre_padding_seconds": PRE_PADDING,
            "post_padding_seconds": POST_PADDING,
            "camera_cut_separation": True,
            "camera_compensation": False,
            "interpolation": False,
            "coordinates": "Raw image pixels",
            "validation": "Pending"
        }, indent=2)
    )

    print("\n" + "=" * 60)
    print("FRESH TRACKING SUMMARY")
    print("=" * 60)

    print(
        fresh_summary_df.round(3)
        .to_string(index=False)
    )

    print("\nEvents processed:", len(fresh_summary_df))

    print(
        "Events with candidate tracks:",
        int(
            (fresh_summary_df["track_points"] > 0)
            .sum()
        )
    )

    print("Fresh sampled frames:", len(fresh_detection_df))
    print("Fresh selected observations:", len(fresh_points_df))

    print(
        "Review sheets:",
        len(list(
            FRESH_TRACK_DIR.glob("*_fresh_review.jpg")
        ))
    )

    print(
        "Trajectory plots:",
        len(list(
            FRESH_TRACK_DIR.glob("*_fresh_trajectory.png")
        ))
    )

    print("\nOutput folder:", FRESH_TRACK_DIR)
    print("PHASE 57 COMPLETE")

    # Preserve schema when no tracks are selected.

    if fresh_points_df.empty:

        fresh_points_df = fresh_points_df.reindex(
            columns=[
                "event_id",
                "scene_id",
                "frame_index",
                "timestamp",
                "x",
                "y",
                "confidence",
                "point_type"
            ]
        )

        fresh_points_df.to_csv(
            FRESH_TRACK_DIR / "fresh_track_points.csv",
            index=False
        )

    return {
        "detections": fresh_detection_df,
        "points": fresh_points_df,
        "summary": fresh_summary_df,
        "scene_candidates": fresh_scene_df,
        "info": info,
        "fps": fps,
        "width": width,
        "height": height,
        "output_dir": FRESH_TRACK_DIR
    }
