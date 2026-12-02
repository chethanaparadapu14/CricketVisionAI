
import cv2
import numpy as np
import pandas as pd

from pitch_geometry import (
    propose_landmarks,
    map_ground_point,
    provisional_length
)


def best_pitch(row):

    boxes = row["pitch_boxes"]

    if not boxes:
        return None

    box = max(
        boxes,
        key=lambda b: b["confidence"]
    )

    if box["confidence"] < 0.50:
        return None

    return box["xyxy"]


def read_frame(cap, n):

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))

    ok, frame = cap.read()

    if not ok:
        return None

    if abs(
        cap.get(cv2.CAP_PROP_POS_FRAMES)
        - n - 1
    ) > 0.5:
        return None

    return frame


def transfer_landmarks(
    reference,
    target,
    landmarks,
    pitch_box
):

    a = cv2.cvtColor(
        reference, cv2.COLOR_BGR2GRAY
    )

    b = cv2.cvtColor(
        target, cv2.COLOR_BGR2GRAY
    )

    x1, y1, x2, y2 = map(
        int, pitch_box
    )

    width = x2 - x1
    height = y2 - y1

    if width <= 0 or height <= 0:
        return None

    mask = np.zeros_like(a)

    hsv = cv2.cvtColor(
        reference, cv2.COLOR_BGR2HSV
    )

    white = np.uint8(
        (a > 135)
        & (hsv[:, :, 1] < 100)
    ) * 255

    white = cv2.dilate(
        white,
        np.ones((7, 7), np.uint8)
    )

    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(a.shape[1], x2)
    y2 = min(a.shape[0], y2)

    mask[y1:y2, x1:x2] = (
        white[y1:y2, x1:x2]
    )

    p = cv2.goodFeaturesToTrack(
        a,
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=7,
        mask=mask
    )

    if p is None or len(p) < 12:
        return None

    q, s1, _ = cv2.calcOpticalFlowPyrLK(
        a, b, p, None,
        winSize=(21, 21),
        maxLevel=3
    )

    if q is None or s1 is None:
        return None

    back, s2, _ = cv2.calcOpticalFlowPyrLK(
        b, a, q, None,
        winSize=(21, 21),
        maxLevel=3
    )

    if back is None or s2 is None:
        return None

    fb = np.linalg.norm(
        p.reshape(-1, 2)
        - back.reshape(-1, 2),
        axis=1
    )

    good = (
        (s1.ravel() == 1)
        & (s2.ravel() == 1)
        & (fb < 1.2)
    )

    src = p.reshape(-1, 2)[good]
    dst = q.reshape(-1, 2)[good]

    if len(src) < 12:
        return None

    H, inliers = cv2.findHomography(
        src,
        dst,
        cv2.RANSAC,
        2.5
    )

    if H is None or inliers is None:
        return None

    if not np.isfinite(H).all():
        return None

    keep = inliers.ravel().astype(bool)

    if keep.sum() < 12:
        return None

    if keep.mean() < 0.70:
        return None

    hull = cv2.convexHull(
        src[keep].astype(np.float32)
    )

    coverage = (
        cv2.contourArea(hull)
        / (width * height)
    )

    if coverage < 0.015:
        return None

    moved = cv2.perspectiveTransform(
        np.asarray(
            [landmarks],
            dtype=np.float32
        ),
        H
    )[0]

    if not np.isfinite(moved).all():
        return None

    if not cv2.isContourConvex(moved):
        return None

    old_area = abs(
        cv2.contourArea(landmarks)
    )

    new_area = abs(
        cv2.contourArea(moved)
    )

    if old_area <= 0:
        return None

    if not 0.65 <= new_area / old_area <= 1.5:
        return None

    return moved


def estimate_temporal(
    video_path,
    review,
    detections,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    cap = cv2.VideoCapture(
        str(video_path)
    )

    assert cap.isOpened()

    try:

        for candidate in review.itertuples(
            index=False
        ):

            eid = candidate.event_id
            n = int(candidate.frame_index)

            row = {
                "event_id": eid,
                "frame_index": n,
                "eligible": bool(
                    candidate.eligible_for_geometry_review
                ),
                "proposals": 0,
                "supporting_frames": 0,
                "distance_if_contact_m": None,
                "lateral_offset_if_contact_m": None,
                "distance_spread_m": None,
                "provisional_length": None,
                "geometry_status": "Unavailable",
                "ground_contact_verified": False,
                "calibration_verified": False
            }

            rows.append(row)

            if not row["eligible"]:

                row["geometry_status"] = (
                    "Association or pitch evidence insufficient"
                )

                continue

            group = detections[
                detections.event_id == eid
            ]

            current = group[
                group.frame_index == n
            ]

            if current.empty:
                continue

            current = current.iloc[0]

            target = read_frame(cap, n)

            if target is None:
                continue

            nearby = group[
                (
                    group.scene_id
                    == current.scene_id
                )
                &
                (
                    (
                        group.timestamp
                        - candidate.timestamp
                    ).abs() <= 0.35
                )
            ].copy()

            nearby["distance"] = (
                nearby.frame_index - n
            ).abs()

            nearby = nearby.sort_values(
                "distance"
            ).head(12)

            proposals = []

            for _, observation in nearby.iterrows():

                box = best_pitch(observation)

                if box is None:
                    continue

                k = int(
                    observation.frame_index
                )

                image = (
                    target
                    if k == n
                    else read_frame(cap, k)
                )

                if image is None:
                    continue

                pts = propose_landmarks(
                    image, box
                )

                if pts is None:
                    continue

                if k != n:

                    pts = transfer_landmarks(
                        image,
                        target,
                        pts,
                        box
                    )

                if pts is None:
                    continue

                try:

                    lateral, distance = (
                        map_ground_point(
                            pts,
                            (
                                candidate.x,
                                candidate.y
                            )
                        )
                    )

                except (ValueError, cv2.error):
                    continue

                if not (
                    -1.52 <= lateral <= 1.52
                    and 0 <= distance <= 20.12
                ):
                    continue

                proposals.append({
                    "frame": k,
                    "points": pts,
                    "lateral": lateral,
                    "distance": distance
                })

            row["proposals"] = len(proposals)

            if not proposals:

                row["geometry_status"] = (
                    "No usable landmark proposal"
                )

                continue

            # Compare proposals after mapping them
            # into the same target-frame coordinates.

            clusters = []

            for p in proposals:

                compatible = []

                for q in proposals:

                    corner_error = np.max(
                        np.linalg.norm(
                            p["points"] - q["points"],
                            axis=1
                        )
                    )

                    if (
                        corner_error <= 12
                        and abs(
                            p["distance"]
                            - q["distance"]
                        ) <= 0.75
                        and abs(
                            p["lateral"]
                            - q["lateral"]
                        ) <= 0.25
                    ):

                        compatible.append(q)

                clusters.append(compatible)

            clusters.sort(
                key=len,
                reverse=True
            )

            best = clusters[0]

            row["supporting_frames"] = len(best)

            if len(best) >= 2:

                if len(best) <= len(proposals)/2:

                    row["geometry_status"] = (
                        "Conflicting calibration proposals"
                    )

                    continue

                status = (
                    "Multi-frame conditional estimate"
                )

            elif (
                len(proposals) == 1
                and proposals[0]["frame"] == n
            ):

                status = (
                    "Single-frame conditional estimate"
                )

            else:

                row["geometry_status"] = (
                    "Insufficient temporal agreement"
                )

                continue

            distances = [
                p["distance"] for p in best
            ]

            offsets = [
                p["lateral"] for p in best
            ]

            distance = float(
                np.median(distances)
            )

            lateral = float(
                np.median(offsets)
            )

            spread = float(
                max(distances) - min(distances)
            ) if len(best) >= 2 else None

            classifications = {
                provisional_length(d)
                for d in distances
            }

            length = (
                classifications.pop()
                if len(classifications) == 1
                else "Borderline length"
            )

            row.update({
                "distance_if_contact_m": distance,
                "lateral_offset_if_contact_m": lateral,
                "distance_spread_m": spread,
                "provisional_length": length,
                "geometry_status": status
            })

            overlay = target.copy()

            points = best[0]["points"]

            cv2.polylines(
                overlay,
                [points.astype(np.int32)],
                True,
                (0, 255, 255),
                3
            )

            cv2.circle(
                overlay,
                (
                    round(candidate.x),
                    round(candidate.y)
                ),
                12,
                (0, 0, 255),
                3
            )

            cv2.putText(
                overlay,
                f"Conditional: {distance:.2f} m",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

            cv2.imwrite(
                str(
                    output_dir /
                    f"{eid}_temporal_geometry.jpg"
                ),
                overlay
            )

    finally:

        cap.release()

    return pd.DataFrame(rows)
