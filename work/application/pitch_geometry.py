
import cv2
import numpy as np
import pandas as pd

# Ground-plane reference coordinates.
# Origin: far-end middle stump.
# X: lateral distance from pitch centre.
# Y: distance from far-end stumps.

WORLD = np.float32([
    [-1.32, 1.22],
    [ 1.32, 1.22],
    [ 1.32, 18.90],
    [-1.32, 18.90]
])


def propose_landmarks(frame, box):

    x1, y1, x2, y2 = map(float, box)

    w = x2 - x1
    h = y2 - y1

    if w < 100 or h < 120:
        return None

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        frame, cv2.COLOR_BGR2HSV
    )

    top = cv2.morphologyEx(
        gray,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (11, 11)
        )
    )

    mask = np.uint8(
        (top > 8)
        & (gray > 140)
        & (hsv[:, :, 1] < 100)
    ) * 255

    lines = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 180,
        12,
        minLineLength=10,
        maxLineGap=4
    )

    if lines is None:
        return None

    pools = {
        k: [] for k in [
            "fl", "fr", "nl", "nr"
        ]
    }

    for x, y, X, Y in lines[:, 0]:

        if y > Y:
            x, y, X, Y = X, Y, x, y

        dy = Y - y

        if (
            dy < 10
            or dy > 0.25 * h
            or abs(X - x) > 0.45 * dy
        ):
            continue

        mid = (x + X) / 2

        for side, edge in [
            ("l", x1),
            ("r", x2)
        ]:

            if abs(mid - edge) > 0.12 * w:
                continue

            if (
                y1 - 0.08*h <= y
                and Y <= y1 + 0.32*h
            ):

                pools["f" + side].append(
                    (float(X), float(Y), dy)
                )

            if (
                y >= y2 - 0.22*h
                and Y <= y2 + 0.05*h
                and y <= y2 - 4
            ):

                pools["n" + side].append(
                    (float(x), float(y), dy)
                )

    def pairs(a, b):

        result = []

        for L in pools[a]:

            for R in pools[b]:

                if abs(
                    L[1] - R[1]
                ) > max(5, 0.025*h):

                    continue

                if not (
                    0.65*w
                    <= R[0] - L[0]
                    <= 1.25*w
                ):
                    continue

                score = (
                    L[2] + R[2]
                    - 2*abs(L[1] - R[1])
                )

                result.append(
                    (score, L, R)
                )

        return sorted(
            result, reverse=True
        )[:20]

    options = []

    for sf, fl, fr in pairs("fl", "fr"):

        for sn, nl, nr in pairs("nl", "nr"):

            fw = fr[0] - fl[0]
            nw = nr[0] - nl[0]

            gap = (
                nl[1] + nr[1]
                - fl[1] - fr[1]
            ) / 2

            if gap < 0.5*h:
                continue

            if not 1.05 <= nw/fw <= 2.5:
                continue

            if (
                nl[0] > fl[0] + 0.06*w
                or nr[0] < fr[0] - 0.06*w
            ):
                continue

            pts = np.float32([
                fl[:2],
                fr[:2],
                nr[:2],
                nl[:2]
            ])

            if not cv2.isContourConvex(pts):
                continue

            options.append(
                (sf + sn, pts)
            )

    if not options:
        return None

    options.sort(
        key=lambda q: q[0],
        reverse=True
    )

    best = options[0][1]

    # Reject materially different,
    # similarly scored proposals.

    for score, pts in options[1:]:

        if score < options[0][0]*0.90:
            break

        difference = np.max(
            np.linalg.norm(
                pts - best,
                axis=1
            )
        )

        if difference > max(10, 0.04*w):
            return None

    return best


def map_ground_point(landmarks, point):

    pts = np.asarray(
        landmarks, np.float32
    )

    if (
        pts.shape != (4, 2)
        or not np.isfinite(pts).all()
        or not cv2.isContourConvex(pts)
        or abs(cv2.contourArea(pts)) < 1000
    ):

        raise ValueError(
            "Invalid crease quadrilateral"
        )

    H = cv2.getPerspectiveTransform(
        pts, WORLD
    )

    value = cv2.perspectiveTransform(
        np.float32([[point]]),
        H
    )[0, 0]

    if not np.isfinite(value).all():

        raise ValueError(
            "Unstable homography"
        )

    return float(value[0]), float(value[1])


def provisional_length(distance):

    # Experimental classification boundaries.
    # These are project-defined, not official
    # universal cricket length boundaries.

    if distance < 0 or distance > 20.12:
        return "Outside measurement region"

    if any(
        abs(distance - boundary) < 0.5
        for boundary in [2, 5, 8]
    ):
        return "Borderline length"

    if distance < 2:
        return "Yorker region"

    if distance < 5:
        return "Full length region"

    if distance < 8:
        return "Good length region"

    return "Short length region"


def estimate_geometry(
    video_path,
    bounce_review,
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

    try:

        for candidate in bounce_review.itertuples(
            index=False
        ):

            eid = candidate.event_id
            n = int(candidate.frame_index)

            row = {
                "event_id": eid,
                "frame_index": n,
                "timestamp": candidate.timestamp,
                "geometry_status": "Unavailable",
                "landmarks_detected": False,
                "lateral_offset_if_contact_m": None,
                "distance_if_contact_m": None,
                "provisional_length": None,
                "calibration_verified": False,
                "ground_contact_verified": False,
                "orientation_assumption":
                    "Far end is batting end"
            }

            rows.append(row)

            if not bool(
                candidate.eligible_for_geometry_review
            ):

                row["geometry_status"] = (
                    "Association or pitch evidence insufficient"
                )

                continue

            matches = detections[
                (detections.event_id == eid)
                &
                (detections.frame_index == n)
            ]

            if matches.empty:
                continue

            boxes = matches.iloc[0]["pitch_boxes"]

            if not boxes:
                continue

            pitch = max(
                boxes,
                key=lambda b: b["confidence"]
            )

            if pitch["confidence"] < 0.50:
                continue

            cap.set(
                cv2.CAP_PROP_POS_FRAMES, n
            )

            ok, frame = cap.read()

            if (
                not ok
                or abs(
                    cap.get(
                        cv2.CAP_PROP_POS_FRAMES
                    ) - n - 1
                ) > 0.5
            ):

                row["geometry_status"] = (
                    "Frame decoding unavailable"
                )

                continue

            points = propose_landmarks(
                frame,
                pitch["xyxy"]
            )

            if points is None:

                row["geometry_status"] = (
                    "Reliable landmark proposal unavailable"
                )

                continue

            row["landmarks_detected"] = True

            try:

                lateral, distance = (
                    map_ground_point(
                        points,
                        (candidate.x, candidate.y)
                    )
                )

            except ValueError:

                row["geometry_status"] = (
                    "Unstable transformation"
                )

                continue

            if not (
                -1.52 <= lateral <= 1.52
                and 0 <= distance <= 20.12
            ):

                row["geometry_status"] = (
                    "Outside expected pitch region"
                )

                continue

            row.update({
                "geometry_status":
                    "Conditional ground-plane estimate",
                "lateral_offset_if_contact_m":
                    lateral,
                "distance_if_contact_m":
                    distance,
                "provisional_length":
                    provisional_length(distance)
            })

            overlay = frame.copy()

            cv2.polylines(
                overlay,
                [points.astype(np.int32)],
                True,
                (0, 255, 255),
                3
            )

            for i, (x, y) in enumerate(points):

                cv2.circle(
                    overlay,
                    (round(x), round(y)),
                    6,
                    (0, 255, 255),
                    -1
                )

                cv2.putText(
                    overlay,
                    str(i+1),
                    (round(x)+8, round(y)-8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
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

            cv2.imwrite(
                str(
                    output_dir /
                    f"{eid}_geometry.jpg"
                ),
                overlay
            )

    finally:

        cap.release()

    return pd.DataFrame(rows)
