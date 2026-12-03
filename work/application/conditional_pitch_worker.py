
import sys
import cv2
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

cv2.setNumThreads(2)

output = Path(sys.argv[1])

WORLD = np.float32([[-1.32, 1.22], [1.32, 1.22], [1.32, 18.9], [-1.32, 18.9]])

SETTINGS = [(165, 105), (170, 105), (175, 105), (180, 105), (175, 85), (175, 95), (175, 115)]

def extract_pairs(frame, threshold, saturation):
    h, w = frame.shape[:2]
    scale = w / 1280
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = np.uint8((gray > threshold) & (hsv[:, :, 1] < saturation))
    lines = cv2.HoughLinesP(white * 255, 1, np.pi / 360, max(8, round(10 * scale)), minLineLength=max(10, round(15 * scale)), maxLineGap=max(2, round(4 * scale)))
    if lines is None:
        return ([], [])
    segments = []
    for x, y, X, Y in lines[:, 0].astype(float):
        if y > Y:
            x, y, X, Y = (X, Y, x, y)
        dy = Y - y
        if not (0.02 * h <= dy <= 0.13 * h and abs(X - x) <= 0.28 * dy):
            continue
        if not (0.12 * w <= (x + X) / 2 <= 0.88 * w and 0.18 * h <= y and (Y <= 0.9 * h)):
            continue
        slope = (X - x) / dy

        def extend(start, direction):
            end = start
            for yy in range(round(start) + direction, round(start) + direction * (round(0.025 * h) + 1), direction):
                if not 0 <= yy < h:
                    break
                xx = round(x + slope * (yy - y))
                r = max(2, round(3 * scale))
                if not r <= xx < w - r:
                    break
                if white[yy, xx - r:xx + r + 1].sum() >= 2:
                    end = yy
                if abs(yy - end) > 2:
                    break
            return end
        y0 = extend(y, -1)
        y1 = extend(Y, 1)
        segments.append((x + slope * (y0 - y), y0, x + slope * (y1 - y), y1, y1 - y0))

    def pairs(far):
        found = []
        for left in segments:
            for right in segments:
                if left[0] >= right[0] or left[2] >= right[2]:
                    continue
                a = np.array(left[2:4] if far else left[:2])
                b = np.array(right[2:4] if far else right[:2])
                width = b[0] - a[0]
                mid = (a + b) / 2
                if not (0.13 * w <= width <= 0.48 * w and 0.3 * w <= mid[0] <= 0.7 * w and (abs(a[1] - b[1]) <= 0.009 * h)):
                    continue
                if far:
                    if not 0.18 * h <= mid[1] <= 0.66 * h:
                        continue
                elif not 0.5 * h <= mid[1] <= 0.88 * h:
                    continue
                if left[2] - left[0] > 2 * scale or right[2] - right[0] < -2 * scale:
                    continue
                if min(left[4], right[4]) / max(left[4], right[4]) < 0.5:
                    continue
                score = left[4] + right[4] - 3 * abs(a[1] - b[1])
                found.append((score, a, b))
        return sorted(found, key=lambda item: item[0], reverse=True)[:100]
    return (pairs(True), pairs(False))

def propose(frame, threshold, saturation):
    h, w = frame.shape[:2]
    far, near = extract_pairs(frame, threshold, saturation)
    proposals = []
    for sf, a, b in far:
        for sn, d, c in near:
            fw = b[0] - a[0]
            nw = c[0] - d[0]
            gap = (c[1] + d[1] - a[1] - b[1]) / 2
            if not (0.22 * h <= gap <= 0.65 * h and 1.08 <= nw / fw <= 2.3):
                continue
            if d[0] > a[0] + 0.03 * w or c[0] < b[0] - 0.03 * w:
                continue
            if abs((a[0] + b[0] - c[0] - d[0]) / 2) > 0.08 * w:
                continue
            points = np.float32([a, b, c, d])
            if not cv2.isContourConvex(points):
                continue
            proposals.append((sf + sn, points))
    if not proposals:
        return None
    proposals.sort(key=lambda item: item[0], reverse=True)
    best = proposals[0][1]
    for score, candidate in proposals[1:]:
        if score < proposals[0][0] * 0.95:
            break
        difference = np.max(np.linalg.norm(candidate - best, axis=1))
        if difference > 0.012 * w:
            return None
    return best

def consensus(proposals, width):
    if len(proposals) < 2:
        return (None, [])
    proposals = np.asarray(proposals)
    tolerance = max(4, 0.0065 * width)
    groups = []
    for i in range(len(proposals)):
        errors = np.linalg.norm(proposals - proposals[i], axis=2).max(axis=1)
        groups.append(np.flatnonzero(errors <= tolerance))
    indices = max(groups, key=len)
    if len(indices) < 2:
        return (None, [])
    if len(indices) <= len(proposals) / 2:
        return (None, [])
    selected = proposals[indices]
    centre = np.median(selected, axis=0).astype(np.float32)
    return (centre, selected.tolist())

def project(points, H):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(-1, 2)

def read_frame(cap, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'Frame {n} unavailable')
    if abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - n - 1) > 0.5:
        raise RuntimeError('Unexpected decoded frame')
    return frame

def transfer_optical_flow(cap, start, end, anchors):
    reference = read_frame(cap, start)
    h, w = reference.shape[:2]
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    far_y = anchors[:2, 1].mean()
    near_y = anchors[2:, 1].mean()
    gap = near_y - far_y
    y0 = max(0, int(far_y + 0.04 * gap))
    y1 = min(int(0.85 * h), int(near_y + 0.18 * gap))
    left = max(0, int(anchors[3, 0] - 0.03 * w))
    right = min(w, int(anchors[2, 0] + 0.03 * w))
    mask[y0:y1, int(0.07 * w):left] = 255
    mask[y0:y1, right:int(0.93 * w)] = 255
    features = cv2.goodFeaturesToTrack(gray, maxCorners=1200, qualityLevel=0.005, minDistance=7, mask=mask, blockSize=7)
    if features is None or len(features) < 40:
        return (None, {})
    initial = features.copy()
    current = features.copy()
    previous = gray
    for n in range(start + 1, end + 1):
        frame = read_frame(cap, n)
        target = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(previous, target, current, None, winSize=(31, 31), maxLevel=3)
        if next_points is None:
            return (None, {})
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(target, previous, next_points, None, winSize=(31, 31), maxLevel=3)
        if back is None:
            return (None, {})
        error = np.linalg.norm(current - back, axis=2).ravel()
        valid = (status.ravel() == 1) & (back_status.ravel() == 1) & (error <= 1.0) & np.isfinite(next_points.reshape(-1, 2)).all(axis=1)
        initial = initial[valid]
        current = next_points[valid]
        if len(current) < 30:
            return (None, {})
        previous = target
    a = initial.reshape(-1, 2)
    b = current.reshape(-1, 2)
    H, inliers = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if H is None or inliers is None:
        return (None, {})
    valid = inliers.ravel().astype(bool)
    if valid.sum() < 30:
        return (None, {})
    errors = np.linalg.norm(project(a[valid], H) - b[valid], axis=1)
    spread = np.ptp(a[valid], axis=0)
    evidence = {'inliers': int(valid.sum()), 'inlier_ratio': float(valid.mean()), 'median_error_px': float(np.median(errors))}
    if valid.mean() < 0.65 or np.median(errors) > 1.5 or spread[0] < 0.39 * w or (spread[1] < 0.2 * h):
        return (None, evidence)
    return (H, evidence)

def transfer_sift(cap, start, end, anchors):
    reference = read_frame(cap, start)
    target = read_frame(cap, end)
    a = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    h, w = a.shape
    mask_a = np.zeros_like(a)
    mask_b = np.zeros_like(b)
    far_y = anchors[:2, 1].mean()
    near_y = anchors[2:, 1].mean()
    gap = near_y - far_y
    y0 = max(int(0.18 * h), int(far_y - 0.25 * gap))
    y1 = min(int(0.85 * h), int(near_y + 0.18 * gap))
    left = max(0, int(anchors[3, 0] - 0.03 * w))
    right = min(w, int(anchors[2, 0] + 0.03 * w))
    mask_a[y0:y1, int(0.04 * w):left] = 255
    mask_a[y0:y1, right:int(0.96 * w)] = 255
    mask_b[int(0.18 * h):int(0.86 * h), :] = 255
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.008, edgeThreshold=12)
    k1, d1 = sift.detectAndCompute(a, mask_a)
    k2, d2 = sift.detectAndCompute(b, mask_b)
    evidence = {'method': 'SIFT reciprocal matching'}
    if d1 is None or d2 is None:
        return (None, evidence)
    if len(d1) < 2 or len(d2) < 2:
        return (None, evidence)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(d1, d2, k=2)
    backward = matcher.knnMatch(d2, d1, k=2)
    ratio = 0.7
    reciprocal = {}
    for pair in backward:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            reciprocal[m.queryIdx] = m.trainIdx
    good = []
    for pair in forward:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance and reciprocal.get(m.trainIdx) == m.queryIdx:
            good.append(m)
    evidence['matches'] = len(good)
    if len(good) < 40:
        return (None, evidence)
    x = np.float32([k1[m.queryIdx].pt for m in good])
    y = np.float32([k2[m.trainIdx].pt for m in good])
    tolerance = 2.0 * w / 1280
    cv2.setRNGSeed(42)
    H, inliers = cv2.findHomography(x, y, cv2.RANSAC, tolerance)
    if H is None or inliers is None:
        return (None, evidence)
    if not np.isfinite(H).all():
        return (None, evidence)
    valid = inliers.ravel().astype(bool)
    if valid.sum() < 30:
        return (None, evidence)
    error = np.linalg.norm(project(x[valid], H) - y[valid], axis=1)
    spread = np.ptp(x[valid], axis=0)
    centre = anchors[:, 0].mean()
    left_support = int((x[valid, 0] < centre).sum())
    right_support = int((x[valid, 0] >= centre).sum())
    evidence.update({'inliers': int(valid.sum()), 'inlier_ratio': float(valid.mean()), 'median_error_px': float(np.median(error)), 'horizontal_spread_px': float(spread[0]), 'vertical_spread_px': float(spread[1]), 'left_support': left_support, 'right_support': right_support})
    if valid.mean() < 0.65 or np.median(error) > 1.5 * w / 1280 or spread[0] < 0.39 * w or (spread[1] < 0.2 * h) or (min(left_support, right_support) < 10):
        evidence['reason'] = 'Alignment quality insufficient'
        return (None, evidence)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(x))
    count = max(8, len(x) // 5)
    held_out = order[:count]
    training = order[count:]
    if len(training) < 30:
        return (None, evidence)
    H_test, _ = cv2.findHomography(x[training], y[training], cv2.RANSAC, tolerance)
    if H_test is None:
        return (None, evidence)
    held_error = np.linalg.norm(project(x[held_out], H_test) - y[held_out], axis=1)
    if not np.isfinite(held_error).all():
        return (None, evidence)
    evidence.update({'held_out_matches': len(held_out), 'held_out_median_error_px': float(np.median(held_error)), 'held_out_agreement': float(np.mean(held_error <= 3 * w / 1280))})
    if np.median(held_error) > 2 * w / 1280 or np.mean(held_error <= 3 * w / 1280) < 0.8:
        evidence['reason'] = 'Held-out alignment check failed'
        return (None, evidence)
    transferred = project(anchors, H)
    if not np.isfinite(transferred).all() or not cv2.isContourConvex(transferred.astype(np.float32)):
        return (None, evidence)
    evidence['status'] = 'Alignment accepted'
    return (H, evidence)

def transfer(cap, start, end, anchors):
    H, evidence = transfer_optical_flow(cap, start, end, anchors)
    if H is not None:
        evidence['method'] = 'Optical flow'
        return (H, evidence)
    print('Optical flow insufficient; evaluating SIFT fallback...')
    fallback_H, fallback_evidence = transfer_sift(cap, start, end, anchors)
    fallback_evidence['optical_flow_attempt'] = evidence
    return (fallback_H, fallback_evidence)

# --------------------------------------------------
# Camera consistency diagnostics
# --------------------------------------------------

def camera_diagnostics(anchors, width, height):

    H = cv2.getPerspectiveTransform(
        WORLD, anchors
    )

    C = np.array([
        [1, 0, -width/2],
        [0, 1, -height/2],
        [0, 0, 1]
    ])

    a, b = (C @ H)[:, :2].T

    values = {}

    equations = {
        "orthogonal": (
            -np.dot(a[:2], b[:2]),
            a[2]*b[2]
        ),
        "equal_norm": (
            np.dot(b[:2], b[:2])
            - np.dot(a[:2], a[:2]),
            a[2]**2 - b[2]**2
        )
    }

    for name, (num, den) in equations.items():

        if abs(den) < 1e-12:

            values[name] = None
            continue

        f2 = float(num/den)

        values[name] = (
            float(np.sqrt(f2))
            if np.isfinite(f2) and f2 > 0
            else None
        )

    x = values["orthogonal"]
    y = values["equal_norm"]

    values["consistent_focal_assumptions"] = (
        x is not None
        and y is not None
        and abs(x-y)/max(x,y) <= 0.15
    )

    return values


# --------------------------------------------------
# Evaluate an automatically selected reference
# --------------------------------------------------

def evaluate_reference(
    cap, reference_id, bounce, target_far
):

    target_id = int(bounce.frame_index)

    reference = read_frame(cap, reference_id)

    h, w = reference.shape[:2]

    record = {
        "reference_frame": reference_id,
        "accepted": False
    }

    proposals = []

    for threshold, saturation in SETTINGS:

        proposal = propose(
            reference, threshold, saturation
        )

        if proposal is not None:
            proposals.append(proposal)

    anchors, supporting = consensus(
        proposals, w
    )

    record["proposals"] = len(proposals)
    record["supporting_proposals"] = len(supporting)

    if anchors is None:

        record["reason"] = (
            "Unstable reference landmarks"
        )

        return record

    record["anchors"] = anchors.tolist()

    record["camera_diagnostics"] = (
        camera_diagnostics(anchors, w, h)
    )

    H, evidence = transfer(
        cap, reference_id, target_id, anchors
    )

    record["alignment"] = evidence

    if H is None:

        record["reason"] = (
            "Ground alignment insufficient"
        )

        return record

    transferred = project(anchors, H)

    if not (
        np.isfinite(transferred).all()
        and cv2.isContourConvex(transferred)
    ):

        record["reason"] = "Invalid geometry"
        return record

    errors = np.linalg.norm(
        transferred[:2] - target_far,
        axis=1
    )

    record["target_errors_px"] = errors.tolist()

    if np.max(errors) > 8*w/1280:

        record["reason"] = (
            "Target landmark mismatch"
        )

        return record

    metric = cv2.getPerspectiveTransform(
        transferred.astype(np.float32),
        WORLD
    )

    lateral, distance = project(
        [[bounce.x, bounce.y]],
        metric
    )[0]

    if not (
        np.isfinite([lateral, distance]).all()
        and -1.52 <= lateral <= 1.52
        and 0 <= distance <= 20.12
    ):

        record["reason"] = (
            "Outside expected pitch region"
        )

        return record

    estimates = []

    for proposal in supporting:

        q = project(proposal, H)

        if not (
            np.isfinite(q).all()
            and cv2.isContourConvex(q)
        ):
            continue

        matrix = cv2.getPerspectiveTransform(
            q.astype(np.float32), WORLD
        )

        value = project(
            [[bounce.x, bounce.y]],
            matrix
        )[0]

        if np.isfinite(value).all():

            estimates.append(value)

    if len(estimates) < 2:

        record["reason"] = (
            "Insufficient sensitivity evidence"
        )

        return record

    spread = np.ptp(
        np.asarray(estimates), axis=0
    )

    record["proposal_spread_m"] = (
        spread.tolist()
    )

    if spread[0] > 0.50 or spread[1] > 1.50:

        record["reason"] = (
            "Unstable metric coordinates"
        )

        return record

    record.update({
        "accepted": True,
        "lateral_m": float(lateral),
        "distance_m": float(distance),
        "reference_to_target": H.tolist(),
        "target_to_pitch": metric.tolist(),
        "transferred_landmarks": (
            transferred.tolist()
        )
    })

    return record


# --------------------------------------------------
# Evaluate distinct deliveries
# --------------------------------------------------

# Test dataset selection only.
# Calibration functions do not use event IDs.


source_video = Path(sys.argv[2])
source_root = Path(sys.argv[3])

review = pd.read_csv(
    source_root /
    "delivery_analysis/quality_review/bounce_review.csv"
)

bounces = pd.read_csv(
    source_root /
    "delivery_analysis/bounce_candidates.csv"
)

tracks = pd.read_csv(
    source_root /
    "phase57_tracking/fresh_track_points.csv"
)

cases = []

required = {
    "event_id",
    "frame_index",
    "pitch_supported",
    "eligible_for_geometry_review"
}

if required.issubset(review.columns):

    eligible = review[
        review.pitch_supported.astype(str)
            .str.lower().eq("true")
        &
        review.eligible_for_geometry_review.astype(str)
            .str.lower().eq("true")
    ]

    for event, group in eligible.groupby("event_id"):

        # Avoid ambiguous or duplicated bounce candidates.

        if len(group) != 1:

            print("WITHHELD: ambiguous bounce", event)
            continue

        frame = int(group.iloc[0].frame_index)

        raw = bounces[
            (bounces.event_id == event)
            & bounces.pitch_supported.astype(str)
                .str.lower().eq("true")
        ]

        if len(raw) != 1:
            continue

        if int(raw.iloc[0].frame_index) != frame:
            continue

        matching = tracks[
            (tracks.event_id == event)
            & (tracks.frame_index == frame)
        ]

        if len(matching) != 1:
            continue

        cases.append((
            source_video,
            source_root,
            event
        ))

print("Automatically eligible deliveries:", len(cases))


positions = []
reports = []

for video, root, event in cases:

    print("\n" + "="*60)
    print("EVENT:", event)

    tracks = pd.read_csv(
        root/"phase57_tracking/fresh_track_points.csv"
    )

    bounces = pd.read_csv(
        root/"delivery_analysis/bounce_candidates.csv"
    )

    match = bounces[
        (bounces.event_id == event)
        & bounces.pitch_supported.astype(str)
            .str.lower().eq("true")
    ]

    assert len(match) == 1

    bounce = match.iloc[0]
    target_id = int(bounce.frame_index)

    track = tracks[tracks.event_id == event]

    scene = track.loc[
        track.frame_index == target_id,
        "scene_id"
    ].iloc[0]

    track = track[
        track.scene_id == scene
    ]

    references = sorted(set(
        track.loc[
            track.frame_index < target_id,
            "frame_index"
        ].astype(int)
    ))

    # Bound the number of calibration attempts.

    if len(references) > 6:

        indices = np.linspace(
            0, len(references)-1, 6
        ).astype(int)

        references = [
            references[i] for i in indices
        ]

    # Experimental: also inspect intermediate
    # frames within the observed pre-bounce interval.

    if references:

        original_references = set(references)

        candidates = list(range(
            min(references),
            target_id
        ))

        additional = [
            n for n in candidates
            if n not in original_references
        ]

        if len(additional) > 6:

            indices = np.linspace(
                0, len(additional)-1, 6
            ).astype(int)

            additional = [
                additional[i] for i in indices
            ]

        references = sorted(
            original_references | set(additional)
        )

    print("Reference frames:", references)

    report = {
        "event_id": event,
        "bounce_frame": target_id,
        "attempts": [],
        "projection_accepted": False,
        "calibration_verified": False,
        "ground_contact_verified": False
    }

    reports.append(report)

    cap = cv2.VideoCapture(str(video))

    assert cap.isOpened()

    try:

        target = read_frame(cap, target_id)

        h, w = target.shape[:2]

        # Independently identify the target's
        # visible far-end crease.

        target_proposals = []

        for threshold, saturation in SETTINGS:

            far, _ = extract_pairs(
                target, threshold, saturation
            )

            if far:

                target_proposals.append(
                    np.float32(far[0][1:])
                )

        target_far, supporting = consensus(
            target_proposals, w
        )

        if target_far is None:

            report["reason"] = (
                "Target landmark check unavailable"
            )

            print("WITHHELD:", report["reason"])
            continue

        for reference_id in references:

            print("\nReference:", reference_id)

            try:

                record = evaluate_reference(
                    cap,
                    reference_id,
                    bounce,
                    target_far
                )

            except (
                cv2.error,
                RuntimeError,
                np.linalg.LinAlgError
            ) as error:

                record = {
                    "reference_frame": reference_id,
                    "accepted": False,
                    "reason": str(error)
                }

            report["attempts"].append(record)

            if record["accepted"]:

                print(
                    "ACCEPTED:",
                    round(record["lateral_m"], 3),
                    round(record["distance_m"], 3)
                )

                print(
                    "Camera diagnostics:",
                    record["camera_diagnostics"]
                )

            else:

                print(
                    "WITHHELD:",
                    record.get("reason")
                )

        accepted = [
            item for item in report["attempts"]
            if item["accepted"]
        ]

        print(
            "\nAccepted references:",
            len(accepted), "/", len(references)
        )

        if not accepted:

            report["reason"] = (
                "No acceptable reference frame"
            )

            continue

        estimates = np.array([
            [item["lateral_m"], item["distance_m"]]
            for item in accepted
        ])

        spread = np.ptp(
            estimates, axis=0
        )

        if spread[0] > 0.50 or spread[1] > 1.50:

            report["reason"] = (
                "Disagreement between reference frames"
            )

            print("WITHHELD:", report["reason"])

            continue

        lateral, distance = np.median(
            estimates, axis=0
        )

        status = (
            "Multiple-reference conditional estimate"
            if len(accepted) >= 2
            else "Single-reference conditional estimate"
        )

        positions.append({
            "event_id": event,
            "frame_index": target_id,
            "lateral_m": float(lateral),
            "distance_m": float(distance),
            "accepted_references": len(accepted),
            "status": status
        })

        report.update({
            "projection_accepted": True,
            "reference_spread_m": spread.tolist(),
            "status": status
        })

        print("\nFINAL CONDITIONAL POSITION")
        print("Lateral:", round(float(lateral), 3), "m")
        print("Distance:", round(float(distance), 3), "m")
        print("Reference support:", len(accepted))
        print("Status:", status)

        # Preserve the accepted calibration overlay.

        best = min(
            accepted,
            key=lambda item: max(
                item["target_errors_px"]
            )
        )

        overlay = target.copy()

        polygon = np.asarray(
            best["transferred_landmarks"]
        )

        cv2.polylines(
            overlay,
            [np.rint(polygon).astype(np.int32)],
            True,
            (255,255,0),
            2
        )

        cv2.drawMarker(
            overlay,
            (round(bounce.x), round(bounce.y)),
            (0,140,255),
            cv2.MARKER_DIAMOND,
            24, 3
        )

        cv2.imwrite(
            str(output/f"{event}_calibration.jpg"),
            overlay
        )

    finally:

        cap.release()

# --------------------------------------------------
# Conditional physical pitch distribution
# --------------------------------------------------

if positions:

    df = pd.DataFrame(positions)

    df.to_csv(
        output/"conditional_bounce_positions.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(11,9)
    )

    for ax in axes:

        ax.set_facecolor("#174b35")

        ax.add_patch(
            plt.Rectangle(
                (-1.52,0),3.04,20.12,
                color="#c7b28b"
            )
        )

        for y in [0,1.22,18.90,20.12]:

            ax.plot(
                [-1.52,1.52], [y,y],
                color="white"
            )

        ax.set_xlim(-2.5,2.5)
        ax.set_ylim(21,-1)
        ax.set_aspect("equal")

        ax.set_xlabel("Lateral offset (m)")
        ax.set_ylabel("Distance from far stumps (m)")

    axes[0].scatter(
        df.lateral_m,
        df.distance_m,
        color="#f97316",
        edgecolors="white",
        marker="D",
        s=90,
        zorder=5
    )

    for row in df.itertuples():

        axes[0].annotate(
            row.event_id,
            (row.lateral_m,row.distance_m),
            xytext=(8,5),
            textcoords="offset points",
            color="white"
        )

    axes[0].set_title(
        "Conditional bounce locations"
    )

    if len(df) >= 2:

        counts, xe, ye = np.histogram2d(
            df.lateral_m,
            df.distance_m,
            bins=[
                np.linspace(-1.52,1.52,9),
                np.linspace(0,20.12,21)
            ]
        )

        mesh = axes[1].pcolormesh(
            xe, ye,
            np.ma.masked_equal(counts.T,0),
            cmap="YlOrRd",
            shading="flat",
            vmin=0,
            vmax=max(1,counts.max())
        )

        fig.colorbar(
            mesh,
            ax=axes[1],
            label="Candidate count"
        )

        axes[1].set_title(
            "Conditional bounce count heatmap"
        )

    else:

        axes[1].set_title(
            "Heatmap unavailable: insufficient samples"
        )

    fig.suptitle(
        "CricketVision AI — Adaptive Pitch Calibration"
    )

    fig.text(
        0.5,0.02,
        f"{len(df)} candidate locations | "
        "Assumed common far-end orientation | "
        "Physical verification pending",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0,0.05,1,0.95]
    )

    fig.savefig(
        output/"adaptive_pitch_map.png",
        dpi=160
    )

    plt.close(fig)

(output/"adaptive_geometry_report.json").write_text(
    json.dumps(reports, indent=2)
)

print("\n" + "="*60)
print("ADAPTIVE CALIBRATION COMPLETE")
print("="*60)

print("Distinct deliveries:", len(reports))
print("Conditional bounce positions:", len(positions))
print("Verified physical positions: 0")
print("Physical airborne trajectory: NOT ESTABLISHED")
print("Manual pixel coordinates: NONE")
