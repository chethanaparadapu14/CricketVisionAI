from __future__ import annotations

import math as math

import numpy as np

def select_ball_track(group, width, height, fps):

    diagonal = math.hypot(width, height)

    nodes = []
    paths = []

    ordered = group.sort_values("frame_index")

    differences = np.diff(
        ordered["frame_index"].unique()
    )

    stride = (
        float(np.median(differences))
        if len(differences) else 1.0
    )

    # Collect original detector observations

    for _, row in ordered.iterrows():

        for box in row["ball_boxes"]:

            x = float(box["center_x"])
            y = float(box["center_y"])
            confidence = float(box["confidence"])

            if (
                confidence >= 0.15
                and 0 <= x < width
                and 0 <= y < height
            ):

                nodes.append((
                    int(row["frame_index"]),
                    x, y, confidence
                ))

    # Beam search through candidate observations

    for j, b in enumerate(nodes):

        frame, x, y, confidence = b

        current = [(confidence, (j,))]

        for i, a in enumerate(nodes[:j]):

            dt = (frame - a[0]) / fps

            if not 0 < dt <= 0.20001:
                continue

            distance = math.hypot(
                x - a[1], y - a[2]
            ) / diagonal

            # Reject excessive apparent speed

            if distance / dt > 1.8:
                continue

            for score, indices in paths[i]:

                duration = (
                    frame - nodes[indices[0]][0]
                ) / fps

                if duration > 1.2:
                    continue

                # Penalize missing observations

                penalty = 0.35 * max(
                    0, dt * fps / stride - 1
                )

                # Penalize sudden velocity changes

                if len(indices) >= 2:

                    z = nodes[indices[-2]]

                    previous_dt = (
                        a[0] - z[0]
                    ) / fps

                    velocity_change = math.hypot(
                        (x - a[1]) / dt
                        - (a[1] - z[1]) / previous_dt,

                        (y - a[2]) / dt
                        - (a[2] - z[2]) / previous_dt
                    ) / diagonal

                    penalty += 0.16 * min(
                        velocity_change, 4
                    )

                new_score = (
                    score + confidence + 0.20
                    - penalty
                )

                current.append((
                    new_score,
                    indices + (j,)
                ))

        paths.append(
            sorted(current, reverse=True)[:16]
        )

    # Evaluate complete candidate paths

    valid = []

    for alternatives in paths:

        for score, indices in alternatives:

            track = [nodes[i] for i in indices]

            if len(track) < 5:
                continue

            strong = sum(
                p[3] >= 0.45 for p in track
            )

            if strong < 3:
                continue

            duration = (
                track[-1][0] - track[0][0]
            ) / fps

            travel = sum(
                math.hypot(
                    b[1] - a[1],
                    b[2] - a[2]
                )
                for a, b in zip(track, track[1:])
            ) / diagonal

            density = (
                (len(track) - 1)
                / max(
                    1,
                    (track[-1][0] - track[0][0])
                    / stride
                )
            )

            if duration < 0.25:
                continue

            if travel < 0.025:
                continue

            if density < 0.60:
                continue

            valid.append((score, track))

    if not valid:
        return []

    # Prefer the earliest credible moving sequence

    def first_strong(track):

        return next(
            p[0] for p in track if p[3] >= 0.45
        )

    earliest = min(
        first_strong(track)
        for _, track in valid
    )

    eligible = [
        (score, track)
        for score, track in valid
        if first_strong(track)
        <= earliest + round(fps * 0.1333)
    ]

    selected = max(
        eligible, key=lambda item: item[0]
    )[1].copy()

    # Remove an isolated weak terminal observation
    # when its velocity strongly disagrees with
    # the preceding track.

    if len(selected) > 5:

        a, b, c = selected[-3:]

        dt1 = (b[0] - a[0]) / fps
        dt2 = (c[0] - b[0]) / fps

        change = math.hypot(
            (c[1] - b[1]) / dt2
            - (b[1] - a[1]) / dt1,

            (c[2] - b[2]) / dt2
            - (b[2] - a[2]) / dt1

        ) / diagonal

        if c[3] < 0.45 and change > 1.0:

            selected.pop()

    return selected

