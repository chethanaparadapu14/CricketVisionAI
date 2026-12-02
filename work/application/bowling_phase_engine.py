import numpy as np
import pandas as pd

def phase_features(p):

    p = p.sort_values(
        "frame_index"
    ).reset_index(drop=True)

    t = p.timestamp.to_numpy(float)
    xy = p[["x", "y"]].to_numpy(float)

    dt = np.diff(t)

    assert len(t) >= 2
    assert (dt > 0).all()

    v = np.diff(
        xy, axis=0
    ) / dt[:, None]

    speed = np.linalg.norm(v, axis=1)

    scale = max(float(np.median(speed)), 1.0)

    before = np.vstack([v[0], v])
    after = np.vstack([v, v[-1]])

    a = np.linalg.norm(before, axis=1)
    b = np.linalg.norm(after, axis=1)

    cosine = (
        (before * after).sum(axis=1)
        / np.maximum(a * b, 1e-9)
    )

    return pd.DataFrame({

        "relative_time":
            (t - t[0]) / max(t[-1] - t[0], 1e-9),

        "confidence": p.confidence,

        "speed_before": np.log1p(a / scale),

        "speed_after": np.log1p(b / scale),

        "direction_change":
            np.clip(cosine, -1, 1),

        "horizontal_before":
            abs(before[:, 0]) / np.maximum(a, 1e-9),

        "horizontal_after":
            abs(after[:, 0]) / np.maximum(b, 1e-9),

        "velocity_change":
            np.log1p(
                np.linalg.norm(
                    after - before, axis=1
                ) / scale
            ),

        "track_duration": t[-1] - t[0],

        "track_size": len(p)
    })


def optimize_interval(group):

    p = group.reset_index(drop=True)

    probability = np.clip(
        p.phase_probability.to_numpy(float),
        0.000001,
        0.999999
    )

    t = p.timestamp.to_numpy(float)

    scenes = p.scene_id.to_numpy()

    confidence = p.confidence.to_numpy(float)

    evidence = np.log(
        probability / (1 - probability)
    )

    best_score = 0.0

    best_interval = None

    n = len(p)

    for start in range(n):

        for end in range(start + 4, n):

            ids = np.arange(start, end + 1)

            duration = t[end] - t[start]

            if duration > 1.20:

                break

            if duration < 0.25:

                continue

            if len(set(scenes[ids])) != 1:

                continue

            gaps = np.diff(t[ids])

            if not (
                (gaps > 0).all()
                and (gaps <= 0.20001).all()
            ):

                continue

            if (confidence[ids] >= 0.45).sum() < 3:

                continue

            if probability[ids].mean() < 0.60:

                continue

            if probability[start] < 0.50:

                continue

            if probability[end] < 0.50:

                continue

            # Allow isolated weak classifier observations,
            # but penalize their negative evidence.

            score = float(
                evidence[ids].sum()
            )

            if score > best_score:

                best_score = score

                best_interval = ids

    mask = np.zeros(n, dtype=bool)

    if best_interval is not None:

        mask[best_interval] = True

    return mask



def propose_bowling_phase(points, model):

    required = {
        "event_id",
        "scene_id",
        "frame_index",
        "timestamp",
        "x",
        "y",
        "confidence"
    }

    assert required.issubset(points.columns)

    candidates = []
    audit = []

    for eid, group in points.groupby(
        "event_id",
        sort=False
    ):

        p = group.sort_values(
            "frame_index"
        ).reset_index(drop=True)

        selected = p.iloc[0:0].copy()

        status = "Insufficient phase evidence"

        valid = (
            len(p) >= 5
            and not p.frame_index.duplicated().any()
            and p.scene_id.nunique() == 1
            and p.scene_id.notna().all()
            and np.isfinite(
                p[[
                    "frame_index",
                    "timestamp",
                    "x",
                    "y",
                    "confidence"
                ]].to_numpy(float)
            ).all()
            and p.confidence.between(0, 1).all()
            and (np.diff(p.timestamp) > 0).all()
        )

        if valid:

            features = phase_features(p)

            if np.isfinite(
                features.to_numpy(float)
            ).all():

                p["phase_probability"] = (
                    model.predict_proba(features)[:, 1]
                )

                mask = optimize_interval(p)

                selected = p.loc[mask].copy()

        if not selected.empty:

            status = (
                "Automatic bowling-phase candidate"
                " - review required"
            )

            candidates.append(selected)

        audit.append({

            "event_id": eid,

            "input_points": len(p),

            "selected_points": len(selected),

            "excluded_points":
                len(p) - len(selected),

            "first_frame":
                int(selected.frame_index.min())
                if not selected.empty else None,

            "last_frame":
                int(selected.frame_index.max())
                if not selected.empty else None,

            "status": status,

            "verified_ball_identity": False,

            "verified_physical_geometry": False
        })

    if candidates:

        output = pd.concat(
            candidates,
            ignore_index=True
        )

    else:

        output = points.iloc[0:0].copy()

        output["phase_probability"] = pd.Series(
            dtype=float
        )

    return output, pd.DataFrame(audit)
