
import shutil
import pandas as pd
import numpy as np

from tracking_retry_engine import track_deliveries


def overlap_fraction(a, b, c, d):

    intersection = max(
        0.0,
        min(b, d) - max(a, c)
    )

    denominator = min(b-a, d-c)

    return (
        intersection / denominator
        if denominator > 0
        else 0.0
    )


def plan_recovery(events, plan, summary):

    old = summary.set_index("event_id")
    plan = plan.set_index("event_id")

    accepted = []
    problems = []
    bounds = {}

    for event in events.sort_values(
        "refined_timestamp"
    ).itertuples(index=False):

        eid = event.event_id

        if eid not in old.index or eid not in plan.index:
            continue

        row = old.loc[eid]

        lower = float(plan.loc[eid, "clip_start"])
        upper = float(event.refined_timestamp)

        reason = None

        if int(row.track_points) == 0:

            reason = "Missing track"

        else:

            for previous in accepted:

                fraction = overlap_fraction(
                    row.track_start,
                    row.track_end,
                    previous["start"],
                    previous["end"]
                )

                if fraction >= 0.50:

                    reason = "Overlapping track"

                    lower = max(
                        lower,
                        previous["end"] + 0.15,
                        previous["anchor"] - 0.5
                    )

                    break

        if reason:

            problems.append({
                "event_id": eid,
                "reason": reason,
                "search_start": lower,
                "search_end": upper
            })

            if lower < upper:

                bounds[eid] = (lower, upper)

        else:

            accepted.append({
                "event_id": eid,
                "start": float(row.track_start),
                "end": float(row.track_end),
                "anchor": upper
            })

    return problems, bounds, accepted


def merge_recovery(
    tracking,
    retry,
    problems,
    accepted
):

    destination = tracking["output_dir"]

    audit = []

    retry_summary = (
        retry["summary"].set_index("event_id")
        if retry is not None
        else pd.DataFrame()
    )

    for problem in problems:

        eid = problem["event_id"]

        old_points = int(
            tracking["summary"].loc[
                tracking["summary"].event_id == eid,
                "track_points"
            ].iloc[0]
        )

        use_retry = False

        if eid in retry_summary.index:

            row = retry_summary.loc[eid]

            if int(row.track_points) > 0:

                conflicts = any(
                    overlap_fraction(
                        row.track_start,
                        row.track_end,
                        p["start"],
                        p["end"]
                    ) >= 0.50
                    for p in accepted
                )

                use_retry = not conflicts

        if use_retry:

            accepted.append({
                "event_id": eid,
                "start": float(row.track_start),
                "end": float(row.track_end)
            })

            for key in [
                "points",
                "summary",
                "detections",
                "scene_candidates"
            ]:

                original = tracking[key]
                recovered = retry[key]

                if "event_id" in original.columns:

                    original = original[
                        original.event_id != eid
                    ]

                if "event_id" in recovered.columns:

                    recovered = recovered[
                        recovered.event_id == eid
                    ]

                tracking[key] = pd.concat(
                    [original, recovered],
                    ignore_index=True
                )

            for suffix in [
                "_fresh_review.jpg",
                "_fresh_trajectory.png"
            ]:

                source = retry["output_dir"] / (
                    eid + suffix
                )

                if source.exists():

                    shutil.copy2(
                        source,
                        destination / source.name
                    )

            final_points = int(row.track_points)

            status = (
                "Recovered candidate - review required"
            )

        else:

            # Do not retain a known overlapping track.

            tracking["points"] = tracking["points"][
                tracking["points"].event_id != eid
            ]

            mask = (
                tracking["summary"].event_id == eid
            )

            tracking["summary"].loc[
                mask, "track_points"
            ] = 0

            for column in [
                "strong_points",
                "pitch_support",
                "track_start",
                "track_end"
            ]:

                if column in tracking["summary"]:

                    tracking["summary"].loc[
                        mask, column
                    ] = np.nan

            status = "Unresolved track - review required"

            final_points = 0

            for suffix in [
                "_fresh_review.jpg",
                "_fresh_trajectory.png"
            ]:

                path = destination / (eid + suffix)

                if path.exists():

                    path.unlink()

        tracking["summary"].loc[
            tracking["summary"].event_id == eid,
            "status"
        ] = status

        audit.append({
            **problem,
            "old_points": old_points,
            "final_points": final_points,
            "status": status
        })

    files = {
        "points": "fresh_track_points.csv",
        "summary": "fresh_tracking_summary.csv",
        "detections": "fresh_detections.csv",
        "scene_candidates": "scene_candidates.csv"
    }

    for key, filename in files.items():

        tracking[key].to_csv(
            destination / filename,
            index=False
        )

    tracking["detections"].to_pickle(
        destination / "fresh_detections.pkl"
    )

    audit_df = pd.DataFrame(
        audit,
        columns=[
            "event_id",
            "reason",
            "search_start",
            "search_end",
            "old_points",
            "final_points",
            "status"
        ]
    )

    audit_df.to_csv(
        destination / "track_recovery_audit.csv",
        index=False
    )

    return tracking, audit_df


def recover_tracks(
    base,
    results_dir,
    refined,
    video,
    events,
    plan,
    tracking
):

    problems, bounds, accepted = plan_recovery(
        events,
        plan,
        tracking["summary"]
    )

    if not problems:

        print("No missing or overlapping tracks found")

        return merge_recovery(
            tracking, None, [], accepted
        )

    retry = None

    if bounds:

        output = results_dir / "automatic_recovery"

        output.mkdir(exist_ok=True)

        subset = refined[
            refined.event_id.isin(bounds)
        ].copy()

        if not subset.empty:

            retry = track_deliveries(
                base,
                output,
                subset,
                video,
                search_bounds=bounds,
                frame_stride=1
            )

    return merge_recovery(
        tracking,
        retry,
        problems,
        accepted
    )
