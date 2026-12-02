
import math
import pandas as pd

from delivery_pipeline import (
    video_info,
    run_delivery_pipeline
)


def create_search_plan(
    events,
    boundaries,
    duration,
    lookback=35.0
):

    plans = []

    previous_anchor = {}

    for _, event in events.sort_values(
        "refined_timestamp"
    ).iterrows():

        innings = int(event["innings"])

        wicket = int(event["wickets_after"])

        anchor = float(
            event["refined_timestamp"]
        )

        if not math.isfinite(anchor):
            continue

        if not 0 <= anchor <= duration:
            continue

        innings_start = (
            float(boundaries[innings - 2])
            if innings > 1
            and len(boundaries) >= innings - 1
            else 0.0
        )

        start = max(
            innings_start,
            anchor - lookback,
            0.0
        )

        if innings in previous_anchor:

            start = max(
                start,
                previous_anchor[innings] - 2.0
            )

        end = min(
            duration,
            anchor + 0.5
        )

        if end > start:

            plans.append({
                "event_id": event["event_id"],
                "innings": innings,
                "wicket_number": wicket,
                "event_timestamp": anchor,
                "clip_start": round(start, 6),
                "clip_end": end
            })

        previous_anchor[innings] = anchor

    return pd.DataFrame(
        plans,
        columns=[
            "event_id",
            "innings",
            "wicket_number",
            "event_timestamp",
            "clip_start",
            "clip_end"
        ]
    )


def locate_and_extract(
    video_path,
    normalized_ocr,
    events,
    boundaries,
    config,
    output_dir
):

    info = video_info(video_path)

    plan = create_search_plan(
        events,
        boundaries,
        info["duration"]
    )

    if events.empty or plan.empty:

        return {
            "status": "No localized wicket candidates",
            "plan": plan,
            "complete": pd.DataFrame(),
            "refined": pd.DataFrame(),
            "extracted": pd.DataFrame()
        }

    result = run_delivery_pipeline(
        video_path=video_path,
        ocr_df=normalized_ocr,
        events_df=events,
        clip_plan_df=plan,
        innings_boundaries=boundaries,
        config=config,
        output_dir=output_dir,
        match_id="analysis"
    )

    result["plan"] = plan

    return result
