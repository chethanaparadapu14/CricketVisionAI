
import pandas as pd
import re


def parse_score(value):

    match = re.fullmatch(
        r"(\d+)[-–](\d+)",
        str(value).strip()
    )

    if match is None:
        return None

    runs, wickets = map(int, match.groups())

    if not 0 <= wickets <= 10:
        return None

    return runs, wickets


def validate_associations(
    events,
    tracking_summary,
    normalized_scores
):

    rows = []

    for event in events.itertuples(index=False):

        selected = tracking_summary[
            tracking_summary.event_id == event.event_id
        ]

        if selected.empty:
            continue

        track = selected.iloc[0]

        before = parse_score(event.score_before)
        after = parse_score(event.score_after)

        evidence = normalized_scores[
            normalized_scores.timestamp.between(
                track.track_start - 0.25,
                track.track_end + 0.25
            )
        ]

        scores = []

        for value in evidence.broadcast_score:

            score = parse_score(value)

            if score is not None:
                scores.append(score)

        compatible = 0
        conflicting = 0

        if before and after:

            for runs, wickets in scores:

                if (
                    wickets == before[1]
                    and before[0] <= runs <= after[0]
                ):

                    compatible += 1

                else:

                    conflicting += 1

        if int(track.track_points) == 0:

            status = "No track"

        elif not scores:

            status = "Scoreboard evidence unavailable"

        elif conflicting and not compatible:

            status = "Score association conflict"

        elif conflicting:

            status = "Mixed scoreboard evidence"

        else:

            status = "Score association compatible"

        pitch_support = float(
            track.get("pitch_support", 0)
        )

        geometry_status = (
            "Geometry review eligible"
            if (
                status == "Score association compatible"
                and pitch_support >= 0.30
            )
            else "Geometry measurement withheld"
        )

        rows.append({
            "event_id": event.event_id,
            "score_before": event.score_before,
            "score_after": event.score_after,
            "track_start": track.track_start,
            "track_end": track.track_end,
            "observed_scores": ", ".join(
                dict.fromkeys(
                    f"{r}-{w}" for r, w in scores
                )
            ),
            "compatible_observations": compatible,
            "conflicting_observations": conflicting,
            "pitch_support": pitch_support,
            "association_status": status,
            "geometry_status": geometry_status
        })

    return pd.DataFrame(rows)
