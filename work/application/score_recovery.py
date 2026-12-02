
from bisect import bisect_right

import re

from scoreboard_pipeline import (
    resolve_score_format,
    extract_match_label
)


def recover_ambiguous_gaps(
    records,
    score_format,
    boundaries,
    baseline
):

    rows = [
        r.copy()
        for r in sorted(
            records,
            key=lambda r: r["timestamp"]
        )
    ]

    states = baseline["stable_scores"]

    audit = []

    for log in baseline["logs_df"].to_dict("records"):

        if log.get("reason") != "Multiple wicket increase":
            continue

        end = float(log["timestamp"])

        old_runs, old_w = map(
            int, log["score_before"].split("-")
        )

        new_runs, new_w = map(
            int, log["score_after"].split("-")
        )

        prior = [
            s for s in states
            if s["timestamp"] < end
        ]

        if not prior:
            continue

        start = float(prior[-1]["timestamp"])

        if (
            bisect_right(boundaries, start)
            != bisect_right(boundaries, end)
        ):
            continue

        region = [
            (i, r)
            for i, r in enumerate(rows)
            if start < r["timestamp"] < end
        ]

        streak = []
        valid = []

        for i, r in region:

            texts = r.get("ocr_text") or []

            raw = r.get("raw_score")

            s = resolve_score_format(
                raw, score_format
            )

            label = extract_match_label(texts)

            exact = any(
                extract_match_label([a]) == label
                and re.sub(r"\s+", "", str(b)) == raw
                for a, b in zip(texts, texts[1:])
            ) if label else False


            if not exact and raw:

                merged_label = merged_team_score_label(
                    texts, raw
                )

                if merged_label and (
                    label is None or label == merged_label
                ):

                    label = merged_label
                    exact = True

            possible = set()

            for candidate in r.get("candidates") or []:

                t = resolve_score_format(
                    candidate,
                    score_format
                )

                if (
                    t["runs"] is not None
                    and old_runs <= t["runs"] <= new_runs
                    and old_w < t["wickets"] < new_w
                ):

                    possible.add(
                        (t["runs"], t["wickets"])
                    )

            key = (s["runs"], s["wickets"])

            ok = (
                r["status"] == "Ambiguous"
                and exact
                and possible == {key}
            )

            if not ok:

                if len(streak) >= 3:
                    valid.append(streak)

                streak = []
                continue

            if streak and (
                streak[-1][2] != key
                or r["timestamp"]
                - streak[-1][1]["timestamp"] > 1.0
                or streak[-1][3] != label
            ):

                if len(streak) >= 3:
                    valid.append(streak)

                streak = []

            streak.append(
                (i, r, key, label)
            )

        if len(streak) >= 3:
            valid.append(streak)

        for wicket in range(old_w + 1, new_w):

            options = [
                v for v in valid
                if v[0][2][1] == wicket
                and v[-1][1]["timestamp"]
                - v[0][1]["timestamp"] >= 1.0
            ]

            if len(options) != 1:
                continue

            selected = options[0]

            for i, r, key, label in selected:

                rows[i]["status"] = "Provisional"

            audit.append({
                "timestamp": selected[0][1]["timestamp"],
                "score": selected[0][1]["raw_score"],
                "support": len(selected),
                "original_status": "Ambiguous",
                "reason": "Bracketed repeated team-label score"
            })

    return rows, audit


def merged_team_score_label(texts, raw):

    def normalize_score(value):

        return re.sub(
            r"\s+", "", str(value)
        ).replace("–", "-").replace("—", "-").replace("/", "-")

    raw = normalize_score(raw)

    tokens = [
        str(t).strip()
        for t in texts
    ]

    labels = set()

    for start in range(len(tokens)):

        for length in (1, 2, 3):

            if start + length > len(tokens):
                continue

            joined = " ".join(
                tokens[start:start + length]
            )

            match = re.fullmatch(
                r"([A-Z]{2,4})\s*[Vv]\s*([A-Z]{2,4})\s+(\d{1,3}\s*[-/–—]\s*\d{1,3})",
                joined
            )

            if match:

                first, second, score = match.groups()

                if normalize_score(score) == raw:

                    if first != second:

                        labels.add(
                            first + " v " + second
                        )

    if len(labels) == 1:
        return next(iter(labels))

    return None
