import re
import copy

RESULT_PATTERN = re.compile(
    r"\bWON\s+BY\s+\d+\s+"
    r"(?:RUNS?|WICKETS?)\b",
    re.IGNORECASE
)

def suspicious_statistic(record):

    raw = record.get("raw_score")

    if not raw:
        return False

    texts = [
        re.sub(r"\s+", " ", str(x).upper().strip())
        for x in record.get("ocr_text", [])
    ]

    if not RESULT_PATTERN.search(" ".join(texts)):
        return False

    match = re.fullmatch(
        r"\s*(\d{1,3})\s*[-/–—]\s*(\d{1,3})\s*",
        str(raw)
    )

    if not match:
        return False

    a, b = match.groups()

    # Bowling figures are wickets-runs.

    if int(a) > 10:
        return False

    pair = rf"{a}\s*[-/–—]\s*{b}"

    # Protect scores directly attached to team labels.

    attached_score = re.compile(
        rf"[A-Z][A-Z ]*?\s*{pair}(?!\d)"
    )

    if any(
        attached_score.match(text)
        for text in texts
    ):
        return False

    # Require a standalone number pair followed by
    # a valid bowler-overs value.

    figures = re.compile(
        rf"{pair}\s+(\d{{1,2}})\.([0-5])"
    )

    indices = [
        i for i, text in enumerate(texts)
        if figures.fullmatch(text)
    ]

    if len(indices) != 1:
        return False

    i = indices[0]

    if i == 0:
        return False

    label = texts[i - 1]

    # Protect separated short team identifiers.

    if re.fullmatch(r"[A-Z]{2,4}", label):
        return False

    # Explicit bowling-role evidence.

    if label in {
        "BOWLER",
        "BOWLING",
        "BOWLING FIGURES"
    }:
        return True

    # Require a plausible longer player-name token.
    # A name alone is not sufficient.

    if not re.fullmatch(
        r"[A-Z][A-Z .'-]{4,35}",
        label
    ):
        return False

    if label in {
        "TARGET", "CURRENT", "REQUIRED",
        "RESULT", "OVERS", "EXTRAS",
        "BATTER", "BATSMAN", "TOTAL"
    }:
        return False

    # Require separate innings-header context.

    target_indices = [
        j for j, text in enumerate(texts)
        if text == "TARGET" and j < i - 1
    ]

    if not target_indices:
        return False

    target_index = target_indices[0]

    header = texts[:target_index]

    team_headers = [
        text for text in header
        if re.fullmatch(
            r"[A-Z]{2,4}(?:\s*\d{1,3})?",
            text
        )
    ]

    if not team_headers:
        return False

    # Require a separate total-innings overs reading
    # greater than the selected individual overs.

    figure = figures.fullmatch(texts[i])

    bowler_balls = (
        int(figure.group(1)) * 6
        + int(figure.group(2))
    )

    innings_overs = set()

    for text in texts:

        overs = re.fullmatch(
            r"(\d{1,2})(?:\.([0-5]))?\s*OVERS?",
            text
        )

        if overs:

            innings_overs.add(
                int(overs.group(1)) * 6
                + int(overs.group(2) or 0)
            )

    if len(innings_overs) != 1:
        return False

    if next(iter(innings_overs)) <= bowler_balls:
        return False

    # All required contextual checks passed.

    return True

def correct_records(records):

    corrected = copy.deepcopy(records)

    exclusions = []

    for row in corrected:

        if not suspicious_statistic(row):
            continue

        raw = row["raw_score"]

        exclusions.append({
            "timestamp": row["timestamp"],
            "excluded_score": raw,
            "ocr_text": row["ocr_text"]
        })

        row["raw_score"] = None
        row["status"] = "Missing"
        row["rank_score"] = None
        row["margin"] = None

        row["candidates"] = [
            value for value in row["candidates"]
            if value != raw
        ]

    return corrected, exclusions

def recognize_combined_scoreboard(records):

    from event_engine import identify_wicket_candidates

    corrected, audit = correct_records(records)

    result = identify_wicket_candidates(
        corrected,
        allow_chase_corroboration=True
    )

    return result, audit
