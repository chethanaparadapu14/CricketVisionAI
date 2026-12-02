import re
import pandas as pd
from collections import Counter
from format_inference import infer_format_consensus
from event_engine import identify_wicket_candidates

def compact(value):
    return re.sub('\\s+', '', str(value).upper())

def discover_teams(records):
    pair_counts = Counter()
    pattern = re.compile('(?<![A-Z])([A-Z]{2,4}(?:\\s+[A-Z])?)\\s+[vV]\\s+([A-Z]{2,4}(?:\\s+[A-Z])?)(?![A-Z])')
    for row in records:
        found = set()
        for text in row['ocr_text']:
            for match in pattern.finditer(str(text)):
                a, b = map(compact, match.groups())
                if a != b:
                    found.add(tuple(sorted([a, b])))
        pair_counts.update(found)
    print('\nDiscovered match-label pairs:')
    for pair, count in pair_counts.most_common(10):
        print(pair, 'Support:', count)
    if not pair_counts:
        return None
    pair, support = pair_counts.most_common(1)[0]
    agreement = support / sum(pair_counts.values())
    print('Dominant pair agreement:', agreement)
    if support < 5 or agreement < 0.8:
        return None
    return pair

def normalize_score(value):
    return compact(value).replace('–', '-').replace('—', '-').replace('/', '-')

def find_team_score(texts, teams):
    tokens = [normalize_score(t) for t in texts]
    found = set()
    for i in range(len(tokens)):
        for length in (1, 2):
            if i + length > len(tokens):
                continue
            joined = ''.join(tokens[i:i + length])
            for team in teams:
                match = re.fullmatch(re.escape(team) + '(\\d{1,3})-(\\d{1,3})', joined)
                if match:
                    a, b = map(int, match.groups())
                    if min(a, b) > 10:
                        continue
                    found.add((team, f'{a}-{b}'))
    if len(found) == 1:
        return next(iter(found))
    return None

def team_aware_fallback(records):

    teams = discover_teams(records)

    if teams is None:
        return None

    corrected = []
    groups = []

    for original in records:

        row = original.copy()

        texts = row.get("ocr_text") or []

        selected = find_team_score(
            texts, teams
        )

        overs_present = any(
            re.search(
                r"\b\d{1,3}(?:\.[0-5])?\s*OVERS\b",
                str(t),
                flags=re.I
            )
            for t in texts
        )

        candidates = {
            normalize_score(c)
            for c in row.get("candidates", [])
        }

        eligible = (
            str(row.get("scorecard_detected")).lower()
            == "true"
            and overs_present
            and selected is not None
            and selected[1] in candidates
        )

        row["batting_team"] = None

        if eligible:

            team, score = selected

            row["batting_team"] = team
            row["raw_score"] = score
            row["status"] = "Provisional"
            row["candidates"] = [score]

            timestamp = float(row["timestamp"])

            if not groups or groups[-1]["team"] != team:

                groups.append({
                    "team": team,
                    "start": timestamp,
                    "end": timestamp,
                    "scores": [score]
                })

            else:

                groups[-1]["end"] = timestamp
                groups[-1]["scores"].append(score)

        else:

            row["raw_score"] = None
            row["status"] = "Missing"
            row["candidates"] = []

        if (
            original.get("raw_score") != row["raw_score"]
            or original.get("status") != row["status"]
        ):

            row["rank_score"] = None
            row["margin"] = None

        corrected.append(row)

    # Keep the original format-consensus requirements

    consensus = infer_format_consensus(corrected)

    if consensus["inferred_format"] != "R-W":
        return None

    # Require two sustained batting-team groups

    if len(groups) != 2:
        return None

    if any(
        len(g["scores"]) < 20
        or g["end"] - g["start"] < 15
        or len(set(g["scores"])) < 3
        for g in groups
    ):
        return None

    first, second = groups

    if first["team"] == second["team"]:
        return None

    if first["end"] >= second["start"]:
        return None

    previous = [
        tuple(map(int, s.split("-")))
        for s in first["scores"][-20:]
    ]

    following = [
        tuple(map(int, s.split("-")))
        for s in second["scores"][:20]
    ]

    previous_runs = pd.Series(
        [s[0] for s in previous]
    ).median()

    next_runs = pd.Series(
        [s[0] for s in following]
    ).median()

    next_wickets = pd.Series(
        [s[1] for s in following]
    ).median()

    if (
        previous_runs - next_runs < 25
        or next_runs > 40
        or next_wickets > 2
    ):
        return None

    # Analyze each supported innings separately

    results = []
    segment_details = []

    for innings, group in enumerate(groups, 1):

        segment = []

        for record in corrected:

            if not (
                group["start"]
                <= record["timestamp"]
                <= group["end"]
            ):
                continue

            row = record.copy()

            if row["batting_team"] != group["team"]:

                row["status"] = "Missing"
                row["raw_score"] = None
                row["candidates"] = []

            segment.append(row)

        result = identify_wicket_candidates(segment)

        if result["status"] != "Candidate analysis complete":
            return None

        if result.get("boundaries"):
            return None

        events = result["events"].copy()

        if not events.empty:

            events["innings"] = innings

            events["batting_team"] = group["team"]

            events["event_id"] = events[
                "wickets_after"
            ].map(
                lambda w: f"I{innings}_W{int(w):02d}"
            )

        results.append(events)

        details = result["details"]

        normalized = details["corrected_df"].copy()
        normalized["batting_team"] = group["team"]

        anomalies = result["anomalies"]["anomalies_df"].copy()
        anomalies["innings"] = innings

        segment_details.append({
            "normalized": normalized,
            "anomalies": anomalies,
            "recovery_audit": details.get(
                "score_recovery_audit", []
            )
        })

    combined = pd.concat(
        results, ignore_index=True
    )

    if not combined.empty:

        if not combined["event_id"].is_unique:
            return None

        combined = combined.sort_values("timestamp")

    normalized = pd.concat(
        [x["normalized"] for x in segment_details],
        ignore_index=True
    )

    outside = pd.DataFrame(corrected)

    outside = outside[
        ~outside["frame_number"].isin(
            normalized["frame_number"]
        )
    ].copy()

    outside["status"] = "Missing"
    outside["raw_score"] = None
    outside["broadcast_score"] = None
    outside["match_label"] = None
    outside["wicket_announcement_v2"] = False

    normalized = pd.concat(
        [normalized, outside],
        ignore_index=True
    ).sort_values("timestamp").reset_index(drop=True)

    assert len(normalized) == len(records)
    assert normalized["frame_number"].is_unique

    anomalies = pd.concat(
        [x["anomalies"] for x in segment_details],
        ignore_index=True
    )

    return {
        "status": "Candidate analysis complete",
        "format": consensus,
        "details": {
            "corrected_df": normalized,
            "score_recovery_audit": [
                row
                for segment in segment_details
                for row in segment["recovery_audit"]
            ]
        },
        "innings": {
            "candidates_df": pd.DataFrame([{
                "timestamp": second["start"],
                "label_before": first["team"],
                "label_after": second["team"],
                "status": "Supported batting-team transition"
            }])
        },
        "anomalies": {
            "anomalies_df": anomalies
        },
        "events": combined,
        "boundaries": [second["start"]],
        "teams": list(teams),
        "corrected_records": corrected,
        "scoreboard_adapter": "Team-aware scoreboard"
    }


from collections import defaultdict

SCORE_PATTERN = re.compile('([A-Z]{2,5}(?:\\s+[A-Z])?)\\s*(\\d{1,3})\\s*[-/–—]\\s*(\\d{1,3})\\s+(\\d{1,2})\\.([0-5])')

def numeric_score_evidence(row):

    if str(row.get("scorecard_detected")).lower() != "true":
        return set()

    texts = [
        str(t).upper().strip()
        for t in row.get("ocr_text", [])
    ]

    candidates = {
        normalize_score(c)
        for c in row.get("candidates", [])
    }

    found = set()

    for i in range(len(texts)):

        for length in (1, 2, 3):

            if i + length > len(texts):
                continue

            joined = " ".join(texts[i:i + length])

            match = SCORE_PATTERN.fullmatch(joined)

            if match is None:
                continue

            team, a, b, over, ball = match.groups()

            team = compact(team)

            a, b, over, ball = map(
                int, (a, b, over, ball)
            )

            if min(a, b) > 10:
                continue

            # Conservative limited-overs fallback

            if over > 50 or (over == 50 and ball > 0):
                continue

            score = f"{a}-{b}"

            if score not in candidates:
                continue

            found.add(
                (team, score, over * 6 + ball)
            )

    return found


def discover_numeric_teams(records):

    evidence = defaultdict(list)

    for row in records:

        matches = numeric_score_evidence(row)

        if len(matches) != 1:
            continue

        team, score, balls = next(iter(matches))

        evidence[team].append(
            (float(row["timestamp"]), score, balls)
        )

    eligible = []

    print("\n========== DISCOVERED TEAM EVIDENCE ==========")

    for team, rows in sorted(
        evidence.items(),
        key=lambda item: len(item[1]),
        reverse=True
    ):

        support = len(rows)

        distinct = len({
            row[1] for row in rows
        })

        span = max(
            row[0] for row in rows
        ) - min(
            row[0] for row in rows
        )

        print({
            "team": team,
            "support": support,
            "distinct_scores": distinct,
            "duration": round(span, 2)
        })

        if (
            support >= 20
            and distinct >= 3
            and span >= 15
        ):
            eligible.append((team, support))

    if len(eligible) < 2:
        return None

    total = sum(
        len(rows) for rows in evidence.values()
    )

    dominant = eligible[:2]

    agreement = sum(
        count for _, count in dominant
    ) / total

    print("Dominant team agreement:", agreement)

    if agreement < 0.90:
        return None

    return tuple(
        team for team, _ in dominant
    )


def select_numeric_score(row, teams):

    matches = {
        (team, score, balls)
        for team, score, balls
        in numeric_score_evidence(row)
        if team in teams
    }

    if len(matches) != 1:
        return None

    team, score, balls = next(iter(matches))

    return team, score


def numeric_over_fallback(records):

    teams = discover_numeric_teams(records)

    if teams is None:
        return None

    corrected = []
    groups = []

    for original in records:

        row = original.copy()

        texts = row.get("ocr_text") or []

        selected = select_numeric_score(row, teams)

        overs_present = selected is not None

        candidates = {
            normalize_score(c)
            for c in row.get("candidates", [])
        }

        eligible = (
            str(row.get("scorecard_detected")).lower()
            == "true"
            and overs_present
            and selected is not None
            and selected[1] in candidates
        )

        row["batting_team"] = None

        if eligible:

            team, score = selected

            row["batting_team"] = team
            row["raw_score"] = score
            row["status"] = "Provisional"
            row["candidates"] = [score]

            timestamp = float(row["timestamp"])

            if not groups or groups[-1]["team"] != team:

                groups.append({
                    "team": team,
                    "start": timestamp,
                    "end": timestamp,
                    "scores": [score]
                })

            else:

                groups[-1]["end"] = timestamp
                groups[-1]["scores"].append(score)

        else:

            row["raw_score"] = None
            row["status"] = "Missing"
            row["candidates"] = []

        if (
            original.get("raw_score") != row["raw_score"]
            or original.get("status") != row["status"]
        ):

            row["rank_score"] = None
            row["margin"] = None

        corrected.append(row)

    # Keep the original format-consensus requirements

    consensus = infer_format_consensus(corrected)

    if consensus["inferred_format"] != "R-W":
        return None

    # Require two sustained batting-team groups

    if len(groups) != 2:
        return None

    if any(
        len(g["scores"]) < 20
        or g["end"] - g["start"] < 15
        or len(set(g["scores"])) < 3
        for g in groups
    ):
        return None

    first, second = groups

    if first["team"] == second["team"]:
        return None

    if first["end"] >= second["start"]:
        return None

    previous = [
        tuple(map(int, s.split("-")))
        for s in first["scores"][-20:]
    ]

    following = [
        tuple(map(int, s.split("-")))
        for s in second["scores"][:20]
    ]

    previous_runs = pd.Series(
        [s[0] for s in previous]
    ).median()

    next_runs = pd.Series(
        [s[0] for s in following]
    ).median()

    next_wickets = pd.Series(
        [s[1] for s in following]
    ).median()

    if (
        previous_runs - next_runs < 25
        or next_runs > 40
        or next_wickets > 2
    ):
        return None

    # Analyze each supported innings separately

    results = []
    segment_details = []

    for innings, group in enumerate(groups, 1):

        segment = []

        for record in corrected:

            if not (
                group["start"]
                <= record["timestamp"]
                <= group["end"]
            ):
                continue

            row = record.copy()

            if row["batting_team"] != group["team"]:

                row["status"] = "Missing"
                row["raw_score"] = None
                row["candidates"] = []

            segment.append(row)

        result = identify_wicket_candidates(segment)

        if result["status"] != "Candidate analysis complete":
            return None

        if result.get("boundaries"):
            return None

        events = result["events"].copy()

        if not events.empty:

            events["innings"] = innings

            events["batting_team"] = group["team"]

            events["event_id"] = events[
                "wickets_after"
            ].map(
                lambda w: f"I{innings}_W{int(w):02d}"
            )

        results.append(events)

        details = result["details"]

        normalized = details["corrected_df"].copy()
        normalized["batting_team"] = group["team"]

        anomalies = result["anomalies"]["anomalies_df"].copy()
        anomalies["innings"] = innings

        segment_details.append({
            "normalized": normalized,
            "anomalies": anomalies,
            "recovery_audit": details.get(
                "score_recovery_audit", []
            )
        })

    combined = pd.concat(
        results, ignore_index=True
    )

    if not combined.empty:

        if not combined["event_id"].is_unique:
            return None

        combined = combined.sort_values("timestamp")

    normalized = pd.concat(
        [x["normalized"] for x in segment_details],
        ignore_index=True
    )

    outside = pd.DataFrame(corrected)

    outside = outside[
        ~outside["frame_number"].isin(
            normalized["frame_number"]
        )
    ].copy()

    outside["status"] = "Missing"
    outside["raw_score"] = None
    outside["broadcast_score"] = None
    outside["match_label"] = None
    outside["wicket_announcement_v2"] = False

    normalized = pd.concat(
        [normalized, outside],
        ignore_index=True
    ).sort_values("timestamp").reset_index(drop=True)

    assert len(normalized) == len(records)
    assert normalized["frame_number"].is_unique

    anomalies = pd.concat(
        [x["anomalies"] for x in segment_details],
        ignore_index=True
    )

    return {
        "status": "Candidate analysis complete",
        "format": consensus,
        "details": {
            "corrected_df": normalized,
            "score_recovery_audit": [
                row
                for segment in segment_details
                for row in segment["recovery_audit"]
            ]
        },
        "innings": {
            "candidates_df": pd.DataFrame([{
                "timestamp": second["start"],
                "label_before": first["team"],
                "label_after": second["team"],
                "status": "Supported batting-team transition"
            }])
        },
        "anomalies": {
            "anomalies_df": anomalies
        },
        "events": combined,
        "boundaries": [second["start"]],
        "teams": list(teams),
        "corrected_records": corrected,
        "scoreboard_adapter": "Team-aware scoreboard"
    }


# Preserve the original successful route.

_original_team_aware_fallback = team_aware_fallback

def team_aware_fallback(records):

    original = _original_team_aware_fallback(records)

    if original is not None:
        return original

    return numeric_over_fallback(records)
