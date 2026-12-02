import re
import math
import json
import ast
import pandas as pd
from pathlib import Path

def team_score(texts):

    matches = set()

    for i in range(len(texts)):

        for length in (1, 2, 3, 4):

            joined = " ".join(
                str(x).strip()
                for x in texts[i:i + length]
            )

            match = re.fullmatch(
                r"([A-Z]{2,4})\s*v\s*"
                r"([A-Z]{2,4})\s+"
                r"(\d{1,3}(?:-\d{1,2})?)",
                joined,
                flags=re.I
            )

            if match:

                a, b, score = match.groups()

                if a.upper() != b.upper():

                    matches.add(
                        (a.upper(), b.upper(), score)
                    )

    if len(matches) == 1:
        return next(iter(matches))

    return None


def target_score(texts):

    matches = set()

    for text in texts:

        match = re.fullmatch(
            r"TARGET\s+(\d{1,3})",
            str(text).strip(),
            flags=re.I
        )

        if match:
            matches.add(int(match.group(1)))

    if len(matches) == 1:
        return next(iter(matches))

    return None


def overs_to_balls(value):

    match = re.fullmatch(
        r"(\d{1,3})(?:\.([0-5]))?",
        str(value)
    )

    if not match:
        return None

    return (
        int(match.group(1)) * 6
        + int(match.group(2) or 0)
    )


def bowler_figures(texts):

    found = []

    for i in range(1, len(texts)):

        name = str(texts[i - 1]).strip().upper()

        if not re.fullmatch(
            r"[A-Z][A-Z ]{2,24}", name
        ):
            continue

        text = str(texts[i]).strip()

        match = re.fullmatch(
            r"(\d{1,2})-(\d{1,3})"
            r"(?:\s+(\d{1,3}\.[0-5]))?",
            text
        )

        if not match:
            continue

        wickets, runs, overs = match.groups()

        if overs is None and i + 1 < len(texts):
            overs = str(texts[i + 1]).strip()

        balls = overs_to_balls(overs)

        if balls is None:
            continue

        if int(wickets) > 10:
            continue

        found.append({
            "name": name,
            "wickets": int(wickets),
            "runs": int(runs),
            "balls": balls
        })

    return found


def winner_matches(name, codes):

    words = name.upper().split()

    compact = "".join(words)

    initials = "".join(w[0] for w in words)

    return any(
        compact.startswith(code)
        or initials == code
        for code in codes
    )


def recover_terminal(records, events, frames):

    innings = int(events["innings"].max())

    final_events = events[
        events["innings"] == innings
    ]

    if int(final_events["wickets_after"].max()) != 9:
        return None

    last_event_time = float(
        final_events["timestamp"].max()
    )

    region = records[
        records["timestamp"] >= last_event_time
    ]

    accepted = region[
        (region["status"] == "Provisional")
        & region["raw_score"].astype(str).str.fullmatch(
            r"\d{1,3}-(?:[0-9]|10)"
        )
    ]

    if accepted.empty:
        return None

    last = accepted.iloc[-1]

    last_score = str(last["raw_score"])

    runs, wickets = map(
        int, last_score.split("-")
    )

    if wickets != 9:
        return None

    label = team_score(last["texts"])

    target = target_score(last["texts"])

    if label is None or target is None:
        return None

    if label[2] != last_score or target <= runs:
        return None

    codes = label[:2]

    prior_bowlers = bowler_figures(
        last["texts"]
    )

    if not prior_bowlers:
        return None

    # Require repeated runs-only observations

    streak = []

    supported = []

    for row in region.itertuples():

        if row.timestamp <= last["timestamp"]:
            continue

        current = team_score(row.texts)

        valid = (
            current == (*codes, str(runs))
            and target_score(row.texts) == target
        )

        if not valid:

            if len(streak) >= 3:
                supported.append(streak)

            streak = []
            continue

        t = float(row.timestamp)

        if streak and t - streak[-1] > 1.0:

            if len(streak) >= 3:
                supported.append(streak)

            streak = []

        streak.append(t)

    if len(streak) >= 3:
        supported.append(streak)

    supported = [
        s for s in supported
        if s[-1] - s[0] >= 1.0
    ]

    if len(supported) != 1:
        return None

    times = supported[0]

    # Require repeated final match-summary evidence

    confirmations = []

    for frame in sorted(
        frames,
        key=lambda f: f["timestamp"]
    ):

        if frame["timestamp"] <= times[-1]:
            continue

        texts = [
            item["text"].strip().upper()
            for item in frame["ocr"]
            if item["confidence"] >= 0.90
        ]

        # Do not use adjusted-margin results

        if any(
            "DLS" in t or "DUCKWORTH" in t
            for t in texts
        ):
            continue

        outcomes = []

        for text in texts:

            match = re.fullmatch(
                r"([A-Z ]+) WON BY (\d+) RUNS",
                text
            )

            if match:
                outcomes.append(match.groups())

        if len(outcomes) != 1:
            continue

        winner, margin = outcomes[0]

        if not winner_matches(winner, codes):
            continue

        if int(margin) != target - 1 - runs:
            continue

        # Check final totals on the result card

        totals_confirmed = any(
            re.fullmatch(
                rf"{target - 1}-(?:[0-9]|10)",
                a
            )
            and b == str(runs)
            for a, b in zip(texts, texts[1:])
        )

        if not totals_confirmed:
            continue

        final_bowlers = bowler_figures(texts)

        changes = []

        for before in prior_bowlers:

            for after in final_bowlers:

                if (
                    before["name"] == after["name"]
                    and after["wickets"]
                    == before["wickets"] + 1
                    and after["runs"] >= before["runs"]
                    and after["balls"]
                    == before["balls"] + 1
                ):

                    changes.append(
                        (before, after)
                    )

        if len(changes) == 1:

            confirmations.append({
                "timestamp": frame["timestamp"],
                "winner": winner,
                "margin": int(margin),
                "before": changes[0][0],
                "after": changes[0][1]
            })

    if len(confirmations) < 2:
        return None

    first = confirmations[0]

    matching = [
        c for c in confirmations
        if c["winner"] == first["winner"]
        and c["before"] == first["before"]
        and c["after"] == first["after"]
        and 0 <= (
            c["timestamp"] - first["timestamp"]
        ) <= 2
    ]

    if len(matching) < 2:
        return None

    return {
        "event_id": f"I{innings}_W10",
        "innings": innings,
        "timestamp": times[0],
        "score_before": last_score,
        "score_after": f"{runs}-10",
        "wickets_before": 9,
        "wickets_after": 10,
        "evidence_type": (
            "Runs-only score + bowler increment "
            "+ repeated match result"
        ),
        "event_status": (
            "Experimental terminal candidate"
        ),
        "runs_only_support": len(times),
        "confirmed_at": matching[1]["timestamp"],
        "bowler": first["before"]["name"],
        "bowler_wickets_before": (
            first["before"]["wickets"]
        ),
        "bowler_wickets_after": (
            first["after"]["wickets"]
        ),
        "result_frame_support": len(matching),
        "visual_review_required": True
    }


def select_terminal_frames(records, events):

    if events.empty:
        return []

    innings = int(events["innings"].max())

    final_events = events[
        events["innings"] == innings
    ]

    if int(final_events["wickets_after"].max()) != 9:
        return []

    last_event = float(
        final_events["timestamp"].max()
    )

    region = records[
        records["timestamp"] >= last_event
    ]

    accepted = region[
        (region["status"] == "Provisional")
        & region["raw_score"].astype(str).str.fullmatch(
            r"\d{1,3}-(?:[0-9]|10)"
        )
    ]

    if accepted.empty:
        return []

    last = accepted.iloc[-1]

    runs, wickets = map(
        int,
        str(last["raw_score"]).split("-")
    )

    if wickets != 9:
        return []

    label = team_score(last["texts"])

    target = target_score(last["texts"])

    if label is None or target is None:
        return []

    if label[2] != str(last["raw_score"]):
        return []

    if target <= runs:
        return []

    codes = label[:2]

    groups = []
    streak = []

    for row in region.itertuples():

        if row.timestamp <= last["timestamp"]:
            continue

        valid = (
            team_score(row.texts)
            == (*codes, str(runs))
            and target_score(row.texts) == target
        )

        if not valid:

            if streak:
                groups.append(streak)

            streak = []
            continue

        timestamp = float(row.timestamp)

        if streak and timestamp - streak[-1] > 1.0:

            groups.append(streak)
            streak = []

        streak.append(timestamp)

    if streak:
        groups.append(streak)

    supported = [
        g for g in groups
        if len(g) >= 3
        and g[-1] - g[0] >= 1.0
    ]

    if len(supported) != 1:
        return []

    terminal_group = supported[0]

    # Search up to eight seconds after
    # the last supported runs-only score.

    start = math.floor(terminal_group[-1]) + 1

    end = min(
        start + 7,
        math.floor(records["timestamp"].max())
    )

    timestamps = list(
        range(start, end + 1)
    )

    print("Final supported score:", last["raw_score"])

    print(
        "Runs-only score support:",
        len(terminal_group)
    )

    print(
        "Runs-only time range:",
        terminal_group[0],
        terminal_group[-1]
    )

    return timestamps


def prepare_terminal_records(table):

    records = table.copy()

    def parse_text(value):

        if isinstance(value, list):
            return value

        if isinstance(value, tuple):
            return list(value)

        if isinstance(value, str):

            try:

                parsed = ast.literal_eval(value)

                if isinstance(parsed, (list, tuple)):
                    return list(parsed)

            except (ValueError, SyntaxError):
                pass

        return []

    records["texts"] = records["ocr_text"].map(
        parse_text
    )

    return records.sort_values(
        "timestamp"
    ).reset_index(drop=True)


def scan_terminal_frames(
    video_path,
    timestamps,
    device,
    output_dir
):

    import cv2
    import torch
    import gc

    from paddleocr import PaddleOCR

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cap = cv2.VideoCapture(str(video_path))

    ocr = None

    observations = []

    try:

        if not cap.isOpened():
            raise RuntimeError("Video unavailable")

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or frame_count <= 0:
            raise ValueError("Invalid video metadata")

        duration = frame_count / fps

        ocr = PaddleOCR(
            text_detection_model_name=(
                "PP-OCRv6_medium_det"
            ),
            text_recognition_model_name=(
                "PP-OCRv6_medium_rec"
            ),
            engine="transformers",
            device=(
                "gpu:0"
                if str(device).startswith("cuda")
                else "cpu"
            ),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False
        )

        for timestamp in timestamps:

            if not 0 <= timestamp < duration:
                continue

            index = round(timestamp * fps)

            if not 0 <= index < frame_count:
                continue

            if not cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                index
            ):
                continue

            ok, frame = cap.read()

            if not ok:
                continue

            path = output_dir / (
                f"frame_{index}.jpg"
            )

            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(
                    "Cannot save terminal evidence"
                )

            texts = []

            for page in ocr.predict(str(path)):

                for text, confidence in zip(
                    page["rec_texts"],
                    page["rec_scores"]
                ):

                    texts.append({
                        "text": str(text),
                        "confidence": float(
                            confidence
                        )
                    })

            observations.append({
                "timestamp": index / fps,
                "frame_number": index,
                "ocr": texts
            })

            print(
                "Terminal OCR:",
                round(index / fps, 3),
                flush=True
            )

    finally:

        cap.release()

        del ocr

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (
        output_dir / "terminal_ocr_evidence.json"
    ).write_text(
        json.dumps(observations, indent=2)
    )

    return observations


def terminal_eligible(event_result):

    return (
        event_result["status"]
        == "Candidate analysis complete"
        and event_result["format"].get(
            "inferred_format"
        ) == "R-W"
        and event_result.get(
            "scoreboard_adapter"
        ) not in {"Split scoreboard", "Team-aware scoreboard"}
        and len(
            event_result.get("boundaries", [])
        ) == 1
        and not event_result["events"].empty
        and set(
            event_result["events"]["innings"]
        ) == {1, 2}
    )


def apply_terminal_recovery(
    event_result,
    video_path,
    device,
    output_dir,
    cached_frames=None
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    audit = {
        "status": "Not triggered",
        "selected_timestamps": [],
        "frames_processed": 0,
        "candidate": None,
        "cached_evidence_used": (
            cached_frames is not None
        )
    }

    audit_path = (
        output_dir / "terminal_recovery_audit.json"
    )

    def save_audit():

        audit_path.write_text(
            json.dumps(audit, indent=2)
        )

    if not terminal_eligible(event_result):

        save_audit()

        return event_result

    events = event_result["events"]

    records = prepare_terminal_records(
        event_result["details"]["corrected_df"]
    )

    timestamps = select_terminal_frames(
        records,
        events
    )

    audit["selected_timestamps"] = timestamps

    if len(timestamps) < 2:

        save_audit()

        return event_result

    print(
        "STAGE 3B - TERMINAL WICKET RECOVERY",
        flush=True
    )

    try:

        if cached_frames is None:

            frames = scan_terminal_frames(
                video_path,
                timestamps,
                device,
                output_dir / "frames"
            )

        else:

            frames = [
                frame for frame in cached_frames
                if any(
                    abs(frame["timestamp"] - t) <= 0.05
                    for t in timestamps
                )
            ]

        audit["frames_processed"] = len(frames)

        candidate = recover_terminal(
            records,
            events,
            frames
        )

    except Exception as error:

        audit["status"] = "Recovery error - withheld"

        audit["error"] = (
            f"{type(error).__name__}: {error}"
        )

        save_audit()

        print(
            "Terminal recovery withheld:",
            audit["error"],
            flush=True
        )

        return event_result

    if candidate is None:

        audit["status"] = "Insufficient evidence"

        save_audit()

        return event_result

    if candidate["event_id"] in set(
        events["event_id"]
    ):

        audit["status"] = "Duplicate withheld"

        save_audit()

        return event_result

    anchor = float(candidate["timestamp"])

    row = {
        **candidate,
        "status": "Provisional",
        "event_status": "Potential wicket",
        "original_timestamp": anchor,
        "refined_timestamp": anchor,
        "refinement_support": 0,
        "refinement_method": (
            "Terminal score evidence anchor"
        ),
        "timestamp_improvement": 0.0,
        "announcement_detected": False,
        "announcement_time": None,
        "announcement_support": 0,
        "announcement_cluster": None,
        "all_out_detected": True,
        "cancelled_at": None,
        "dismissal_visually_verified": False,
        "decision_at": candidate["confirmed_at"]
    }

    combined = pd.concat(
        [events, pd.DataFrame([row])],
        ignore_index=True
    )

    assert combined["event_id"].is_unique

    result = dict(event_result)

    result["events"] = combined.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    audit["status"] = "Terminal candidate recovered"

    audit["candidate"] = candidate

    save_audit()

    print(
        "Terminal candidate recovered:",
        candidate["event_id"],
        flush=True
    )

    return result
