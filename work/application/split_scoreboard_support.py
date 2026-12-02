
import ast
import cv2
import json
import hashlib
import pandas as pd

from pathlib import Path

from split_scoreboard_adapter import SplitScoreboardAdapter


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def detected(record):
    return str(
        record.get("scorecard_detected", False)
    ).strip().lower() == "true"


def has_split_labels(record):

    text = record.get("ocr_text", [])

    if isinstance(text, str):

        try:
            text = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return False

    if not isinstance(text, (list, tuple)):
        return False

    text = " ".join(map(str, text)).lower()

    return (
        "runs" in text
        and "balls" in text
        and ("wkt" in text or "wickets" in text)
    )


def split_route_evidence(records):

    positive = [
        row for row in records
        if detected(row)
    ]

    supporting = [
        row for row in positive
        if has_split_labels(row)
    ]

    count = len(supporting)

    fraction = count / max(len(positive), 1)

    return {
        "scorecard_positive_samples": len(positive),
        "split_label_samples": count,
        "split_label_fraction": fraction,
        "eligible": count >= 20 and fraction >= 0.30
    }


def build_split_events(records, recovered):

    original = pd.DataFrame(records).reset_index(drop=True)

    scores = pd.DataFrame(recovered).reset_index(drop=True)

    if (
        len(original) != len(scores)
        or not original.frame_number.equals(
            scores.frame_number
        )
    ):
        raise ValueError("Recovered sample alignment mismatch")

    groups = []
    current = None

    for row in scores.itertuples():

        if pd.isna(row.raw_score):

            current = None

            continue

        if row.mode not in {"batting", "chase"}:
            return None

        if pd.isna(row.runs) or pd.isna(row.wickets):
            return None

        runs = int(row.runs)
        wickets = int(row.wickets)

        if not (
            0 <= runs <= 999
            and 0 <= wickets <= 10
            and row.raw_score == f"{runs}-{wickets}"
        ):
            return None

        if row.mode == "chase":

            if (
                pd.isna(row.target)
                or pd.isna(row.runs_needed)
                or row.target - row.runs_needed != runs
            ):
                return None

        key = (row.mode, runs, wickets)

        timestamp = float(row.timestamp)

        if (
            current is not None
            and current["key"] == key
            and 0 < timestamp - current["end_time"] <= 1.5
        ):

            current["support"] += 1
            current["end_time"] = timestamp

            if current["support"] == 3:
                current["confirmed_at"] = timestamp

            if pd.notna(row.balls):
                current["balls"].append(int(row.balls))

        else:

            current = {
                "key": key,
                "mode": row.mode,
                "runs": runs,
                "wickets": wickets,
                "score": row.raw_score,
                "timestamp": timestamp,
                "end_time": timestamp,
                "confirmed_at": None,
                "support": 1,
                "balls": (
                    [int(row.balls)]
                    if pd.notna(row.balls) else []
                )
            }

            groups.append(current)

    stable = [
        item for item in groups
        if item["support"] >= 3
    ]

    # Conservative initial support:
    # a complete batting-to-chase score sequence.

    modes = []

    for item in stable:

        if not modes or modes[-1] != item["mode"]:
            modes.append(item["mode"])

    if modes != ["batting", "chase"]:
        return None

    first = [
        item for item in stable
        if item["mode"] == "batting"
    ]

    second = [
        item for item in stable
        if item["mode"] == "chase"
    ]

    if len(first) < 3 or len(second) < 3:
        return None

    valid = scores[scores.raw_score.notna()]

    targets = (
        valid.loc[
            valid["mode"] == "chase",
            "target"
        ].dropna().unique()
    )

    if len(targets) != 1:
        return None

    target = int(targets[0])

    if first[-1]["runs"] + 1 != target:
        return None

    boundary = (
        first[-1]["end_time"]
        + second[0]["timestamp"]
    ) / 2

    accepted = []
    events = []
    anomalies = []
    previous = None

    for item in stable:

        innings = (
            1 if item["mode"] == "batting" else 2
        )

        row = {
            **item,
            "innings": innings
        }

        if (
            previous is None
            or previous["innings"] != innings
        ):

            accepted.append(row)
            previous = row
            continue

        if (
            row["runs"] < previous["runs"]
            or row["wickets"] < previous["wickets"]
        ):

            anomalies.append({
                "innings": innings,
                "timestamp": row["timestamp"],
                "reason": "Backward score change"
            })

            # Do not accept an uncertain sequence.
            return None

        if previous["balls"] and row["balls"]:

            old = pd.Series(previous["balls"]).median()
            new = pd.Series(row["balls"]).median()

            if (
                (innings == 1 and new < old)
                or (innings == 2 and new > old)
            ):

                anomalies.append({
                    "innings": innings,
                    "timestamp": row["timestamp"],
                    "reason": "Inconsistent ball progression"
                })

        increase = (
            row["wickets"] - previous["wickets"]
        )

        if increase > 1:

            anomalies.append({
                "innings": innings,
                "timestamp": row["timestamp"],
                "reason": "Multiple wicket increase"
            })

        if increase == 1:

            timestamp = row["timestamp"]

            events.append({
                "event_id": (
                    f"I{innings}_W{row['wickets']:02d}"
                ),
                "innings": innings,
                "timestamp": timestamp,
                "confirmed_at": row["confirmed_at"],
                "score_before": previous["score"],
                "score_after": row["score"],
                "runs_before": previous["runs"],
                "runs_after": row["runs"],
                "wickets_before": previous["wickets"],
                "wickets_after": row["wickets"],
                "previous_score_last_seen":
                    previous["end_time"],
                "score_transition_gap_seconds": round(
                    timestamp - previous["end_time"], 3
                ),
                "support": row["support"],
                "status": "Provisional",
                "event_status": "Potential wicket",
                "original_timestamp": timestamp,
                "refined_timestamp": timestamp,
                "refinement_support": 0,
                "refinement_method":
                    "Stable split scoreboard observation",
                "timestamp_improvement": 0.0,
                "announcement_detected": False,
                "announcement_time": None,
                "announcement_support": 0,
                "announcement_cluster": None,
                "all_out_detected": False,
                "cancelled_at": None,
                "evidence_type":
                    "Stable split scoreboard wicket increase",
                "dismissal_visually_verified": False
            })

        accepted.append(row)
        previous = row

    mask = pd.Series(False, index=scores.index)

    for row in accepted:

        mask |= (
            scores["mode"].eq(row["mode"])
            & scores.raw_score.eq(row["score"])
            & scores.timestamp.between(
                row["timestamp"], row["end_time"]
            )
        )

    normalized = original.copy()

    normalized["original_raw_score"] = original.raw_score

    normalized["raw_score"] = scores.raw_score.where(mask)

    normalized["broadcast_score"] = normalized.raw_score

    normalized["score_source"] = "Split scoreboard adapter"

    normalized["status"] = "Missing"

    normalized.loc[mask, "status"] = "Provisional"

    normalized["scoreboard_mode"] = scores["mode"]

    normalized["ball_count"] = scores["balls"]

    normalized["match_label"] = None

    normalized["wicket_announcement_v2"] = False

    normalized["selection_reason"] = (
        "Withheld by temporal validation"
    )

    normalized.loc[mask, "selection_reason"] = (
        "Accepted stable split scoreboard observation"
    )

    event_columns = [
        "event_id", "innings", "timestamp",
        "confirmed_at", "score_before", "score_after",
        "wickets_before", "wickets_after",
        "status", "refined_timestamp"
    ]

    events_df = (
        pd.DataFrame(events)
        if events else pd.DataFrame(columns=event_columns)
    )

    if not events_df.event_id.is_unique:
        return None

    return {
        "status": "Candidate analysis complete",
        "events": events_df,
        "boundaries": [boundary],
        "format": {
            "inferred_format": "R-W"
        },
        "details": {
            "corrected_df": normalized,
            "score_recovery_audit": []
        },
        "innings": {
            "candidates_df": pd.DataFrame([{
                "timestamp": boundary,
                "status": "Estimated from stable scoreboard modes"
            }])
        },
        "anomalies": {
            "anomalies_df": pd.DataFrame(
                anomalies,
                columns=[
                    "innings", "timestamp", "reason"
                ]
            )
        },
        "scoreboard_adapter": "Split scoreboard",
        "accepted_score_samples": int(mask.sum()),
        "chase_target": target
    }


def scan_split_scoreboard(
    video,
    records,
    device,
    checkpoint,
    model_id
):

    checkpoint = Path(checkpoint)

    metadata = {
        "video_sha256": sha256(video),
        "adapter_sha256": sha256(
            Path(__file__).with_name(
                "split_scoreboard_adapter.py"
            )
        ),
        "support_sha256": sha256(__file__),
        "base_model_id": model_id,
        "sample_count": len(records),
        "observations_sha256": hashlib.sha256(
            json.dumps(
                records,
                sort_keys=True,
                default=str
            ).encode()
        ).hexdigest()
    }

    recovered = []

    if checkpoint.is_file():

        saved = json.loads(checkpoint.read_text())

        if saved["metadata"] != metadata:
            raise ValueError(
                "Split scoreboard checkpoint mismatch"
            )

        recovered = saved["records"]

    schedule = [
        int(row["frame_number"])
        for row in records
    ]

    assert [
        row["frame_number"]
        for row in recovered
    ] == schedule[:len(recovered)]

    def save():

        temp = checkpoint.with_suffix(".tmp")

        temp.write_text(json.dumps({
            "metadata": metadata,
            "records": recovered
        }))

        temp.replace(checkpoint)

    if len(recovered) == len(records):
        return recovered

    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_medium_det",
        text_recognition_model_name="PP-OCRv6_medium_rec",
        engine="transformers",
        device="cpu" if device == "cpu" else "gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    adapter = SplitScoreboardAdapter(ocr)

    cap = cv2.VideoCapture(str(video))

    try:

        if not cap.isOpened():
            raise RuntimeError("Cannot open input video")

        current = schedule[len(recovered)]

        if not cap.set(cv2.CAP_PROP_POS_FRAMES, current):
            raise RuntimeError("Cannot seek input video")

        for row in records[len(recovered):]:

            target_frame = int(row["frame_number"])

            prediction = {
                "mode": None,
                "raw_score": None,
                "runs": None,
                "wickets": None,
                "balls": None,
                "target": None,
                "runs_needed": None
            }

            if detected(row):

                while current < target_frame:

                    if not cap.grab():
                        raise RuntimeError(
                            f"Decode failed at {current}"
                        )

                    current += 1

                ok, frame = cap.read()

                if not ok:
                    raise RuntimeError(
                        f"Cannot decode frame {target_frame}"
                    )

                current += 1

                prediction.update(
                    adapter.predict(frame)
                )

            recovered.append({
                "frame_number": target_frame,
                "timestamp": float(row["timestamp"]),
                **prediction
            })

            if len(recovered) % 25 == 0:

                save()

                print(
                    f"Split scoreboard progress: "
                    f"{len(recovered)}/{len(records)}",
                    flush=True
                )

    finally:

        cap.release()
        save()

    return recovered


def attempt_split_fallback(
    video,
    records,
    device,
    output,
    results_dir,
    model_id
):

    route = split_route_evidence(records)

    report = Path(results_dir) / "scoreboard_routing.json"

    report.write_text(
        json.dumps(route, indent=2)
    )

    if not route["eligible"]:

        print("Split scoreboard fallback: NOT SUPPORTED")

        return None

    print(
        "Split scoreboard fallback: ACTIVATED",
        flush=True
    )

    recovered = scan_split_scoreboard(
        video,
        records,
        device,
        Path(output) / (
            "split_ocr_" + model_id[:20] + ".json"
        ),
        model_id
    )

    pd.DataFrame(recovered).to_csv(
        Path(results_dir) / "split_score_observations.csv",
        index=False
    )

    result = build_split_events(records, recovered)

    route["temporal_validation_passed"] = (
        result is not None
    )

    report.write_text(
        json.dumps(route, indent=2)
    )

    return result
