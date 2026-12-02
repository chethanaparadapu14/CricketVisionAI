
import sys
import json
import hashlib
import sklearn
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

WORK = Path(sys.argv[1])

APP_DIR = WORK / "application"

sys.path.insert(0, str(APP_DIR))

from bowling_phase_engine import propose_bowling_phase
from annotation_engine import generate_annotated_video

# -----------------------------------------------
# 1. Load earlier integration-test results
# -----------------------------------------------

JOB = Path(sys.argv[2])

result = json.loads(
    (JOB / "application_result.json").read_text()
)

ROOT = Path(result["results_directory"])

VIDEO = Path(sys.argv[3])

SOURCE = (
    ROOT / "trajectory_review" /
    "recovery/match_01" /
    "proposed_track_points.csv"
)

EVENTS = ROOT / "wicket_candidates.csv"

assert VIDEO.is_file()
assert SOURCE.is_file()
assert EVENTS.is_file()

with VIDEO.open("rb") as f:
    source_hash = hashlib.file_digest(
        f, "sha256"
    ).hexdigest()

assert source_hash == result["video_sha256"]

print("Source video checksum: PASSED")

# -----------------------------------------------
# 2. Load experimental bowling-phase model
# -----------------------------------------------

MODEL = APP_DIR / "bowling_phase_model.joblib"

assert MODEL.is_file()

bundle = joblib.load(MODEL)

assert bundle["sklearn_version"] == sklearn.__version__, (
    "Scikit-learn version mismatch"
)

model = bundle["model"]

print("Backend model compatibility: PASSED")

print("Training matches:", bundle["training_matches"])

points = pd.read_csv(
    SOURCE,
    float_precision="round_trip"
)

events = pd.read_csv(EVENTS)

assert events.event_id.is_unique

print("Wicket candidates:", len(events))

print("Screened tracks:", points.event_id.nunique())

print("Screened observations:", len(points))

# -----------------------------------------------
# 3. Run automatic bowling-phase separation
# -----------------------------------------------

candidates, audit = propose_bowling_phase(
    points.copy(),
    model
)

assert audit.input_points.sum() == len(points)

assert audit.selected_points.sum() == len(candidates)

assert (
    audit.input_points
    == audit.selected_points
    + audit.excluded_points
).all()

assert candidates.phase_probability.between(
    0, 1
).all()

# Ensure selected coordinates are original
# detector observations.

columns = list(points.columns)

check = candidates.merge(
    points,
    on=columns,
    how="left",
    indicator=True,
    validate="one_to_one"
)

assert check["_merge"].eq("both").all()

print("Coordinate preservation: PASSED")

# Include unresolved wicket candidates.

audit = events[["event_id"]].merge(
    audit,
    on="event_id",
    how="left",
    validate="one_to_one"
)

for c in [
    "input_points",
    "selected_points",
    "excluded_points"
]:

    audit[c] = audit[c].fillna(0).astype(int)

audit["status"] = audit.status.fillna(
    "No screened trajectory available"
)

audit["verified_ball_identity"] = False
audit["verified_physical_geometry"] = False

OUTPUT = (
    ROOT /
    "trajectory_review" /
    "automatic_bowling_phase"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

candidates.to_csv(
    OUTPUT / "automatic_phase_candidates.csv",
    index=False
)

audit.to_csv(
    OUTPUT / "automatic_phase_audit.csv",
    index=False
)

# -----------------------------------------------
# 4. Generate annotated automatic replays
# -----------------------------------------------

manifest = []

index = {}

for row in audit.itertuples(index=False):

    eid = row.event_id

    p = candidates[
        candidates.event_id == eid
    ]

    entry = {

        "status": row.status,

        "candidate_points": len(p),

        "bowling_video": None,

        "verified_ball_identity": False,

        "verified_physical_geometry": False
    }

    if not p.empty:

        target = OUTPUT / f"{eid}_automatic_phase.mp4"

        record = generate_annotated_video(

            source_video=VIDEO,

            points=p,

            target=target,

            event_id=eid,

            label="AUTOMATIC PHASE - REVIEW REQUIRED",

            connect_points=True
        )

        assert record["observations"] == len(p)

        entry["bowling_video"] = str(target)

        manifest.append({

            "event_id": eid,

            **record
        })

        print(
            eid, "|", len(p), "points",
            "| Automatic replay generated",
            flush=True
        )

    else:

        print(eid, "| WITHHELD", flush=True)

    index[eid] = entry

# -----------------------------------------------
# 5. Save and validate experimental outputs
# -----------------------------------------------

assert len(manifest) == candidates.event_id.nunique()

assert sum(
    r["observations"] for r in manifest
) == len(candidates)

pd.DataFrame(
    manifest,
    columns=[
        "event_id", "observations", "frames",
        "duration", "video", "size_bytes",
        "verified_ball_identity"
    ]
).to_csv(
    OUTPUT / "automatic_video_manifest.csv",
    index=False
)

(OUTPUT / "automatic_video_index.json").write_text(
    json.dumps(
        {str(ROOT): index},
        indent=2
    ),
    encoding="utf-8"
)

print("\nAUTOMATIC PHASE AUDIT")

print(
    audit[[
        "event_id",
        "input_points",
        "selected_points",
        "excluded_points",
        "status"
    ]].to_string(index=False)
)

print("\n" + "=" * 60)
print("INTEGRATION TEST SUMMARY")
print("=" * 60)

print("Wicket candidates:", len(events))

print("Automatic phase tracks:",
      candidates.event_id.nunique())

print("Retained observations:", len(candidates))

print("Annotated replays:", len(manifest))

print("Withheld trajectories:",
      len(events) - len(manifest))

print("Original results: PRESERVED")
print("Manual corrections: PRESERVED")
print("New YOLO inference: NOT REQUIRED")
print("New OCR inference: NOT REQUIRED")
print("Independent accuracy: NOT ESTABLISHED")
print("Website source: UNCHANGED")

print("Output directory:", OUTPUT)

print("\nPHASE 85D COMPLETE")

