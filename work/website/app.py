
import os
import json
import uuid
import subprocess
import fcntl

from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="CricketVision AI",
    page_icon="🏏",
    layout="wide"
)

CONFIG = json.loads(
    Path(__file__).with_name(
        "config.json"
    ).read_text(encoding="utf-8")
)

JOBS = Path(CONFIG["jobs"])
JOBS.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------
# Helper functions
# ----------------------------------------------------------

def read_table(path):

    if not path.exists():
        return pd.DataFrame()

    try:

        return pd.read_csv(path)

    except pd.errors.EmptyDataError:

        return pd.DataFrame()


def show_table(path, event_id=None):

    table = read_table(path)

    if event_id is not None:

        if "event_id" in table.columns:

            table = table[
                table.event_id == event_id
            ]

    if table.empty:

        st.info("No evidence available.")

    else:

        st.dataframe(
            table,
            width="stretch",
            hide_index=True
        )


def show_image(path):

    if path.exists():

        st.image(
            str(path),
            width="stretch"
        )

    else:

        st.info("Image unavailable.")


# ----------------------------------------------------------
# Website styling
# ----------------------------------------------------------


st.html('\n<style>\n\n.stApp {\n    background-color: #0b1420;\n    color: #e8f0f7;\n}\n\n.block-container {\n    padding-top: 2rem;\n    padding-bottom: 3rem;\n    max-width: 1600px;\n}\n\n[data-testid="stSidebar"] {\n    background-color: #101e2d;\n    border-right: 1px solid #26394b;\n}\n\n[data-testid="stMetric"] {\n    background: linear-gradient(\n        145deg,\n        #172738,\n        #101e2d\n    );\n    border: 1px solid #294154;\n    border-radius: 14px;\n    padding: 20px;\n    box-shadow: 0 4px 15px rgba(0,0,0,0.15);\n}\n\n[data-testid="stMetricValue"] {\n    color: #34d399;\n    font-weight: 750;\n}\n\n[data-testid="stMetricLabel"] {\n    color: #a8bacb;\n}\n\n[data-testid="stTabs"] {\n    margin-top: 18px;\n}\n\n.stTabs [data-baseweb="tab-list"] {\n    gap: 14px;\n    background: #101e2d;\n    border-radius: 12px;\n    padding: 8px;\n}\n\n.stTabs [data-baseweb="tab"] {\n    padding: 12px;\n    border-radius: 8px;\n}\n\n.stTabs [aria-selected="true"] {\n    color: #34d399 !important;\n    background: #16382f;\n}\n\n.stButton button,\n.stDownloadButton button {\n    border-radius: 9px;\n    font-weight: 600;\n}\n\n.hero {\n    padding: 34px;\n    background: linear-gradient(\n        120deg,\n        #102c24,\n        #124c3d,\n        #102333\n    );\n    border-radius: 18px;\n    border: 1px solid #26795b;\n    margin-bottom: 28px;\n}\n\n.hero h1 {\n    font-size: 42px;\n    color: #f0fdf4;\n    margin: 8px 0;\n}\n\n.hero h3 {\n    color: #b7e4ce;\n    font-weight: 400;\n}\n\n.hero-tag {\n    color: #6ee7b7;\n    letter-spacing: 3px;\n    font-size: 12px;\n    font-weight: 700;\n}\n\n.hero-footer {\n    color: #a7c9bc;\n    font-size: 14px;\n    margin-top: 18px;\n}\n\n</style>\n\n<div class="hero">\n    <div class="hero-tag">\n        INTELLIGENT SPORTS ANALYTICS\n    </div>\n\n    <h1>CricketVision AI</h1>\n\n    <h3>\n        Automated Wicket-Taking Delivery Analysis\n    </h3>\n\n    <div class="hero-footer">\n        COMPUTER VISION &nbsp; | &nbsp;\n        BALL TRACKING &nbsp; | &nbsp;\n        MATCH INTELLIGENCE\n    </div>\n</div>\n\n')



# ----------------------------------------------------------
# Sidebar
# ----------------------------------------------------------

# PHASE 73 PROFESSIONAL FRONTEND


def show_interactive_trajectory(
    tracks,
    quality,
    event_id
):

    import altair as alt

    points = read_table(
        tracks / "fresh_track_points.csv"
    )

    summary = read_table(
        tracks / "fresh_tracking_summary.csv"
    )

    association = read_table(
        quality / "association_audit.csv"
    )

    review = read_table(
        quality / "bounce_review.csv"
    )

    required = {
        "event_id",
        "frame_index",
        "timestamp",
        "x",
        "y",
        "confidence",
        "scene_id"
    }

    if not required.issubset(points.columns):

        st.info("Trajectory observations unavailable.")
        return

    p = points[
        points.event_id == event_id
    ].copy()

    if p.empty:

        st.info("No ball observations for this event.")
        return

    for col in [
        "frame_index",
        "timestamp",
        "x",
        "y",
        "confidence"
    ]:

        p[col] = pd.to_numeric(
            p[col],
            errors="coerce"
        )

    p = p.dropna(
        subset=[
            "frame_index",
            "timestamp",
            "x",
            "y",
            "confidence"
        ]
    )

    p = p.sort_values(
        "frame_index"
    ).reset_index(drop=True)

    if p.empty:

        st.info("No usable trajectory coordinates.")
        return

    # ------------------------------------------------------
    # Track reliability screening
    # ------------------------------------------------------

    pitch_support = None

    association_status = "Unavailable"

    if "event_id" in summary.columns:

        s = summary[
            summary.event_id == event_id
        ]

        if (
            not s.empty
            and "pitch_support" in s.columns
        ):

            pitch_support = pd.to_numeric(
                s.iloc[0]["pitch_support"],
                errors="coerce"
            )

    if "event_id" in association.columns:

        a = association[
            association.event_id == event_id
        ]

        if (
            not a.empty
            and "association_status" in a.columns
        ):

            association_status = str(
                a.iloc[0]["association_status"]
            )

    compatible = (
        association_status
        == "Score association compatible"
    )

    sufficient_pitch = (
        pitch_support is not None
        and pd.notna(pitch_support)
        and pitch_support >= 0.30
    )

    screen_passed = (
        compatible
        and sufficient_pitch
        and len(p) >= 5
    )

    if screen_passed:

        st.success(
            "Track passed preliminary evidence screening. "
            "Visual verification is still required."
        )

    else:

        st.warning(
            "Weak or incomplete tracking evidence. "
            "Connected trajectory withheld."
        )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Observations",
        len(p)
    )

    m2.metric(
        "Mean detector confidence",
        f"{p.confidence.mean():.1%}"
    )

    m3.metric(
        "Pitch support",
        (
            f"{pitch_support:.1%}"
            if pitch_support is not None
            and pd.notna(pitch_support)
            else "N/A"
        )
    )

    st.caption(
        "Score association: " + association_status
    )

    # ------------------------------------------------------
    # Separate tracks at scene changes and large time gaps.
    # Do not invent intermediate ball positions.
    # ------------------------------------------------------

    p["segment"] = (
        p.scene_id.ne(
            p.scene_id.shift()
        )
        |
        p.timestamp.diff().gt(0.20)
        |
        p.timestamp.diff().le(0)
    ).cumsum().astype(str)

    p["relative_time"] = (
        p.timestamp
        - p.timestamp.min()
    )

    base_chart = alt.Chart(p).encode(

        x=alt.X(
            "x:Q",
            title="Image X coordinate (pixels)",
            scale=alt.Scale(zero=False)
        ),

        y=alt.Y(
            "y:Q",
            title="Image Y coordinate (pixels)",
            scale=alt.Scale(
                zero=False,
                reverse=True
            )
        )
    )

    observations = base_chart.mark_circle(

        size=75,
        opacity=0.95,
        stroke="#e2e8f0",
        strokeWidth=0.7

    ).encode(

        color=alt.Color(
            "confidence:Q",
            title="Detector confidence",
            scale=alt.Scale(
                domain=[0, 1],
                scheme="viridis"
            )
        ),

        tooltip=[
            alt.Tooltip("frame_index:Q", title="Frame"),
            alt.Tooltip("timestamp:Q", format=".3f"),
            alt.Tooltip("x:Q", format=".2f"),
            alt.Tooltip("y:Q", format=".2f"),
            alt.Tooltip("confidence:Q", format=".3f")
        ]
    )

    layers = []

    if screen_passed:

        path = base_chart.mark_line(
            color="#34d399",
            strokeWidth=2.5,
            strokeDash=[5, 3]
        ).encode(

            detail="segment:N",

            order=alt.Order(
                "frame_index:Q"
            )
        )

        layers.append(path)

    layers.append(observations)

    # ------------------------------------------------------
    # Highlight eligible bounce candidates
    # ------------------------------------------------------

    bounce_columns = {
        "event_id",
        "frame_index",
        "eligible_for_geometry_review"
    }

    if (
        screen_passed
        and bounce_columns.issubset(review.columns)
    ):

        b = review[
            review.event_id.eq(event_id)
            &
            review.eligible_for_geometry_review
            .astype(str).str.lower().eq("true")
        ]

        bounce_points = p[
            p.frame_index.isin(b.frame_index)
        ]

        if not bounce_points.empty:

            bounce_layer = alt.Chart(
                bounce_points
            ).mark_circle(

                size=220,
                color="#fb7185",
                stroke="#ffffff",
                strokeWidth=2

            ).encode(

                x="x:Q",
                y="y:Q",

                tooltip=[
                    alt.Tooltip(
                        "timestamp:Q",
                        title="Candidate bounce time"
                    ),
                    "frame_index:Q"
                ]
            )

            layers.append(bounce_layer)

            st.caption(
                "Pink marker: eligible bounce candidate. "
                "Ground contact is not verified."
            )

    chart = alt.layer(
        *layers
    ).properties(

        height=340,

        title=(
            "Candidate ball path"
            if screen_passed
            else "Detected points - review required"
        )

    ).interactive()

    st.altair_chart(
        chart,
        width="stretch"
    )

    st.caption(
        "Hover over a point to inspect its frame, time "
        "and confidence. Scroll to zoom and drag to pan."
    )

    st.caption(
        "Coordinates are image-space pixels, "
        "not calibrated 3D positions."
    )

    # ------------------------------------------------------
    # Detector confidence over time
    # ------------------------------------------------------

    with st.expander("Observation confidence over time"):

        confidence_chart = alt.Chart(p).mark_circle(

            size=65,
            color="#34d399"

        ).encode(

            x=alt.X(
                "relative_time:Q",
                title="Time from first observation (s)"
            ),

            y=alt.Y(
                "confidence:Q",
                title="Detector confidence",
                scale=alt.Scale(domain=[0, 1])
            ),

            tooltip=[
                "frame_index:Q",
                "timestamp:Q",
                "confidence:Q"
            ]

        ).properties(height=220)

        st.altair_chart(
            confidence_chart,
            width="stretch"
        )

        st.dataframe(
            p[
                [
                    "frame_index",
                    "timestamp",
                    "x",
                    "y",
                    "confidence"
                ]
            ],
            hide_index=True,
            width="stretch"
        )






st.markdown("""
<style>
[data-testid="stMetricLabel"] p {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    font-size: 13px;
}
[data-testid="stMetric"] {
    padding: 14px;
}
</style>
""", unsafe_allow_html=True)

# PHASE 76 COMPLETE APPLICATION INTEGRATION

def run_trajectory_review(result, progress):

    root = Path(result["results_directory"])

    if not result.get("wicket_candidates", 0):

        return "No wicket candidates available"

    if not result.get("tracked_deliveries", 0):

        return "No track candidates available"

    app_dir = Path(
        CONFIG["backend_script"]
    ).parent

    review_dir = root / "trajectory_review"

    review_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    recovery_dir = review_dir / "recovery"

    annotation_dir = review_dir / "annotations"

    recovery_dir.mkdir(exist_ok=True)
    annotation_dir.mkdir(exist_ok=True)

    input_config = review_dir / "input_config"

    input_config.mkdir(exist_ok=True)

    # Reuse the same engines tested on both demos.

    (input_config / "config.json").write_text(
        json.dumps({
            "demos": {
                "Uploaded video": result
            }
        }, indent=2),
        encoding="utf-8"
    )

    stages = [
        (
            "Screening and recovering candidate trajectories",
            app_dir / "phase74_track_improvement.py",
            [
                str(input_config),
                str(recovery_dir)
            ],
            review_dir / "recovery_log.txt"
        ),
        (
            "Generating annotated trajectory videos",
            app_dir / "annotation_engine.py",
            [
                str(input_config),
                str(recovery_dir),
                str(annotation_dir)
            ],
            review_dir / "annotation_log.txt"
        )
    ]

    try:

        for label, script, arguments, logfile in stages:

            progress.update(
                label=label,
                state="running",
                expanded=True
            )

            with logfile.open(
                "w",
                encoding="utf-8"
            ) as log:

                subprocess.run(
                    [
                        CONFIG["backend_python"],
                        "-u",
                        str(script),
                        *arguments
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1200,
                    check=True
                )

        index_file = (
            annotation_dir /
            "website_video_index.json"
        )

        index = json.loads(
            index_file.read_text()
        )

        assert str(root) in index

        for entry in index[str(root)].values():

            for field in [
                "proposed_video",
                "original_video"
            ]:

                filename = entry.get(field)

                if filename:

                    assert Path(filename).is_file()

        status = "Trajectory review completed"

    except Exception as error:

        # The original analysis remains available
        # if the additional review stage fails.

        status = (
            "Additional trajectory review incomplete: "
            + type(error).__name__
        )

    (review_dir / "review_status.json").write_text(
        json.dumps({
            "status": status
        }, indent=2),
        encoding="utf-8"
    )

    return status


# ==========================================================
# LOAD SAVED OR NEWLY GENERATED TRAJECTORY RESULTS
# ==========================================================



# PHASE 82A HEATMAP ANALYTICS



# PHASE 84C BOWLING PHASE INTEGRATION

BOWLING_LABEL = "Bowling-phase candidates (reviewed boundaries)"


def get_manual_bowling_review(root):

    folder = (
        Path(__file__).parent.parent /
        "phase84_bowling_phase_review"
    )

    index_file = (
        folder /
        "annotations/bowling_video_index.json"
    )

    if not index_file.is_file():
        return {}, None

    index = json.loads(
        index_file.read_text(encoding="utf-8")
    )

    entries = index.get(str(root), {})

    if not entries:
        return {}, None

    for name, number in [
        ("IND vs NZ", 1),
        ("Match Highlights", 2)
    ]:

        demo = CONFIG["demos"].get(name, {})

        if demo.get("results_directory") == str(root):

            path = (
                folder /
                f"match_{number:02d}/bowling_phase_candidates.csv"
            )

            if path.is_file():
                return entries, path

    return {}, None




# PHASE 85E AUTOMATIC BOWLING PHASE INTEGRATION

AUTO_LABEL = (
    "Automatic bowling-phase candidates (experimental)"
)


def bowling_label(path):

    if (
        path is not None
        and path.name == "automatic_phase_candidates.csv"
    ):

        return AUTO_LABEL

    return BOWLING_LABEL


def get_bowling_review(root):

    entries, path = get_manual_bowling_review(root)

    if path is not None:

        return entries, path

    folder = (
        root /
        "trajectory_review" /
        "automatic_bowling_phase"
    )

    index_file = folder / "automatic_video_index.json"

    path = folder / "automatic_phase_candidates.csv"

    if index_file.is_file() and path.is_file():

        index = json.loads(
            index_file.read_text(encoding="utf-8")
        )

        if str(root) in index:

            return index[str(root)], path

    return {}, None


def run_automatic_phase(result, job, video, progress):

    root = Path(result["results_directory"])

    if (
        result.get("trajectory_review_status")
        != "Trajectory review completed"
    ):

        return "Automatic phase not run: screening unavailable"

    source = (
        root /
        "trajectory_review/recovery/match_01" /
        "proposed_track_points.csv"
    )

    try:

        if read_table(source).empty:

            return (
                "Automatic phase not run: "
                "no screened observations"
            )

        progress.update(
            label="Selecting experimental bowling-phase candidates",
            state="running"
        )

        app_dir = Path(
            CONFIG["backend_script"]
        ).parent

        log_path = (
            root /
            "trajectory_review/automatic_phase_log.txt"
        )

        with log_path.open(
            "w", encoding="utf-8"
        ) as log:

            subprocess.run(
                [
                    CONFIG["backend_python"],
                    "-u",
                    str(app_dir / "automatic_phase_runner.py"),
                    str(app_dir.parent),
                    str(job),
                    str(video)
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1200
            )

        entries, path = get_bowling_review(root)

        if (
            path is None
            or len(entries) != result["wicket_candidates"]
        ):

            raise RuntimeError(
                "Automatic phase output incomplete"
            )

        return (
            "Automatic phase candidates generated"
            " - review required"
        )

    except Exception as error:

        return (
            "Automatic phase incomplete: "
            + type(error).__name__
        )


def show_bowling_replay(root, event_id):

    index, path = get_bowling_review(root)

    if path is None:

        st.info(
            "Bowling-phase boundary review "
            "is not available for this match."
        )

        return

    st.subheader("Bowling-phase candidate replay")

    entry = index.get(event_id, {})

    st.write(
        entry.get("status", "Review required")
    )

    st.caption(
        entry.get("review_reason", "")
    )

    video = entry.get("bowling_video")

    if video and Path(video).is_file():

        st.video(video)

        st.metric(
            "Retained candidate observations",
            entry["candidate_points"]
        )

        st.download_button(
            "Download bowling-phase replay",
            Path(video).read_bytes(),
            file_name=Path(video).name,
            mime="video/mp4",
            key=f"bowling_replay_{root.name}_{event_id}"
        )

    else:

        st.warning(
            "Bowling-phase trajectory withheld; "
            "diagnostic evidence remains below."
        )

    st.caption(
        ("Experimental motion-based selection; "
         if bowling_label(path) == AUTO_LABEL else
         "Manually selected frame boundaries; ") +
        "ball identity and physical geometry "
        "are not verified."
    )




# PHASE 86F PITCH MAP INTEGRATION

def get_pitch_mapping(root):

    folder = (
        Path(__file__).parent.parent /
        "phase86_pitch_mapping" /
        "pitch_map_results"
    )

    match = next(
        (
            name
            for name in ["IND vs NZ", "Match Highlights"]
            if CONFIG["demos"].get(name, {}).get(
                "results_directory"
            ) == str(root)
        ),
        None
    )

    if match is None:

        return pd.DataFrame(), folder

    table = read_table(
        folder / "pitch_mapping_audit.csv"
    )

    if table.empty or "match" not in table.columns:

        return pd.DataFrame(), folder

    return table[
        table["match"].eq(match)
    ].copy(), folder


def show_conditional_pitch(root, event_id=None):

    table, folder = get_pitch_mapping(root)

    st.markdown("### Experimental physical pitch mapping")

    if event_id is not None and not table.empty:

        table = table[
            table.event_id.eq(event_id)
        ].copy()

    if table.empty:

        st.info(
            "No experimental physical pitch mapping "
            "is available for this selection."
        )

        return

    available = table[
        table.distance_if_contact_m.notna()
        & table.lateral_offset_if_contact_m.notna()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Calibration attempts",
        len(table)
    )

    c2.metric(
        "Conditional projections",
        len(available)
    )

    c3.metric(
        "Verified bounce locations",
        0
    )

    st.warning(
        "Experimental estimates only. Exact ground "
        "contact and physical calibration remain "
        "unverified."
    )

    for row in available.itertuples(index=False):

        st.markdown(f"#### {row.event_id}")

        a, b = st.columns(2)

        a.metric(
            "Conditional distance",
            f"{row.distance_if_contact_m:.3f} m"
        )

        b.metric(
            "Conditional lateral offset",
            f"{row.lateral_offset_if_contact_m:.3f} m"
        )

        number = (
            1 if row.match == "IND vs NZ" else 2
        )

        prefix = f"match_{number:02d}_{row.event_id}"

        image = folder / f"{prefix}_conditional_pitch.png"

        if image.is_file():

            st.image(
                str(image),
                caption=(
                    "Conditional ground-plane projection; "
                    "not a verified bounce location."
                )
            )

        overlay = (
            folder.parent /
            "perspective_calibration" /
            f"{prefix}_calibration_overlay.jpg"
        )

        if overlay.is_file():

            with st.expander(
                "Inspect camera calibration evidence"
            ):

                st.image(str(overlay))

        st.caption(
            "The sensitivity range reflects simulated "
            "pixel perturbations, not validated "
            "measurement uncertainty."
        )

    if available.empty:

        st.info(
            "Physical projections withheld because "
            "calibration evidence is insufficient."
        )

    with st.expander("Calibration audit"):

        st.dataframe(
            table,
            hide_index=True,
            width="stretch"
        )

    st.caption(
        "The verified combined pitch heatmap is withheld. "
        "Image-space heatmaps remain available."
    )





def cv_pitch_read(root, relative):

    import pandas as pd

    root = Path(root).resolve()
    path = (root / relative).resolve()

    if not path.is_relative_to(root):
        return pd.DataFrame()

    if not path.is_file():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except (
        OSError,
        ValueError,
        pd.errors.ParserError
    ):
        return pd.DataFrame()


def cv_pitch_box(value):

    import ast
    import json
    import math

    if isinstance(value, str):

        if len(value) > 100000:
            return None

        try:
            value = json.loads(value)

        except (ValueError, TypeError):

            try:
                value = ast.literal_eval(value)

            except (ValueError, SyntaxError):
                return None

    if not isinstance(value, (list, tuple)):
        return None

    candidates = []

    for item in value:

        if not isinstance(item, dict):
            continue

        try:

            confidence = float(item["confidence"])

            x1, y1, x2, y2 = map(
                float, item["xyxy"]
            )

            if not all(
                math.isfinite(x)
                for x in [
                    confidence, x1, y1, x2, y2
                ]
            ):
                continue

            if (
                confidence >= 0.50
                and x2 > x1
                and y2 > y1
            ):

                candidates.append((
                    confidence, x1, y1, x2, y2
                ))

        except (KeyError, ValueError, TypeError):

            continue

    if not candidates:
        return None

    return max(candidates)


def cv_pitch_tracks(root):

    import pandas as pd
    import numpy as np

    points = cv_pitch_read(
        root,
        "phase57_tracking/fresh_track_points.csv"
    )

    detections = cv_pitch_read(
        root,
        "phase57_tracking/fresh_detections.csv"
    )

    required = {
        "event_id", "scene_id", "frame_index",
        "timestamp", "x", "y", "confidence"
    }

    if not required.issubset(points.columns):
        return pd.DataFrame()

    if not {
        "event_id", "frame_index", "pitch_boxes"
    }.issubset(detections.columns):
        return pd.DataFrame()

    points = points.copy()

    detections = detections.copy()

    for table in [points, detections]:

        table["event_id"] = (
            table["event_id"].astype(str)
        )

        table["frame_index"] = pd.to_numeric(
            table["frame_index"],
            errors="coerce"
        )

        table.dropna(
            subset=["frame_index"],
            inplace=True
        )

    for column in [
        "timestamp", "x", "y", "confidence"
    ]:

        points[column] = pd.to_numeric(
            points[column],
            errors="coerce"
        )

    points = points.dropna(
        subset=[
            "scene_id", "timestamp", "x",
            "y", "confidence"
        ]
    )

    points = points[
        np.isfinite(
            points[
                ["timestamp", "x", "y", "confidence"]
            ]
        ).all(axis=1)
    ].copy()

    points = points.sort_values(
        ["event_id", "scene_id", "timestamp"]
    )

    # Retain observation order before removing rows
    # without valid pitch evidence.

    points["sequence"] = points.groupby(
        ["event_id", "scene_id"]
    ).cumcount()

    boxes = {}

    for row in detections.itertuples(index=False):

        key = (
            row.event_id,
            int(row.frame_index)
        )

        # Reject ambiguous duplicate detection rows.

        if key in boxes:

            boxes[key] = None

        else:

            boxes[key] = cv_pitch_box(
                row.pitch_boxes
            )

    records = []

    for row in points.itertuples(index=False):

        key = (
            row.event_id,
            int(row.frame_index)
        )

        box = boxes.get(key)

        if box is None:
            continue

        pc, x1, y1, x2, y2 = box

        # Image-space coordinates relative to the
        # detected pitch rectangle, NOT a homography.

        u = (row.x - x1) / (x2 - x1)
        v = (row.y - y1) / (y2 - y1)

        if not np.isfinite([u, v]).all():
            continue

        records.append({
            "event_id": row.event_id,
            "scene_id": row.scene_id,
            "frame_index": int(row.frame_index),
            "timestamp": row.timestamp,
            "sequence": row.sequence,
            "pitch_relative_x": u,
            "pitch_relative_y": v,
            "ball_confidence": row.confidence,
            "pitch_confidence": pc,
            "box_x1": x1,
            "box_y1": y1,
            "box_x2": x2,
            "box_y2": y2
        })

    return pd.DataFrame(records)


def cv_pitch_figure(points, bounces):

    import plotly.graph_objects as go
    import pandas as pd
    import numpy as np

    fig = go.Figure()

    # Detected bounding-box reference region.
    # This rectangle is NOT a calibrated pitch map.

    fig.add_shape(
        type="rect",
        x0=0, y0=0,
        x1=1, y1=1,
        fillcolor="#c7b28b",
        line=dict(
            color="#f5e7ca",
            width=2
        ),
        layer="below"
    )

    points = points.sort_values(
        "timestamp"
    )

    x_path = []
    y_path = []

    previous = None

    for row in points.itertuples(index=False):

        if previous is not None:

            gap = (
                row.timestamp
                - previous.timestamp
            )

            if (
                row.sequence != previous.sequence + 1
                or gap > 0.20
            ):

                # Do not draw invented observations
                # across missing tracking evidence.

                x_path.append(None)
                y_path.append(None)

        x_path.append(row.pitch_relative_x)
        y_path.append(row.pitch_relative_y)

        previous = row

    fig.add_trace(go.Scatter(
        x=x_path,
        y=y_path,
        mode="lines",
        name="Observed path segments",
        line=dict(
            color="#38bdf8",
            width=3
        ),
        connectgaps=False,
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=points["pitch_relative_x"],
        y=points["pitch_relative_y"],
        mode="markers",
        name="Ball observations",
        marker=dict(
            size=10,
            color=points["ball_confidence"],
            colorscale="Viridis",
            cmin=0,
            cmax=1,
            showscale=True,
            colorbar=dict(
                title="Confidence"
            ),
            line=dict(
                color="white",
                width=1
            )
        ),
        customdata=points[
            ["timestamp", "frame_index",
             "ball_confidence", "pitch_confidence"]
        ].to_numpy(),
        hovertemplate=(
            "Time: %{customdata[0]:.3f}s"
            "<br>Frame: %{customdata[1]}"
            "<br>Ball confidence: %{customdata[2]:.3f}"
            "<br>Pitch confidence: %{customdata[3]:.3f}"
            "<br>Relative x: %{x:.3f}"
            "<br>Relative y: %{y:.3f}"
            "<extra></extra>"
        )
    ))

    bounce_x = []
    bounce_y = []

    required = {
        "event_id", "frame_index", "x", "y",
        "pitch_supported"
    }

    if required.issubset(bounces.columns):

        for row in bounces.itertuples(index=False):

            if str(row.pitch_supported).lower() != "true":
                continue

            frame = pd.to_numeric(
                row.frame_index,
                errors="coerce"
            )

            match = points[
                (
                    points.event_id
                    == str(row.event_id)
                )
                & (points.frame_index == frame)
            ]

            if len(match) != 1:
                continue

            box = match.iloc[0]

            try:

                u = (
                    float(row.x) - box.box_x1
                ) / (box.box_x2 - box.box_x1)

                v = (
                    float(row.y) - box.box_y1
                ) / (box.box_y2 - box.box_y1)

            except (ValueError, TypeError):

                continue

            if np.isfinite([u, v]).all():

                bounce_x.append(u)
                bounce_y.append(v)

    if bounce_x:

        fig.add_trace(go.Scatter(
            x=bounce_x,
            y=bounce_y,
            mode="markers",
            name="Bounce candidate",
            marker=dict(
                color="#f97316",
                size=18,
                symbol="diamond",
                line=dict(
                    color="white",
                    width=2
                )
            )
        ))

    # Do not clip observations outside the pitch box.

    all_x = (
        [0, 1]
        + points.pitch_relative_x.tolist()
        + bounce_x
    )

    all_y = (
        [0, 1]
        + points.pitch_relative_y.tolist()
        + bounce_y
    )

    fig.update_xaxes(
        title="Relative horizontal image coordinate",
        range=[
            min(all_x) - 0.10,
            max(all_x) + 0.10
        ]
    )

    fig.update_yaxes(
        title="Relative vertical image coordinate",
        range=[
            max(all_y) + 0.10,
            min(all_y) - 0.10
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        title="Pitch-relative ball observations",
        height=540,
        plot_bgcolor="#174b35",
        paper_bgcolor="#101c2a",
        legend=dict(
            orientation="h",
            y=-0.20
        ),
        margin=dict(
            l=45, r=45,
            t=65, b=100
        )
    )


    # Professional schematic pitch markings.
    # These are decorative reference markings,
    # not automatically detected physical landmarks.

    for crease in [0.06, 0.12, 0.88, 0.94]:

        fig.add_shape(
            type="line",
            x0=0.02,
            x1=0.98,
            y0=crease,
            y1=crease,
            line=dict(
                color="#fff8e7",
                width=2
            ),
            layer="below"
        )

    # Return crease reference markings.

    for x in [0.12, 0.88]:

        for start, end in [
            (0.015, 0.12),
            (0.88, 0.985)
        ]:

            fig.add_shape(
                type="line",
                x0=x,
                x1=x,
                y0=start,
                y1=end,
                line=dict(
                    color="#fff8e7",
                    width=1.5
                ),
                layer="below"
            )

    # Three schematic stumps at each pitch end.

    for x in [0.46, 0.50, 0.54]:

        for start, end in [
            (0.025, 0.06),
            (0.94, 0.975)
        ]:

            fig.add_shape(
                type="line",
                x0=x,
                x1=x,
                y0=start,
                y1=end,
                line=dict(
                    color="#725032",
                    width=4
                ),
                layer="below"
            )

    # First and final observed positions.
    # Never label these as release or wicket impact.

    if not points.empty:

        first = points.iloc[0]
        last = points.iloc[-1]

        for point, name, color, symbol in [
            (
                first,
                "First observation",
                "#22c55e",
                "circle-open"
            ),
            (
                last,
                "Final observation",
                "#ef4444",
                "circle-open"
            )
        ]:

            fig.add_trace(go.Scatter(
                x=[point.pitch_relative_x],
                y=[point.pitch_relative_y],
                mode="markers",
                name=name,
                marker=dict(
                    color=color,
                    size=20,
                    symbol=symbol,
                    line=dict(
                        color=color,
                        width=3
                    )
                ),
                customdata=[[point.timestamp]],
                hovertemplate=(
                    name
                    + "<br>Time: %{customdata[0]:.3f}s"
                    + "<extra></extra>"
                )
            ))

    # Direction arrows use only existing connected
    # observations. Never cross a missing-data gap.

    segments = []

    for i in range(1, len(x_path)):

        values = [
            x_path[i-1], y_path[i-1],
            x_path[i], y_path[i]
        ]

        if any(v is None for v in values):
            continue

        x0, y0, x1, y1 = values

        length = np.hypot(
            0.38 * (x1 - x0),
            y1 - y0
        )

        if length >= 0.045:

            segments.append((
                length, x0, y0, x1, y1
            ))

    for _, x0, y0, x1, y1 in sorted(
        segments,
        reverse=True
    )[:3]:

        fig.add_annotation(
            x=x0 + 0.82 * (x1 - x0),
            y=y0 + 0.82 * (y1 - y0),
            ax=x0 + 0.30 * (x1 - x0),
            ay=y0 + 0.30 * (y1 - y0),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2,
            arrowcolor="#38bdf8"
        )

    # Portrait pitch presentation.
    # Changes screen proportions, not source coordinates.

    fig.update_xaxes(
        title="Pitch-relative horizontal coordinate",
        scaleanchor="y",
        scaleratio=0.60,
        constrain="domain",
        showgrid=False,
        zeroline=False,
        showline=False
    )

    fig.update_yaxes(
        title="Pitch-relative vertical coordinate",
        constrain="domain",
        showgrid=False,
        zeroline=False,
        showline=False
    )

    fig.update_layout(
        height=850,
        width=680,
        plot_bgcolor="#174b35",
        paper_bgcolor="#101c2a",
        hovermode="closest",
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.15
        ),
        margin=dict(
            l=65,
            r=65,
            t=100,
            b=125
        )
    )

    fig.add_annotation(
        x=0.5,
        y=1.035,
        xref="paper",
        yref="paper",
        text=(
            "Schematic pitch reference — "
            "not physically calibrated"
        ),
        showarrow=False,
        font=dict(
            size=12,
            color="#cbd5e1"
        )
    )

    return fig


def cv_physical_pitch_points(root):

    import pandas as pd
    import numpy as np

    geometry = cv_pitch_read(
        root,
        "delivery_analysis/quality_review/"
        "geometry_estimates.csv"
    )

    required = {
        "event_id",
        "distance_if_contact_m",
        "lateral_offset_if_contact_m"
    }

    if not required.issubset(geometry.columns):
        return pd.DataFrame()

    geometry = geometry.copy()

    x = "lateral_offset_if_contact_m"
    y = "distance_if_contact_m"

    for column in [x, y]:

        geometry[column] = pd.to_numeric(
            geometry[column],
            errors="coerce"
        )

    geometry = geometry[
        np.isfinite(geometry[[x, y]]).all(axis=1)
    ]

    return geometry[
        geometry[x].between(-1.52, 1.52)
        & geometry[y].between(0, 20.12)
    ].copy()


def cv_show_pitch_intelligence(root):

    import streamlit as st
    import plotly.graph_objects as go

    st.subheader("Interactive Pitch Intelligence")

    st.caption(
        "Review tracked deliveries relative to detected "
        "pitch regions and available conditional geometry."
    )

    points = cv_pitch_tracks(root)

    bounces = cv_pitch_read(
        root,
        "delivery_analysis/bounce_candidates.csv"
    )

    if points.empty:

        st.info(
            "No frame-matched pitch-relative observations "
            "are available for this analysis."
        )

    else:

        event = st.selectbox(
            "Select pitch trajectory",
            sorted(points.event_id.unique()),
            key="cv_pitch_event_" + root.name
        )

        selected = points[
            points.event_id == event
        ]

        scene = st.selectbox(
            "Camera scene",
            sorted(selected.scene_id.unique()),
            key="cv_pitch_scene_" + root.name + str(event)
        )

        selected = selected[
            selected.scene_id == scene
        ]

        st.metric(
            "Pitch-relative observations",
            len(selected)
        )

        st.plotly_chart(
            cv_pitch_figure(selected, bounces),
            width="stretch",
            key="cv_pitch_plot_" + root.name
        )

        st.caption(
            "The rectangle represents the detected pitch "
            "bounding box in image space. Perspective, "
            "camera movement and ball height can affect "
            "these coordinates. It is not a calibrated "
            "top-down trajectory or physical measurement."
        )

        with st.expander("View pitch-relative data"):

            st.dataframe(
                selected[[
                    "frame_index",
                    "timestamp",
                    "pitch_relative_x",
                    "pitch_relative_y",
                    "ball_confidence",
                    "pitch_confidence"
                ]],
                width="stretch",
                hide_index=True
            )

    st.divider()

    st.subheader("Conditional top-down pitch map")

    available = cv_physical_pitch_points(root)

    if available.empty:

        st.info(
            "Physical pitch projection is unavailable: "
            "reliable calibration or landmark evidence "
            "was not established for these candidates."
        )

    else:

        fig = go.Figure()

        fig.add_shape(
            type="rect",
            x0=-1.52, y0=0,
            x1=1.52, y1=20.12,
            fillcolor="#c7b28b",
            line=dict(color="white"),
            layer="below"
        )

        for crease in [1.22, 18.90]:

            fig.add_shape(
                type="line",
                x0=-1.52, x1=1.52,
                y0=crease, y1=crease,
                line=dict(color="white", width=2)
            )

        fig.add_trace(go.Scatter(
            x=available[
                "lateral_offset_if_contact_m"
            ],
            y=available[
                "distance_if_contact_m"
            ],
            text=available["event_id"],
            mode="markers+text",
            textposition="top right",
            marker=dict(
                color="#f97316",
                size=15,
                symbol="diamond"
            ),
            name="Conditional bounce positions"
        ))

        fig.update_layout(
            template="plotly_dark",
            height=580,
            title="Conditional bounce projections",
            plot_bgcolor="#174b35",
            paper_bgcolor="#101c2a"
        )

        fig.update_xaxes(
            range=[-2.5, 2.5],
            title="Conditional lateral offset (m)"
        )

        fig.update_yaxes(
            range=[21, -1],
            title="Conditional distance (m)",
            scaleanchor="x",
            scaleratio=1
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="cv_conditional_pitch_" + root.name
        )

        st.warning(
            "These positions are conditional on the "
            "existing geometry and ground-contact "
            "assumptions. They are not verified "
            "physical measurements."
        )

    st.divider()






def cv_run_metric_geometry(result, video, job):

    import os
    import json
    import hashlib
    import shutil
    import tempfile
    import subprocess

    from pathlib import Path

    root = Path(
        result["results_directory"]
    ).resolve()

    job = Path(job).resolve()
    video = Path(video).resolve()

    if (
        not root.is_relative_to(job)
        or not video.is_relative_to(job)
        or not video.is_file()
    ):

        return "Metric geometry withheld: invalid source"

    destination = root / "conditional_pitch_geometry"

    if destination.exists():

        return "Metric geometry already evaluated"

    # Require the exact video used by the existing
    # tracking pipeline. Repaired inputs are withheld.

    integrity_path = root / "video_integrity.json"

    try:

        integrity = json.loads(
            integrity_path.read_text()
        )

        if (
            integrity.get("valid") is not True
            or integrity.get("repair_applied", False)
        ):

            return (
                "Metric geometry withheld: "
                "source normalization requires review"
            )

        digest = hashlib.sha256()

        with video.open("rb") as file:

            for block in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(block)

        if digest.hexdigest() != result.get(
            "video_sha256"
        ):

            return "Metric geometry withheld: source mismatch"

    except (OSError, ValueError):

        return "Metric geometry withheld: source unavailable"

    review = cv_pitch_read(
        root,
        "delivery_analysis/quality_review/bounce_review.csv"
    )

    required = {
        "event_id",
        "pitch_supported",
        "eligible_for_geometry_review"
    }

    if not required.issubset(review.columns):

        return "No eligible metric geometry evidence"

    eligible = review[
        review.pitch_supported.astype(str)
            .str.lower().eq("true")
        &
        review.eligible_for_geometry_review.astype(str)
            .str.lower().eq("true")
    ]

    if eligible.empty:

        return "No eligible metric geometry evidence"

    # Bound supplementary processing on the hosted server.

    hosted = os.environ.get("CV_HOSTED_MODE") == "1"

    if hosted and len(eligible) > 12:

        return (
            "Metric geometry withheld: "
            "hosted supplementary processing limit"
        )

    worker = (
        Path(CONFIG["backend_script"]).parent /
        "conditional_pitch_worker.py"
    )

    if not worker.is_file():

        return "Metric geometry worker unavailable"

    temporary = Path(
        tempfile.mkdtemp(
            prefix="metric_geometry_",
            dir=str(root)
        )
    )

    try:

        import sys

        env = os.environ.copy()

        env.update({
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MPLBACKEND": "Agg"
        })

        with (temporary / "geometry_log.txt").open(
            "w", encoding="utf-8"
        ) as log:

            completed = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(worker),
                    str(temporary),
                    str(video),
                    str(root)
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=180 if hosted else 600
            )

        if completed.returncode != 0:

            return "Metric geometry evaluation failed"

        report_path = (
            temporary /
            "adaptive_geometry_report.json"
        )

        reports = json.loads(
            report_path.read_text()
        )

        if not isinstance(reports, list):

            return "Metric geometry report unavailable"

        accepted = [
            item for item in reports
            if item.get("projection_accepted") is True
        ]

        # Publish completed supplementary outputs only.

        temporary.rename(destination)

        return (
            f"Metric geometry evaluated: "
            f"{len(accepted)}/{len(reports)} "
            "conditional positions"
        )

    except subprocess.TimeoutExpired:

        return (
            "Metric geometry time limit reached; "
            "original analysis preserved"
        )

    except (OSError, ValueError, RuntimeError):

        return (
            "Metric geometry unavailable; "
            "original analysis preserved"
        )

    finally:

        if temporary.exists():

            shutil.rmtree(temporary)





def cv_show_trajectory_quality(root):

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st

    with st.expander("Confidence-aware trajectory review"):

        points = cv_pitch_read(
            root,
            "phase57_tracking/fresh_track_points.csv"
        )

        required = {
            "event_id", "scene_id",
            "frame_index", "timestamp",
            "x", "y", "confidence"
        }

        if (
            points.empty
            or not required.issubset(points.columns)
        ):

            st.info("Trajectory observations unavailable.")
            return

        points = points.copy()

        numeric = [
            "frame_index", "timestamp",
            "x", "y", "confidence"
        ]

        for col in numeric:

            points[col] = pd.to_numeric(
                points[col], errors="coerce"
            )

        points = points[
            np.isfinite(points[numeric]).all(axis=1)
        ]

        if points.empty:

            st.info("No usable trajectory observations.")
            return

        event = st.selectbox(
            "Review delivery",
            sorted(points.event_id.unique()),
            key="quality_event_" + root.name
        )

        selected = points[
            points.event_id == event
        ]

        scenes = selected.scene_id.dropna().unique()

        if len(scenes) == 0:
            return

        scene = st.selectbox(
            "Review camera scene",
            sorted(scenes),
            key="quality_scene_" + root.name
        )

        selected = selected[
            selected.scene_id == scene
        ].sort_values("frame_index").copy()

        if selected.frame_index.duplicated().any():

            st.warning("Ambiguous frame observations.")
            return

        threshold = 0.45

        selected["uncertain"] = (
            selected.confidence < threshold
        )

        bounces = cv_pitch_read(
            root,
            "delivery_analysis/bounce_candidates.csv"
        )

        bounce_frames = set()

        if {
            "event_id", "frame_index", "pitch_supported"
        }.issubset(bounces.columns):

            bounce_frames = set(
                bounces.loc[
                    (bounces.event_id == event)
                    & bounces.pitch_supported.astype(str)
                        .str.lower().eq("true"),
                    "frame_index"
                ].astype(int)
            )

        selected["bounce_candidate"] = (
            selected.frame_index.isin(bounce_frames)
        )

        a, b, c = st.columns(3)

        a.metric(
            "Tracked observations",
            len(selected)
        )

        b.metric(
            "Above review threshold",
            int((~selected.uncertain).sum())
        )

        c.metric(
            "Uncertain observations",
            int(selected.uncertain.sum())
        )

        fig = go.Figure()

        rows = list(selected.itertuples())

        # Estimate the normal observation interval.
        # Never connect across substantial gaps.

        intervals = np.diff(
            selected.timestamp.to_numpy()
        )

        intervals = intervals[intervals > 0]

        max_gap = (
            min(0.15, 1.5 * np.median(intervals))
            if len(intervals)
            else 0.15
        )

        line_x = []
        line_y = []

        for previous, current in zip(
            rows[:-1], rows[1:]
        ):

            gap = (
                current.timestamp
                - previous.timestamp
            )

            if (
                previous.uncertain
                or current.uncertain
                or not 0 < gap <= max_gap
            ):

                continue

            line_x.extend([
                previous.x, current.x, None
            ])

            line_y.extend([
                previous.y, current.y, None
            ])

        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                line=dict(
                    color="#38bdf8",
                    width=2
                ),
                name="Supported visual connections",
                connectgaps=False,
                hoverinfo="skip"
            )
        )

        for uncertain, label, colour, symbol in [
            (
                False,
                "Above review threshold",
                "#38bdf8",
                "circle"
            ),
            (
                True,
                "Uncertain observation",
                "#facc15",
                "circle-open"
            )
        ]:

            group = selected[
                selected.uncertain == uncertain
            ]

            fig.add_trace(
                go.Scatter(
                    x=group.x,
                    y=group.y,
                    mode="markers",
                    name=label,
                    marker=dict(
                        color=colour,
                        symbol=symbol,
                        size=10
                    ),
                    customdata=group[
                        [
                            "frame_index",
                            "timestamp",
                            "confidence"
                        ]
                    ].to_numpy(),
                    hovertemplate=(
                        "Frame: %{customdata[0]:.0f}"
                        "<br>Time: %{customdata[1]:.3f}s"
                        "<br>Confidence: %{customdata[2]:.1%}"
                        "<extra></extra>"
                    )
                )
            )

        bounce = selected[
            selected.bounce_candidate
        ]

        if not bounce.empty:

            fig.add_trace(
                go.Scatter(
                    x=bounce.x,
                    y=bounce.y,
                    mode="markers",
                    name="Bounce candidate",
                    marker=dict(
                        symbol="diamond-open",
                        color="#f97316",
                        size=18,
                        line=dict(width=3)
                    )
                )
            )

        fig.update_layout(
            template="plotly_dark",
            height=530,
            title="Observed ball trajectory — quality review",
            xaxis_title="Image X (pixels)",
            yaxis_title="Image Y (pixels)",
            legend=dict(
                orientation="h",
                y=-0.22
            )
        )

        fig.update_yaxes(
            autorange="reversed",
            scaleanchor="x",
            scaleratio=1
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="trajectory_quality_" + root.name
        )

        st.caption(
            "All usable original observations are retained. "
            "Connections across uncertain points or gaps "
            "are withheld. No smoothing or interpolation. "
            "Image-space coordinates are not physical 3D positions."
        )

        st.caption(
            "Detector confidence is not measured accuracy. "
            "The 45% threshold is a provisional review flag."
        )

        st.dataframe(
            selected[
                [
                    "frame_index",
                    "timestamp",
                    "confidence",
                    "uncertain",
                    "bounce_candidate"
                ]
            ],
            hide_index=True,
            width="stretch"
        )



def cv_metric_bounce_count(root):

    import json
    import numpy as np
    import pandas as pd

    root = Path(root).resolve()

    folder = root / "conditional_pitch_geometry"

    points = cv_pitch_read(
        root,
        "conditional_pitch_geometry/"
        "conditional_bounce_positions.csv"
    )

    required = {
        "event_id",
        "lateral_m",
        "distance_m",
        "accepted_references"
    }

    if points.empty:

        # Zero only when evaluation completed
        # without accepted positions.
        report_path = (
            folder / "adaptive_geometry_report.json"
        )

        try:

            if not report_path.resolve().is_relative_to(root):
                return None

            reports = json.loads(
                report_path.read_text()
            )

            if isinstance(reports, list) and all(
                isinstance(item, dict)
                and item.get("projection_accepted") is False
                for item in reports
            ):

                return 0

        except (OSError, ValueError, TypeError):

            pass

        return None

    if not required.issubset(points.columns):

        return None

    points = points.copy()

    for col in ["lateral_m", "distance_m"]:

        points[col] = pd.to_numeric(
            points[col], errors="coerce"
        )

    if (
        not points.event_id.is_unique
        or points.event_id.isna().any()
        or not np.isfinite(
            points[["lateral_m", "distance_m"]]
        ).all().all()
        or not points.lateral_m.between(
            -1.52, 1.52
        ).all()
        or not points.distance_m.between(
            0, 20.12
        ).all()
    ):

        return None

    return int(len(points))


def cv_show_metric_heatmap(root, result):

    import json
    import numpy as np
    import pandas as pd
    import streamlit as st

    root = Path(root)

    folder = root / "conditional_pitch_geometry"

    st.subheader("Automatic Metric Pitch Analytics")

    st.caption(
        "Ground-plane bounce estimates in metres, "
        "conditional on camera mapping, orientation "
        "and candidate ground contact."
    )

    if result.get("metric_geometry_status"):

        st.caption(
            result["metric_geometry_status"]
        )

    st.warning(
        "Physical airborne trajectory is not established. "
        "These are conditional bounce estimates, "
        "not independently verified measurements."
    )

    points = cv_pitch_read(
        root,
        "conditional_pitch_geometry/"
        "conditional_bounce_positions.csv"
    )

    required = {
        "event_id",
        "lateral_m",
        "distance_m",
        "accepted_references"
    }

    if (
        points.empty
        or not required.issubset(points.columns)
    ):

        st.info(
            "No supported conditional metric "
            "bounce locations are available."
        )

        return

    points = points.copy()

    for name in ["lateral_m", "distance_m"]:

        points[name] = pd.to_numeric(
            points[name], errors="coerce"
        )

    if (
        not points.event_id.is_unique
        or not np.isfinite(
            points[["lateral_m", "distance_m"]]
        ).all().all()
        or not points.lateral_m.between(
            -1.52, 1.52
        ).all()
        or not points.distance_m.between(
            0, 20.12
        ).all()
    ):

        st.warning(
            "Metric geometry failed consistency checks."
        )

        return

    st.metric(
        "Conditional metric bounce positions",
        len(points)
    )


    import plotly.graph_objects as go

    def style_pitch(fig, title):

        fig.add_shape(
            type="rect",
            x0=-1.52,
            x1=1.52,
            y0=0,
            y1=20.12,
            fillcolor="#c7b28b",
            line=dict(color="#ffffff", width=1),
            layer="below"
        )

        for y in [0, 1.22, 18.90, 20.12]:

            fig.add_shape(
                type="line",
                x0=-1.52,
                x1=1.52,
                y0=y,
                y1=y,
                line=dict(
                    color="white",
                    width=2
                )
            )

        for y in [1.22, 18.90]:

            for x in [-1.32, 1.32]:

                fig.add_shape(
                    type="line",
                    x0=x,
                    x1=x,
                    y0=y-0.5,
                    y1=y+0.5,
                    line=dict(
                        color="white",
                        width=2
                    )
                )

        for y in [0, 20.12]:

            for x in [-0.114, 0, 0.114]:

                fig.add_shape(
                    type="circle",
                    x0=x-0.045,
                    x1=x+0.045,
                    y0=y-0.045,
                    y1=y+0.045,
                    fillcolor="#563b22",
                    line=dict(color="#563b22")
                )

        fig.update_layout(
            title=title,
            template="plotly_dark",
            height=650,
            paper_bgcolor="#111b17",
            plot_bgcolor="#174b35",
            margin=dict(
                l=55, r=55,
                t=65, b=55
            ),
            showlegend=False
        )

        fig.update_xaxes(
            title="Lateral offset (m)",
            range=[-3, 3],
            showgrid=False,
            zeroline=False,
            constrain="domain"
        )

        fig.update_yaxes(
            title="Distance from far stumps (m)",
            range=[21.12, -1],
            scaleanchor="x",
            scaleratio=1,
            showgrid=False,
            zeroline=False
        )

        return fig

    bounce_tab, count_tab = st.tabs([
        "Bounce locations",
        "Physical pitch heatmap"
    ])

    with bounce_tab:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=points.lateral_m,
                y=points.distance_m,
                mode="markers",
                customdata=points[
                    ["event_id", "accepted_references"]
                ].to_numpy(),
                marker=dict(
                    color="#fb923c",
                    size=13,
                    symbol="diamond",
                    line=dict(
                        color="white",
                        width=1.5
                    )
                ),
                hovertemplate=(
                    "Delivery: %{customdata[0]}"
                    "<br>Lateral: %{x:.3f} m"
                    "<br>Distance: %{y:.3f} m"
                    "<br>Supporting references: "
                    "%{customdata[1]}"
                    "<extra>Conditional estimate</extra>"
                )
            )
        )

        style_pitch(
            fig,
            "Conditional Metric Bounce Locations"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="metric_locations_" + root.name
        )

    with count_tab:

        counts, xe, ye = np.histogram2d(
            points.lateral_m,
            points.distance_m,
            bins=[
                np.linspace(-1.52, 1.52, 9),
                np.linspace(0, 20.12, 21)
            ]
        )

        assert int(counts.sum()) == len(points)

        st.caption(
            f"{len(points)} distinct bounce candidates | "
            f"{int((counts > 0).sum())} occupied cells | "
            "8 x 20 pitch grid"
        )

        if len(points) >= 2:

            z = counts.T.astype(float)

            z[z == 0] = np.nan

            fig = go.Figure()

            fig.add_trace(
                go.Heatmap(
                    x=(xe[:-1] + xe[1:])/2,
                    y=(ye[:-1] + ye[1:])/2,
                    z=z,
                    colorscale="YlOrRd",
                    zmin=0,
                    zmax=max(1, float(counts.max())),
                    zsmooth=False,
                    hoverongaps=False,
                    colorbar=dict(
                        title="Count",
                        dtick=1
                    ),
                    hovertemplate=(
                        "Lateral cell centre: %{x:.2f} m"
                        "<br>Distance cell centre: %{y:.2f} m"
                        "<br>Candidate count: %{z:.0f}"
                        "<extra></extra>"
                    )
                )
            )

            style_pitch(
                fig,
                "Conditional Bounce Count Heatmap"
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="metric_counts_" + root.name
            )

        else:

            st.info(
                "Only one mapped bounce candidate. "
                "See the individual bounce location."
            )

    preview = folder / "adaptive_pitch_map.png"

    if preview.is_file():

        with st.expander("Original calibration evidence"):

            st.image(
                str(preview),
                width="stretch"
            )

    st.dataframe(
        points,
        width="stretch",
        hide_index=True
    )

    if len(points) < 10:

        st.info(
            "Small sample: interpret this as a "
            "descriptive bounce-count visualization, "
            "not an established bowling pattern."
        )

    st.caption(
        "Negative lateral coordinates refer to the "
        "project's assumed pitch orientation, not "
        "automatically established off-side or leg-side."
    )

    st.download_button(
        "Download conditional metric bounce coordinates",
        points.to_csv(index=False),
        file_name="conditional_bounce_positions.csv",
        mime="text/csv",
        key="metric_bounce_" + root.name
    )

    st.divider()


def show_professional_pitch(root):

    import plotly.graph_objects as go

    st.markdown("### Cricket Pitch Intelligence")

    st.caption(
        "Physical pitch visualization and "
        "frame-linked bounce evidence."
    )

    evidence = (
        Path(__file__).parent.parent
        / "phase93_pitch_evidence"
    )

    index = evidence / "review_index.json"

    reviews = (
        json.loads(index.read_text())
        if index.is_file()
        else []
    )

    name = next(
        (
            key
            for key, value in CONFIG["demos"].items()
            if str(value.get("results_directory"))
            == str(root)
        ),
        None
    )

    selected_reviews = [
        item for item in reviews
        if item["match"] == name
    ]

    calibration, _ = get_pitch_mapping(root)

    available = pd.DataFrame()

    if not calibration.empty:

        available = calibration[
            calibration.distance_if_contact_m.notna()
            & calibration.lateral_offset_if_contact_m.notna()
        ].copy()

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Reviewed bounce candidates",
        len(selected_reviews)
    )

    m2.metric(
        "Conditional projections",
        len(available)
    )

    m3.metric(
        "Verified pitch bounces",
        0
    )

    fig = go.Figure()

    # Pitch background is schematic.
    # No artificial density observations.

    fig.add_shape(
        type="rect",
        x0=-1.525,
        x1=1.525,
        y0=0,
        y1=20.12,
        fillcolor="#baa67f",
        line=dict(
            color="#f0dfbd",
            width=2
        ),
        layer="below"
    )

    for crease in [1.22, 18.90]:

        fig.add_shape(
            type="line",
            x0=-1.525,
            x1=1.525,
            y0=crease,
            y1=crease,
            line=dict(
                color="white",
                width=2
            )
        )

    fig.add_shape(
        type="line",
        x0=0,
        x1=0,
        y0=1.22,
        y1=18.90,
        line=dict(
            color="#f1f5f9",
            dash="dot",
            width=1
        )
    )

    # Symbolic wicket markers.

    for end in [0, 20.12]:

        fig.add_trace(go.Scatter(
            x=[-0.11, 0, 0.11],
            y=[end] * 3,
            mode="markers",
            marker=dict(
                color="#ffffff",
                size=7,
                symbol="square"
            ),
            hoverinfo="skip",
            showlegend=False
        ))

    if not available.empty:

        fig.add_trace(go.Scatter(

            x=available.lateral_offset_if_contact_m,

            y=available.distance_if_contact_m,

            mode="markers",

            text=available.event_id,

            name="Conditional projection",

            marker=dict(
                size=19,
                color="#facc15",
                symbol="circle-open",
                line=dict(
                    color="#facc15",
                    width=3
                )
            ),

            hovertemplate=(
                "Candidate %{text}"
                "<br>Conditional lateral: %{x:.3f} m"
                "<br>Conditional distance: %{y:.3f} m"
                "<br>Ground contact unverified"
                "<extra></extra>"
            )
        ))

    fig.add_annotation(
        x=0, y=-0.9,
        text="BATTER'S END",
        showarrow=False,
        font=dict(color="white", size=12)
    )

    fig.add_annotation(
        x=0, y=21.0,
        text="BOWLER'S END",
        showarrow=False,
        font=dict(color="white", size=12)
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1420",
        plot_bgcolor="#174b36",
        height=600,
        margin=dict(
            l=45, r=25, t=20, b=45
        ),
        xaxis=dict(
            title="Lateral offset (m)",
            range=[-2.4, 2.4],
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            title="Distance from batter's stumps (m)",
            range=[21.7, -1.6],
            showgrid=False,
            zeroline=False
        ),
        legend=dict(
            orientation="h",
            y=-0.17
        )
    )

    left, right = st.columns([1, 1])

    with left:

        st.plotly_chart(
            fig,
            width="stretch",
            key="professional_pitch_" + root.name,
            config={"displaylogo": False}
        )

        st.caption(
            "Schematic pitch, not a verified "
            "physical density heatmap. "
            "Yellow open markers, when available, "
            "are conditional projections only."
        )

    with right:

        st.markdown("#### Frame-linked bounce evidence")

        if selected_reviews:

            options = {
                (
                    item["event_id"]
                    + " | Frame "
                    + str(item["frame_index"])
                ): item
                for item in selected_reviews
            }

            choice = st.selectbox(
                "Select reviewed bounce",
                list(options),
                key="pitch_review_" + root.name
            )

            item = options[choice]

            st.image(
                str(evidence / item["image"]),
                caption=(
                    f"Original frame {item['frame_index']}"
                    f" | {item['timestamp']:.3f}s"
                ),
                width="stretch"
            )

            st.warning(item["review_notes"])

            st.caption(
                "Yellow ring: recorded candidate "
                "coordinate, not verified ground contact."
            )

        else:

            st.info(
                "No manual bounce assessment is "
                "available for this analysis."
            )

        st.markdown("#### Evidence quality")

        st.write("Ground contact: Unverified")

        st.write("Physical density map: Withheld")

        st.write("Line-and-length zones: Not established")

        st.caption(
            "Off/leg classification requires "
            "known batting orientation."
        )

    st.divider()


def show_3d_heatmap(selected, grid, root):

    import numpy as np
    import plotly.graph_objects as go

    st.markdown("### Interactive 3D Analytics")

    mode = st.radio(
        "3D visualization",
        [
            "Observation density",
            "Spatiotemporal trajectory"
        ],
        horizontal=True,
        key="professional_3d_mode_" + root.name
    )

    fig = go.Figure()

    if mode == "Observation density":

        nonzero = grid[grid.observations.gt(0)]

        peak = max(
            1, int(grid.observations.max())
        )

        for row in nonzero.itertuples():

            x0, x1 = row.x0, row.x1
            y0, y1 = row.y0, row.y1

            h = int(row.observations)

            # Exact-count rectangular 3D columns.

            fig.add_trace(go.Mesh3d(

                x=[
                    x0, x1, x1, x0,
                    x0, x1, x1, x0
                ],

                y=[
                    y0, y0, y1, y1,
                    y0, y0, y1, y1
                ],

                z=[0, 0, 0, 0, h, h, h, h],

                i=[0,0,4,4,0,0,1,1,2,2,3,3],

                j=[1,2,5,6,1,5,2,6,3,7,0,4],

                k=[2,3,6,7,5,4,6,5,7,6,4,7],

                color=(
                    "#f5d77b"
                    if h == peak and peak > 1
                    else "#34d399"
                ),

                opacity=0.95,

                flatshading=True,

                hoverinfo="skip",

                showscale=False,

                showlegend=False
            ))

        fig.add_trace(go.Scatter3d(

            x=(nonzero.x0 + nonzero.x1) / 2,

            y=(nonzero.y0 + nonzero.y1) / 2,

            z=nonzero.observations,

            mode="markers+text",

            text=nonzero.observations.astype(str),

            textposition="top center",

            marker=dict(
                size=4,
                color="#ffffff"
            ),

            hovertemplate=(
                "Image X: %{x:.2f}px"
                "<br>Image Y: %{y:.2f}px"
                "<br>Count: %{z}"
                "<extra></extra>"
            ),

            showlegend=False
        ))

        ztitle = "Observation count"

        zaxis = dict(
            title=ztitle,
            range=[0, peak * 1.3],
            dtick=1
        )

        caption = (
            "Column height represents the exact "
            "number of observations in each cell. "
            "It does not represent ball height."
        )

    else:

        if "timestamp" not in selected.columns:

            st.info("Time observations unavailable.")

            return

        p = selected.copy()

        p["timestamp"] = pd.to_numeric(
            p.timestamp,
            errors="coerce"
        )

        p = p[np.isfinite(p.timestamp)].copy()

        if p.empty:

            st.info("No usable time observations.")

            return

        p = p.sort_values("timestamp")

        relative_time = (
            p.timestamp - p.timestamp.min()
        )

        fig.add_trace(go.Scatter3d(

            x=p.x,

            y=p.y,

            z=relative_time,

            mode="markers",

            marker=dict(
                size=6,
                color=p.confidence,
                colorscale="Viridis",
                cmin=0,
                cmax=1,
                colorbar=dict(
                    title="Confidence"
                ),
                line=dict(
                    color="white",
                    width=0.5
                )
            ),

            customdata=p.confidence,

            hovertemplate=(
                "X: %{x:.2f}px"
                "<br>Y: %{y:.2f}px"
                "<br>Relative time: %{z:.3f}s"
                "<br>Confidence: %{customdata:.1%}"
                "<extra></extra>"
            ),

            showlegend=False
        ))

        zaxis = dict(
            title="Relative time (s)"
        )

        caption = (
            "This is an image-space/time visualization "
            "of recorded observations. "
            "No physical 3D trajectory is claimed."
        )

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor="#0b1420",

        height=500,

        margin=dict(
            l=10, r=10, t=10, b=10
        ),

        scene=dict(

            bgcolor="#101e2d",

            xaxis=dict(
                title="Image X (px)",
                range=[
                    float(grid.x0.min()),
                    float(grid.x1.max())
                ]
            ),

            yaxis=dict(
                title="Image Y (px)",
                range=[
                    float(grid.y1.max()),
                    float(grid.y0.min())
                ]
            ),

            zaxis=zaxis,

            aspectmode="cube",

            camera=dict(
                eye=dict(
                    x=1.5,
                    y=1.6,
                    z=1.3
                )
            )
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="professional_3d_chart_" + root.name,
        config={
            "displaylogo": False,
            "scrollZoom": True
        }
    )

    st.caption(caption)

    st.caption(
        "Drag to rotate, scroll to zoom, "
        "or export the chart using its toolbar."
    )

def show_heatmap_analytics(root, events):

    import numpy as np
    import altair as alt

    st.subheader("Wicket Delivery Heatmap Analytics")

    st.caption(
        "Explore the distribution of observed ball "
        "positions and detector confidence."
    )

    show_professional_pitch(root)

    _, recovery_dir = get_trajectory_review(root)

    baseline_path = (
        root / "phase57_tracking" /
        "fresh_track_points.csv"
    )

    sources = {
        "Original diagnostic observations":
            baseline_path
    }

    if recovery_dir is not None:

        screened_path = (
            recovery_dir /
            "proposed_track_points.csv"
        )

        if screened_path.is_file():

            sources = {
                "Screened trajectory candidates":
                    screened_path,
                **sources
            }

    bowling_index, bowling_path = get_bowling_review(root)

    if bowling_path is not None:
        sources = {bowling_label(bowling_path): bowling_path, **sources}

    version = st.radio(
        "Heatmap data source",
        list(sources),
        horizontal=True,
        key="heatmap_version_" + root.name
    )

    if version == bowling_label(bowling_path):

        st.caption(
            "Only retained bowling-phase candidate "
            "observations are included; "
            "not a calibrated pitch map."
        )

    points = read_table(sources[version])

    required = {
        "event_id", "scene_id",
        "x", "y", "confidence"
    }

    if (
        points.empty
        or not required.issubset(points.columns)
    ):

        st.info("No suitable trajectory observations.")
        return

    points = points.copy()

    for column in ["x", "y", "confidence"]:

        points[column] = pd.to_numeric(
            points[column],
            errors="coerce"
        )

    points = points[
        np.isfinite(points["x"])
        & np.isfinite(points["y"])
        & np.isfinite(points["confidence"])
        & points["confidence"].between(0, 1)
        & points["scene_id"].notna()
        & points["event_id"].notna()
    ].copy()

    if points.empty:

        st.info("No valid observations available.")
        return

    points["event_id"] = points["event_id"].astype(str)
    points["scene_id"] = points["scene_id"].astype(str)

    # ------------------------------------------------
    # Match-level statistics
    # ------------------------------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Tracks represented",
        points.event_id.nunique()
    )

    c2.metric(
        "Observed positions",
        len(points)
    )

    c3.metric(
        "Mean detector confidence",
        f"{points.confidence.mean():.1%}"
    )

    # ------------------------------------------------
    # Match-level confidence heatmap
    # ------------------------------------------------

    st.markdown("### Match-level confidence distribution")

    labels = [
        "0-25%",
        "25-50%",
        "50-75%",
        "75-100%"
    ]

    points["confidence_band"] = pd.cut(
        points.confidence,
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=labels,
        include_lowest=True
    )

    confidence_grid = (
        points.groupby(
            ["event_id", "confidence_band"],
            observed=False
        )
        .size()
        .reset_index(name="observations")
    )

    confidence_grid["confidence_band"] = (
        confidence_grid["confidence_band"].astype(str)
    )


    confidence_base = alt.Chart(
        confidence_grid
    ).encode(

        x=alt.X(
            "confidence_band:N",
            sort=labels,
            title="Detector confidence",
            axis=alt.Axis(
                labelAngle=0,
                labelPadding=10
            )
        ),

        y=alt.Y(
            "event_id:N",
            title="Wicket candidate"
        )
    )

    max_count = max(
        2, int(confidence_grid.observations.max())
    )

    cells = confidence_base.mark_rect(
        cornerRadius=4,
        stroke="#0b1420",
        strokeWidth=2
    ).encode(

        color=alt.Color(
            "observations:Q",
            scale=alt.Scale(
                domain=[0, max_count],
                range=[
                    "#162536",
                    "#198d83",
                    "#f2dfa0"
                ]
            ),
            title="Observations"
        ),

        tooltip=[
            "event_id:N",
            "confidence_band:N",
            "observations:Q"
        ]
    )

    cell_text = confidence_base.mark_text(
        fontSize=12,
        fontWeight="bold"
    ).encode(

        text=alt.Text(
            "observations:Q",
            format="d"
        ),

        color=alt.condition(
            alt.datum.observations >= max_count * 0.7,
            alt.value("#102b28"),
            alt.value("#ffffff")
        )
    )

    confidence_chart = (
        cells + cell_text
    ).properties(
        height=max(
            220,
            points.event_id.nunique() * 31
        )
    ).configure_view(
        stroke=None
    )

    st.altair_chart(
        confidence_chart,
        width="stretch"
    )

    st.caption(
        "This chart summarizes detector confidence "
        "across deliveries. Confidence is not "
        "independently measured accuracy."
    )

    # ------------------------------------------------
    # Individual delivery spatial heatmap
    # ------------------------------------------------

    st.markdown("### Individual delivery spatial heatmap")

    event_id = st.selectbox(
        "Select wicket for spatial heatmap",
        sorted(points.event_id.unique()),
        key="heatmap_event_" + root.name
    )

    selected = points[
        points.event_id == event_id
    ].copy()

    scene = st.selectbox(
        "Camera scene",
        sorted(selected.scene_id.unique()),
        key="heatmap_scene_" + root.name
    )

    selected = selected[
        selected.scene_id == scene
    ].copy()

    bins = st.slider(
        "Heatmap grid resolution",
        min_value=4,
        max_value=12,
        value=6,
        key="heatmap_bins_" + root.name
    )

    xs = selected.x.to_numpy()
    ys = selected.y.to_numpy()

    xpad = max(3.0, float(np.ptp(xs)) * 0.05)
    ypad = max(3.0, float(np.ptp(ys)) * 0.05)

    xmin = float(xs.min()) - xpad
    xmax = float(xs.max()) + xpad

    ymin = float(ys.min()) - ypad
    ymax = float(ys.max()) + ypad

    counts, xedges, yedges = np.histogram2d(
        xs,
        ys,
        bins=bins,
        range=[
            [xmin, xmax],
            [ymin, ymax]
        ]
    )

    rows = []

    for i in range(bins):

        for j in range(bins):

            rows.append({

                "x0": float(xedges[i]),
                "x1": float(xedges[i + 1]),
                "y0": float(yedges[j]),
                "y1": float(yedges[j + 1]),

                "observations": int(
                    counts[i, j]
                )
            })

    grid = pd.DataFrame(rows)

    assert int(grid.observations.sum()) == len(selected)


    occupied = int(
        grid.observations.gt(0).sum()
    )

    peak = int(
        grid.observations.max()
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Delivery observations",
        len(selected)
    )

    m2.metric(
        "Occupied cells",
        f"{occupied}/{bins * bins}"
    )

    m3.metric(
        "Peak cell count",
        peak
    )

    show_markers = st.checkbox(
        "Show observed ball positions",
        value=True,
        key="professional_markers_" + root.name
    )

    xscale = alt.Scale(
        domain=[xmin, xmax],
        nice=False,
        zero=False
    )

    yscale = alt.Scale(
        domain=[ymin, ymax],
        reverse=True,
        nice=False,
        zero=False
    )

    heatmap = alt.Chart(grid).mark_rect(
        cornerRadius=2,
        stroke="#334155",
        strokeWidth=0.7
    ).encode(

        x=alt.X(
            "x0:Q",
            scale=xscale,
            title="Image X (pixels)"
        ),

        x2="x1:Q",

        y=alt.Y(
            "y0:Q",
            scale=yscale,
            title="Image Y (pixels)"
        ),

        y2="y1:Q",

        color=alt.Color(
            "observations:Q",
            scale=alt.Scale(
                domain=[0, max(2, peak)],
                range=[
                    "#162536",
                    "#198d83",
                    "#f2dfa0"
                ]
            ),
            title="Observation count"
        ),

        tooltip=[
            "observations:Q",
            alt.Tooltip("x0:Q", format=".1f"),
            alt.Tooltip("x1:Q", format=".1f"),
            alt.Tooltip("y0:Q", format=".1f"),
            alt.Tooltip("y1:Q", format=".1f")
        ]
    )

    observed_points = alt.Chart(
        selected
    ).mark_circle(

        size=45,
        color="white",
        stroke="#111827",
        strokeWidth=1,
        opacity=0.9

    ).encode(

        x=alt.X("x:Q", scale=xscale),
        y=alt.Y("y:Q", scale=yscale),

        tooltip=[
            "event_id:N",
            alt.Tooltip("x:Q", format=".2f"),
            alt.Tooltip("y:Q", format=".2f"),
            alt.Tooltip("confidence:Q", format=".1%")
        ]
    )

    spatial_chart = (
        heatmap + observed_points
        if show_markers
        else heatmap
    ).properties(
        height=420
    ).configure_view(
        stroke=None
    )

    st.altair_chart(
        spatial_chart,
        width="stretch"
    )

    st.write("Selected delivery:", event_id)
    st.write("Observed positions:", len(selected))

    st.caption(
        "White dots are actual recorded detection "
        "coordinates. Heatmap cells show their counts. "
        "The chart is fitted to the observed area "
        "of one camera scene."
    )

    if len(selected) < 20:

        st.info(
            "This delivery contains relatively few "
            "observations. Interpret the heatmap "
            "as a descriptive visualization."
        )

    st.download_button(
        "Download spatial heatmap data",
        data=grid.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=f"{event_id}_scene_{scene}_heatmap.csv",
        mime="text/csv",
        key="heatmap_csv_" + root.name
    )

    st.download_button(
        "Download match confidence distribution",
        data=confidence_grid.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="confidence_heatmap.csv",
        mime="text/csv",
        key="confidence_heatmap_csv_" + root.name
    )

    # ------------------------------------------------
    # Physical calibration status
    # ------------------------------------------------

    show_3d_heatmap(selected, grid, root)

    st.markdown("### Calibrated pitch heatmap")

    st.warning(
        "Physical pitch-density visualization "
        "requires independently validated bounce "
        "locations and consistent pitch calibration. "
        "Unverified coordinates are not combined "
        "into a physical pitch map."
    )



def get_trajectory_review(root):

    root = Path(root)

    work = Path(__file__).parent.parent

    demo_index = (
        work /
        "phase75_annotated_videos" /
        "website_video_index.json"
    )

    live_dir = root / "trajectory_review"

    live_index = (
        live_dir /
        "annotations" /
        "website_video_index.json"
    )

    # First locate newly uploaded video results.

    if live_index.is_file():

        index = json.loads(
            live_index.read_text()
        )

        if str(root) in index:

            return (
                index[str(root)],
                live_dir / "recovery" / "match_01"
            )

    # Otherwise locate the saved demonstration.

    if demo_index.is_file():

        index = json.loads(
            demo_index.read_text()
        )

        if str(root) in index:

            for number, demo in enumerate(
                CONFIG["demos"].values(), 1
            ):

                if Path(
                    demo["results_directory"]
                ) == root:

                    recovery_dir = (
                        work /
                        "phase74_track_improvement" /
                        f"match_{number:02d}"
                    )

                    return (
                        index[str(root)],
                        recovery_dir
                    )

    return {}, None


# ==========================================================
# PROFESSIONAL ANNOTATED TRAJECTORY PLAYER
# ==========================================================

def show_annotated_trajectory(root, event_id):

    st.markdown("### Annotated trajectory replay")

    index, recovery_dir = get_trajectory_review(root)

    entry = index.get(event_id)

    if not entry:

        st.info(
            "Annotated review is unavailable for this delivery."
        )

        return

    decision = entry["decision"]

    if decision == "Retained original":

        st.success(
            "Original track passed preliminary screening."
        )

    elif decision == "Alternative proposed":

        st.info(
            "An alternative candidate passed screening. "
            "Compare it with the original evidence."
        )

    else:

        st.warning(
            "No accepted replacement trajectory. "
            "Original diagnostic evidence remains available."
        )

    variants = {}

    for label, field in [
        (
            "Screened trajectory candidate",
            "proposed_video"
        ),
        (
            "Original diagnostic evidence",
            "original_video"
        )
    ]:

        filename = entry.get(field)

        if filename and Path(filename).is_file():

            variants[label] = Path(filename)

    if variants:

        choice = st.radio(
            "Trajectory replay version",
            list(variants),
            key=f"replay_{root.name}_{event_id}"
        )

        video = variants[choice]

        st.video(str(video))

        st.download_button(
            "Download annotated replay",
            data=video.read_bytes(),
            file_name=video.name,
            mime="video/mp4",
            key=f"download_replay_{root.name}_{event_id}"
        )

    else:

        st.info("No replay file available.")

    st.caption(
        "Markers are actual detector observations. "
        "Lines represent candidate image-space paths, "
        "not verified physical trajectories."
    )

    if recovery_dir is not None:

        audit = read_table(
            recovery_dir /
            "trajectory_recovery_audit.csv"
        )

        if "event_id" in audit.columns:

            row = audit[
                audit.event_id == event_id
            ]

            if not row.empty:

                a = row.iloc[0]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Original points",
                    int(a["original_points"])
                )

                c2.metric(
                    "Screened points",
                    int(a["proposed_points"])
                )

                c3.metric(
                    "Screening",
                    "Passed"
                    if str(
                        a["proposed_screen_passed"]
                    ).lower() == "true"
                    else "Review"
                )

        with st.expander(
            "Trajectory recovery evidence"
        ):

            show_table(
                recovery_dir /
                "trajectory_recovery_audit.csv",
                event_id
            )

            show_table(
                recovery_dir /
                "proposed_track_points.csv",
                event_id
            )

    st.caption(
        "The original trajectory and pitch measurements "
        "below are baseline analysis results. "
        "Alternative tracks have not replaced their "
        "physical measurements."
    )




# ALL WICKET TRAJECTORIES DASHBOARD

def show_all_trajectories(root, events):

    import altair as alt

    st.subheader("Complete wicket trajectory analysis")

    st.caption(
        "Explore all detected wicket deliveries in one place. "
        "Each chart uses its own image coordinates. "
        "These are candidate trajectories, not calibrated 3D paths."
    )

    if events.empty or "event_id" not in events.columns:

        st.info("No wicket candidates available.")
        return

    index, recovery_dir = get_trajectory_review(root)

    baseline = read_table(
        root / "phase57_tracking/fresh_track_points.csv"
    )

    screened = pd.DataFrame()

    audit = pd.DataFrame()

    if recovery_dir is not None:

        screened = read_table(
            recovery_dir / "proposed_track_points.csv"
        )

        audit = read_table(
            recovery_dir / "trajectory_recovery_audit.csv"
        )

    # ------------------------------------------------------
    # Match and innings filtering
    # ------------------------------------------------------

    filtered = events.copy()

    innings_options = ["All innings"]

    if "innings" in events.columns:

        innings_options += [
            str(v)
            for v in sorted(
                events.innings.dropna().unique()
            )
        ]

    innings = st.selectbox(
        "Filter by innings",
        innings_options,
        key="gallery_innings_" + root.name
    )

    if innings != "All innings":

        filtered = filtered[
            filtered.innings.astype(str) == innings
        ]

    event_ids = filtered.event_id.tolist()

    # ------------------------------------------------------
    # Choose screened or original observations
    # ------------------------------------------------------

    options = ["Original diagnostic observations"]

    if recovery_dir is not None:

        options.insert(
            0,
            "Screened trajectory candidates"
        )

    bowling_index, bowling_path = get_bowling_review(root)

    if bowling_path is not None:
        options.insert(0, bowling_label(bowling_path))

    version = st.radio(
        "Trajectory version",
        options,
        horizontal=True,
        key="gallery_version_" + root.name
    )

    use_bowling = version == bowling_label(bowling_path)

    use_screened = (
        version != "Original diagnostic observations"
    )

    if use_bowling:

        points = read_table(bowling_path)

        st.caption(
            "Frame-bounded bowling candidates; "
            "withheld events are not replaced "
            "by older paths."
        )

    else:

        points = screened if use_screened else baseline

    if "event_id" in points.columns:

        points = points[
            points.event_id.isin(event_ids)
        ].copy()

    else:

        points = pd.DataFrame()

    # ------------------------------------------------------
    # Calculate statistics from actual saved results
    # ------------------------------------------------------

    available = (
        points.event_id.nunique()
        if not points.empty
        else 0
    )

    total = len(event_ids)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Wicket candidates",
        total
    )

    c2.metric(
        "Tracks available",
        available
    )

    c3.metric(
        "Ball observations",
        len(points)
    )

    c4.metric(
        "Without selected track",
        total - available
    )

    if not use_screened:

        st.warning(
            "Original observations are diagnostic evidence. "
            "Connected paths are withheld in this view."
        )

    if not audit.empty and "event_id" in audit.columns:

        match_audit = audit[
            audit.event_id.isin(event_ids)
        ]

        if "decision" in match_audit.columns:

            st.subheader("Previous automated trajectory screening summary")

            decisions = (
                match_audit.decision.value_counts()
                .rename_axis("decision")
                .reset_index(name="deliveries")
            )

            chart = alt.Chart(decisions).mark_bar(
                color="#34d399",
                cornerRadiusEnd=5
            ).encode(
                x=alt.X(
                    "deliveries:Q",
                    title="Deliveries"
                ),
                y=alt.Y(
                    "decision:N",
                    title=None,
                    sort="-x"
                ),
                tooltip=[
                    "decision:N",
                    "deliveries:Q"
                ]
            ).properties(height=140)

            st.altair_chart(
                chart,
                width="stretch"
            )

    # ------------------------------------------------------
    # Prepare all wicket trajectories
    # ------------------------------------------------------

    st.subheader("All wicket trajectories")

    st.caption(
        "Every wicket candidate is represented, including "
        "deliveries for which tracking remains unresolved."
    )

    columns = st.columns(2)

    for number, event in enumerate(
        filtered.itertuples(index=False)
    ):

        eid = event.event_id

        with columns[number % 2]:

            with st.container(border=True):

                st.markdown(f"#### {eid}")

                before = getattr(
                    event,
                    "score_before",
                    "N/A"
                )

                after = getattr(
                    event,
                    "score_after",
                    "N/A"
                )

                st.caption(
                    f"Score: {before} to {after}"
                )

                if points.empty:

                    p = pd.DataFrame()

                else:

                    p = points[
                        points.event_id == eid
                    ].copy()

                if p.empty:

                    if use_bowling:

                        entry = bowling_index.get(eid, {})

                        st.warning(
                            entry.get(
                                "status",
                                "No bowling-phase candidate"
                            )
                        )

                        st.caption(
                            entry.get("review_reason", "")
                        )

                    else:

                        st.warning(
                            "No selected trajectory available."
                        )

                    continue

                required = {
                    "x",
                    "y",
                    "timestamp",
                    "frame_index",
                    "confidence",
                    "scene_id"
                }

                if not required.issubset(p.columns):

                    st.info(
                        "Required coordinates unavailable."
                    )

                    continue


                p = p.sort_values("frame_index").copy()

                # GALLERY AUTO FIT

                xmin = float(p.x.min())
                xmax = float(p.x.max())

                ymin = float(p.y.min())
                ymax = float(p.y.max())

                xpad = max(
                    3.0,
                    (xmax - xmin) * 0.15
                )

                ypad = max(
                    3.0,
                    (ymax - ymin) * 0.15
                )

                x_domain = [
                    xmin - xpad,
                    xmax + xpad
                ]

                y_domain = [
                    ymin - ypad,
                    ymax + ypad
                ]


                # Do not connect observations across
                # camera cuts or long detection gaps.

                p["segment"] = (
                    p.scene_id.ne(p.scene_id.shift())
                    |
                    p.timestamp.diff().gt(0.20001)
                    |
                    p.timestamp.diff().le(0)
                ).cumsum().astype(str)

                st.caption(
                    f"{len(p)} observations | "
                    f"Mean confidence: "
                    f"{p.confidence.mean():.1%}"
                )

                base = alt.Chart(p).encode(

                    x=alt.X(
                        "x:Q",
                        title="Image X (px)",
                        scale=alt.Scale(zero=False, nice=False, domain=x_domain)
                    ),

                    y=alt.Y(
                        "y:Q",
                        title="Image Y (px)",
                        scale=alt.Scale(
                            zero=False,
                            reverse=True,
                            nice=False,
                            domain=y_domain
                        )
                    )
                )

                dots = base.mark_circle(
                    size=65,
                    color="#34d399" if use_screened else "#fbbf24",
                    opacity=0.95
                ).encode(
                    tooltip=[
                        "frame_index:Q",
                        alt.Tooltip(
                            "timestamp:Q",
                            format=".3f"
                        ),
                        alt.Tooltip(
                            "confidence:Q",
                            format=".3f"
                        ),
                        "x:Q",
                        "y:Q"
                    ]
                )

                layers = [dots]

                if use_screened:

                    lines = base.mark_line(
                        color="#34d399",
                        strokeWidth=2.5,
                        strokeDash=[5, 3]
                    ).encode(
                        detail="segment:N",
                        order="frame_index:Q"
                    )

                    layers.insert(0, lines)

                chart = alt.layer(
                    *layers
                ).properties(
                    height=250
                )

                st.altair_chart(
                    chart,
                    width="stretch"
                )

                entry = index.get(eid, {})

                decision = entry.get(
                    "decision",
                    "Review required"
                )

                if use_bowling:

                    entry = bowling_index.get(eid, {})

                    st.caption(
                        entry.get("status", "Review required")
                    )

                    st.caption(
                        entry.get("review_reason", "")
                    )

                else:

                    st.caption(decision)

    # ------------------------------------------------------
    # Combined track export
    # ------------------------------------------------------

    st.subheader("Complete trajectory report")

    if not points.empty:

        st.download_button(
            "Download all selected trajectory coordinates",
            data=points.to_csv(index=False).encode("utf-8"),
            file_name=(
                bowling_path.name
                if use_bowling else
                "all_screened_trajectories.csv"
                if use_screened
                else "all_original_observations.csv"
            ),
            mime="text/csv",
            key="gallery_points_" + root.name
        )

    if not audit.empty:

        match_audit = audit[
            audit.event_id.isin(event_ids)
        ]

        st.dataframe(
            match_audit,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download combined trajectory screening report",
            data=match_audit.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="combined_screening_report.csv",
            mime="text/csv",
            key="gallery_audit_" + root.name
        )

    # ------------------------------------------------------
    # Pitch geometry remains separate from raw tracks
    # ------------------------------------------------------

    st.subheader("Match-level pitch geometry evidence")

    geometry = read_table(
        root /
        "delivery_analysis" /
        "quality_review" /
        "geometry_estimates.csv"
    )

    if (
        not geometry.empty
        and "event_id" in geometry.columns
    ):

        geometry = geometry[
            geometry.event_id.isin(event_ids)
        ]

        st.dataframe(
            geometry,
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "No conditional geometry results available."
        )

    st.caption(
        "Pitch estimates belong to the original baseline "
        "tracks and require physical validation. "
        "Uncalibrated tracks are not merged into a "
        "physical pitch map."
    )


st.sidebar.title("🏏 CricketVision AI")

deployment_mode = os.environ.get(
    "CRICKETVISION_MODE", "demo"
)

modes = []

if CONFIG.get("demos"):
    modes.append("View saved analysis")

if deployment_mode == "full":
    modes.append("Analyze new video")

if not modes:

    st.info(
        "Saved demonstration assets are not installed. "
        "Use full analysis mode after installing "
        "the required trained models and dependencies."
    )

    st.stop()



def cv_history_root(result, jobs):

    if not isinstance(result, dict):
        return None

    try:

        root = Path(
            result["results_directory"]
        ).resolve()

        relative = root.relative_to(
            Path(jobs).resolve()
        )

        if len(relative.parts) < 2:
            return None

        if not root.is_dir():
            return None

        return root

    except (
        KeyError,
        ValueError,
        TypeError,
        OSError
    ):

        return None


def cv_remember_result(state, result, jobs):

    import copy

    root = cv_history_root(result, jobs)

    if root is None:
        return

    history = dict(
        state.get("cv_personal_history", {})
    )

    history[str(root)] = copy.deepcopy(result)

    state["cv_personal_history"] = history


def cv_available_history(state, jobs):

    available = {}

    for key, result in state.get(
        "cv_personal_history", {}
    ).items():

        root = cv_history_root(result, jobs)

        if root is not None and str(root) == key:

            available[key] = result

    return available


def cv_build_highlight_archive(
    state,
    selected,
    jobs,
    max_bytes=64 * 1024**2
):

    import io
    import json
    import zipfile

    history = cv_available_history(
        state, jobs
    )

    if selected not in history:

        raise PermissionError(
            "Analysis is not available in this session."
        )

    result = history[selected]

    root = cv_history_root(
        result, jobs
    )

    reports = {
        "wicket_candidates.csv",
        "delivery_analysis.csv",
        "bounce_candidates.csv",
        "context_clip_summary.csv",
        "fresh_track_points.csv",
        "fresh_tracking_summary.csv",
        "association_audit.csv",
        "geometry_estimates.csv",
        "automatic_phase_candidates.csv",
        "automatic_phase_audit.csv",
        "refined.csv",
        "extracted.csv"
    }

    media_folders = {
        "delivery_analysis",
        "trajectory_review",
        "phase57_tracking",
        "delivery_clips",
        "context_clips",
        "extracted_clips",
        "clips"
    }

    excluded = {
        "input_normalization",
        "input_cache",
        "raw_input"
    }

    selected_files = []

    total_bytes = 0

    for path in sorted(root.rglob("*")):

        if not path.is_file():
            continue

        if path.is_symlink():
            continue

        resolved = path.resolve()

        if not resolved.is_relative_to(root):
            continue

        if resolved != path:
            continue

        relative = path.relative_to(root)

        folders = {
            part.lower()
            for part in relative.parts[:-1]
        }

        if folders & excluded:
            continue

        is_media = (
            path.suffix.lower() in {
                ".mp4",
                ".png",
                ".jpg",
                ".jpeg"
            }
            and bool(
                folders & media_folders
            )
        )

        is_report = path.name in reports

        # Include only approved supplementary
        # geometry evidence, never raw input.
        is_metric_evidence = (
            len(relative.parts) == 2
            and relative.parts[0] == "conditional_pitch_geometry"
            and (
                path.name in {
                    "conditional_bounce_positions.csv",
                    "adaptive_geometry_report.json",
                    "adaptive_pitch_map.png",
                    "heatmap_validation.json"
                }
                or path.name.endswith("_calibration.jpg")
            )
        )

        if not (
            is_media or is_report or is_metric_evidence
        ):
            continue

        total_bytes += path.stat().st_size

        if total_bytes > max_bytes:

            raise ValueError(
                "Combined archive exceeds the "
                "64 MB export limit. Download "
                "individual highlights instead."
            )

        selected_files.append(
            (path, relative)
        )

    summary_keys = [
        "input_video",
        "status",
        "processing_seconds",
        "wicket_candidates",
        "localized_deliveries",
        "extracted_delivery_clips",
        "tracked_deliveries",
        "ball_observations",
        "bounce_candidates",
        "context_clips"
    ]

    summary = {
        key: result[key]
        for key in summary_keys
        if key in result
    }

    summary["conditional_metric_bounce_positions"] = (
        cv_metric_bounce_count(root)
    )

    for key in [
        "conditional_measurements",
        "verified_physical_measurements",
        "metric_geometry_status",
        "calibrated_line_length"
    ]:

        if key in result:
            summary[key] = result[key]

    summary["verification_notice"] = (
        "Candidate results require visual verification."
    )

    output = io.BytesIO()

    with zipfile.ZipFile(
        output,
        "w",
        compression=zipfile.ZIP_STORED
    ) as archive:

        archive.writestr(
            "analysis_summary.json",
            json.dumps(
                summary,
                indent=2,
                default=str
            )
        )

        archive.writestr(
            "README.txt",
            "CricketVision AI Analysis Export\n"
            "Open the included video files to view highlights.\n"
            "CSV files contain candidate analysis results.\n"
            "Metric bounce estimates, when available, "
            "are included in conditional_pitch_geometry.\n"
            "Visual verification remains necessary.\n"
        )

        for path, relative in selected_files:

            archive.write(
                path,
                arcname=relative.as_posix()
            )

    return output.getvalue()




cv_remember_result(
    st.session_state,
    st.session_state.get("new_result"),
    JOBS
)

if deployment_mode == "full":

    modes.append("My saved analyses")



def cv_hosted_video_check(video):

    import json
    import math
    import subprocess
    import shutil

    video = Path(video)

    if video.stat().st_size > 256 * 1024**2:

        return (
            "This hosted environment currently "
            "supports uploads up to 256 MB. "
            "Use the local application for larger videos."
        )

    free_bytes = shutil.disk_usage(video.parent).free

    required = (
        2 * 1024**3
        + 4 * video.stat().st_size
    )

    if free_bytes < required:

        return (
            "Insufficient server storage. "
            "Please contact the administrator."
        )

    try:

        probe = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height,duration:format=duration",
                "-of", "json",
                str(video)
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True
        )

        metadata = json.loads(probe.stdout)

        stream = metadata["streams"][0]

        durations = []

        for value in [
            stream.get("duration"),
            metadata.get("format", {}).get("duration")
        ]:

            try:

                duration = float(value)

                if (
                    math.isfinite(duration)
                    and duration > 0
                ):

                    durations.append(duration)

            except (TypeError, ValueError):

                continue

        if not durations:

            return "Video duration could not be established."

        if max(durations) > 1800.5:

            return (
                "Hosted analysis currently supports "
                "videos up to 30 minutes. "
                "Use a shorter clip or the local application."
            )

        width = int(stream["width"])
        height = int(stream["height"])

        if width * height > 1920 * 1080:

            return (
                "Hosted processing currently supports "
                "video resolutions up to approximately 1080p."
            )

    except Exception:

        return (
            "Video metadata could not be validated. "
            "Please choose a readable video."
        )

    return None


def cv_run_backend(
    command,
    env,
    logfile,
    live_log,
    timeout_seconds=None
):

    import os
    import signal
    import threading
    import subprocess

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        start_new_session=True
    )

    timed_out = threading.Event()

    last_stage = "Starting analysis"

    def terminate_group():

        if process.poll() is None:

            try:

                os.killpg(
                    process.pid,
                    signal.SIGKILL
                )

            except ProcessLookupError:

                pass

    def on_timeout():

        if process.poll() is None:

            timed_out.set()

            terminate_group()

    timer = None

    if timeout_seconds is not None:

        timer = threading.Timer(
            timeout_seconds,
            on_timeout
        )

        timer.daemon = True
        timer.start()

    try:

        for line in process.stdout:

            logfile.write(line)
            logfile.flush()

            message = line.strip()

            if message.startswith("STAGE"):

                last_stage = message

                live_log.text(message)

            elif message.startswith((
                "Processing:",
                "Potential wickets:"
            )):

                live_log.text(message)

        exit_code = process.wait()

    finally:

        if timer is not None:

            timer.cancel()

        if process.poll() is None:

            terminate_group()
            process.wait()

        if process.stdout is not None:

            process.stdout.close()

    if timed_out.is_set():

        return (
            124,
            "Hosted analysis time limit reached"
        )

    return exit_code, last_stage


mode = st.sidebar.radio(
    "Analysis mode",
    modes
)

if deployment_mode != "full":

    st.sidebar.caption(
        "Saved-analysis demonstration mode. "
        "New video analysis is disabled."
    )

st.sidebar.markdown("---")

st.sidebar.caption(
    "Academic computer vision research project"
)

st.sidebar.caption(
    "Candidate results require visual verification."
)


# ----------------------------------------------------------
# Saved demonstration mode
# ----------------------------------------------------------

if mode == "View saved analysis":

    selected = st.sidebar.selectbox(
        "Select demonstration video",
        list(CONFIG["demos"])
    )

    result = CONFIG["demos"][selected]


# ----------------------------------------------------------
# New video analysis mode
# ----------------------------------------------------------


elif mode == "My saved analyses":

    st.subheader("My saved analyses")

    st.caption(
        "Revisit previous analyses from this session. "
        "Download highlights to retain them after "
        "closing the website."
    )

    history = cv_available_history(
        st.session_state,
        JOBS
    )

    if not history:

        st.info(
            "No saved analyses in this session. "
            "Analyze a cricket video to get started."
        )

        st.stop()

    choices = list(reversed(list(history)))

    selected = st.selectbox(
        "Select a previous analysis",
        choices,
        format_func=lambda key: (
            str(history[key].get(
                "input_video", "Cricket video"
            ))
            + " | "
            + str(history[key].get(
                "status", "Analysis"
            ))
            + " | "
            + Path(key).parent.name[:8]
        ),
        key="cv_history_selection"
    )

    result = history[selected]

else:

    st.subheader("Upload cricket footage")


    # Hosted analysis authorization.

    hosted = (
        os.environ.get("CV_HOSTED_MODE") == "1"
    )

    if hosted and not st.session_state.get(
        "cv_cloud_analysis_authorized", False
    ):

        st.info(
            "Explore CricketVision AI freely. "
            "Video processing currently requires "
            "authorized access."
        )

        if not st.session_state.get(
            "cv_cloud_analysis_configured", False
        ):

            st.warning(
                "Hosted analysis is currently unavailable. "
                "Contact the project administrator."
            )

            st.stop()

        with st.form("cv_hosted_upload_unlock"):

            supplied_code = st.text_input(
                "Analysis access code",
                type="password"
            )

            unlock = st.form_submit_button(
                "Unlock video analysis"
            )

        if unlock:

            import hmac
            import hashlib

            expected = str(
                st.secrets.get(
                    "CV_ANALYSIS_ACCESS_CODE", ""
                )
            ).strip()

            if (
                len(expected) >= 16
                and hmac.compare_digest(
                    supplied_code.encode("utf-8"),
                    expected.encode("utf-8")
                )
            ):

                st.session_state[
                    "cv_analysis_authorization"
                ] = hashlib.sha256(
                    expected.encode("utf-8")
                ).hexdigest()

                st.rerun()

            else:

                st.error(
                    "Incorrect analysis access code."
                )

        st.stop()


    upload = st.file_uploader(
        "Choose a cricket video",
        type=["mp4", "mov", "avi", "mkv"],
        max_upload_size=(
            256 if hosted else 1024
        )
    )




    if hosted:

        st.caption(
            "Online analysis: maximum 256 MB and 30 minutes. "
            "Use the full local application for longer videos."
        )

    else:

        st.caption(
            "Maximum upload size: 1024 MB. "
            "Use footage with a readable scoreboard."
        )





    processing_profile = st.selectbox(
        "Processing mode",
        [
            "Standard OCR",
            "Fast CPU OCR (experimental)"
        ],
        index=1 if hosted else 0,
        key="cv_processing_profile"
    )


    if processing_profile == "Fast CPU OCR (experimental)":

        st.caption(
            "Optimized for faster scoreboard recognition. "
            "Recognition accuracy may vary."
        )

    else:

        st.caption(
            "Original OCR configuration. "
            "GPU processing is recommended."
        )



    st.info(
        "Processing time varies with video length "
        "and computing resources. "
        "Use footage you have permission to process."
    )


    if st.button(
        "Analyze Video",
        type="primary",
        disabled=upload is None
    ):

        st.session_state.pop(
            "new_result", None
        )

        lock = (
            JOBS / ".analysis.lock"
        ).open("a")

        acquired = False
        last_backend_stage = "Starting analysis"
        job_reference = "Not created"

        try:

            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

            acquired = True

            job = JOBS / uuid.uuid4().hex
            job.mkdir()
            job_reference = job.name

            filename = (
                "input"
                + Path(upload.name).suffix.lower()
            )

            video = job / filename

            with video.open("wb") as f:

                f.write(upload.getbuffer())

            if hosted:
                rejection = cv_hosted_video_check(video)
                if rejection:
                    import shutil
                    shutil.rmtree(job)
                    st.warning(rejection)
                    st.stop()


            progress = st.status(
                "Starting AI analysis...",
                expanded=True
            )

            live_log = progress.empty()

            command = [
                CONFIG["backend_python"],
                "-u",
                CONFIG["backend_script"],
                str(video),
                CONFIG["base"],
                str(job)
            ]

            env = os.environ.copy()

            env["CV_OCR_PROFILE"] = (
                "fast"
                if processing_profile == "Fast CPU OCR (experimental)"
                else "standard"
            )
            env["NUMEXPR_MAX_THREADS"] = "2"
            env["NUMEXPR_NUM_THREADS"] = "2"
            if env["CV_OCR_PROFILE"] == "fast":
                env["CUDA_VISIBLE_DEVICES"] = ""
            env["MPLBACKEND"] = "Agg"

            with (job / "run_log.txt").open(
                "w",
                encoding="utf-8"
            ) as logfile:

                exit_code, last_backend_stage = cv_run_backend(
                    command,
                    env,
                    logfile,
                    live_log,
                    timeout_seconds=3600 if hosted else None
                )
                
                if exit_code == 124:
                    st.warning(
                        "The hosted analysis reached its time limit. "
                        "Please use a shorter clip or local processing."
                    )

            if exit_code != 0:

                progress.update(
                    label="Analysis failed",
                    state="error"
                )

                st.error(
                    "CV-012: The analysis process exited "
                    "before completing successfully."
                )

                st.caption(
                    f"Last stage: {last_backend_stage} | "
                    f"Exit code: {exit_code} | "
                    f"Diagnostic reference: {job_reference}"
                )

                if exit_code in (-9, 137):

                    st.warning(
                        "The process may have been terminated "
                        "by the runtime or resource limits. "
                        "The exact cause requires log review."
                    )

                st.info(
                    "Review the server diagnostic log. "
                    "This does not establish a video defect."
                )

            else:

                new_result = json.loads(
                    (
                        job /
                        "application_result.json"
                    ).read_text(encoding="utf-8")
                )

                new_result["input_video"] = upload.name

                # Preserve the backend result even if
                # supplementary replay processing fails.
                st.session_state["new_result"] = new_result



                if new_result.get("status") == "Candidate analysis complete":

                    new_result["trajectory_review_status"] = (
                        run_trajectory_review(
                            new_result,
                            progress
                        )
                    )

                    new_result["automatic_phase_status"] = (
                        run_automatic_phase(
                            new_result,
                            job,
                            video,
                            progress
                        )
                    )

                    progress.write("Evaluating metric pitch geometry")
                    try:
                        new_result["metric_geometry_status"] = (
                            cv_run_metric_geometry(new_result, video, job)
                        )
                    except Exception:
                        new_result["metric_geometry_status"] = (
                            "Metric geometry unavailable; original analysis preserved"
                        )

                st.session_state[
                    "new_result"
                ] = new_result

                progress.update(
                    label=new_result["status"],
                    state=(
                        "error"
                        if new_result.get("status") in (
                            "Invalid or incomplete video",
                            "Unsupported or uncertain score format",
                            "Incomplete OCR scan"
                        )
                        else "complete"
                    ),
                    expanded=False
                )

        except BlockingIOError:

            st.warning(
                "Another analysis is running."
            )

        except Exception as error:

            preserved_result = st.session_state.get(
                "new_result"
            )

            if preserved_result is not None:

                st.warning(
                    "Supplementary processing encountered "
                    "an error. Available backend results "
                    "have been preserved."
                )

            else:

                st.error(
                    "CV-012: Analysis could not be completed."
                )

            st.caption(
                f"Error category: {type(error).__name__} | "
                f"Last stage: {last_backend_stage} | "
                f"Diagnostic reference: {job_reference}"
            )

        finally:

            if acquired:

                fcntl.flock(
                    lock,
                    fcntl.LOCK_UN
                )

            lock.close()

    result = st.session_state.get(
        "new_result"
    )


if result is None:

    st.stop()


cv_remember_result(
    st.session_state,
    st.session_state.get("new_result"),
    JOBS
)

history = cv_available_history(
    st.session_state,
    JOBS
)

export_root = cv_history_root(
    result, JOBS
)

if (
    export_root is not None
    and str(export_root) in history
):

    export_key = str(export_root)

    with st.expander(
        "Save highlights and analysis",
        expanded=False
    ):

        st.caption(
            "Download your highlights and selected "
            "reports for future access."
        )

        existing = st.session_state.get(
            "cv_prepared_export"
        )

        if (
            existing is not None
            and existing["key"] != export_key
        ):

            st.session_state.pop(
                "cv_prepared_export", None
            )

        if st.button(
            "Prepare highlights archive",
            key="cv_prepare_archive"
        ):

            try:

                payload = cv_build_highlight_archive(
                    st.session_state,
                    export_key,
                    JOBS
                )

                st.session_state[
                    "cv_prepared_export"
                ] = {
                    "key": export_key,
                    "data": payload
                }

            except (
                ValueError,
                OSError,
                PermissionError
            ) as error:

                st.warning(str(error))

        existing = st.session_state.get(
            "cv_prepared_export"
        )

        if (
            existing is not None
            and existing["key"] == export_key
        ):

            st.download_button(
                "Download highlights and reports",
                data=existing["data"],
                file_name="CricketVision_Analysis.zip",
                mime="application/zip",
                key="cv_download_archive"
            )


analysis_status = result.get("status", "")

diagnostic = result.get("diagnostics")

if isinstance(diagnostic, dict):

    diagnostic_code = diagnostic.get("code", "Unavailable")

    st.caption("Analysis diagnostic: " + diagnostic_code)

    if diagnostic.get("severity") == "warning":

        st.warning(diagnostic.get("message", ""))

    else:

        st.write(diagnostic.get("message", ""))

    st.info(diagnostic.get("recommended_action", ""))

    with st.expander("Detailed processing evidence"):

        st.write(
            "Processing stage:",
            diagnostic.get("stage", "Unavailable")
        )

        st.write(
            "Inference device:",
            diagnostic.get("device", "Unavailable")
        )

        st.json(diagnostic.get("evidence", {}))


if analysis_status == "Invalid or incomplete video":

    st.error(
        "The uploaded video contains unreadable frames "
        "or invalid video information. Please select "
        "a complete, undamaged video."
    )

    st.caption(
        "No wicket analysis was performed. "
        "The original input and diagnostic evidence "
        "were preserved."
    )

    st.stop()

elif analysis_status == "Unsupported or uncertain score format":

    st.warning(
        "The scoreboard could not be recognized reliably. "
        "Please use clear cricket broadcast footage "
        "with a supported scoreboard layout."
    )

    st.info(
        "No wicket count could be established. "
        "An unavailable count does not mean zero wickets."
    )

    st.caption(
        "Processed scoreboard samples: "
        + str(result.get("processed_samples", "Unavailable"))
    )

    st.stop()

elif analysis_status == "Incomplete OCR scan":

    st.warning(
        "The scoreboard scan did not finish. "
        "No reliable wicket count is available."
    )

    st.stop()

elif analysis_status == "No supported wicket candidates":

    st.info(
        "No sufficiently supported wicket candidates "
        "were found in this video."
    )

    st.caption(
        "This does not prove that no dismissals occurred."
    )

    st.stop()

elif analysis_status == "Wicket candidates found; localization unavailable":

    st.warning(
        "Wicket candidates were detected, but their "
        "deliveries could not be localized reliably. "
        "Trajectory results are unavailable."
    )



# ----------------------------------------------------------
# Results dashboard
# ----------------------------------------------------------

root = Path(result["results_directory"])

result = dict(result)
result["conditional_metric_bounce_positions"] = (
    cv_metric_bounce_count(root)
)

analysis = root / "delivery_analysis"

tracks = root / "phase57_tracking"

quality = analysis / "quality_review"

st.subheader(result["input_video"])


if result.get("automatic_phase_status"):
    st.info(result["automatic_phase_status"])

if result.get("trajectory_review_status"):

    review_status = result["trajectory_review_status"]

    if review_status == "Trajectory review completed":

        st.success(review_status)

    else:

        st.warning(review_status)



st.write(
    "Analysis status:",
    result["status"]
)

st.warning(
    "Wickets, trajectories and bounces are "
    "automatically generated candidates. "
    "Physical estimates are conditional "
    "and require validation."
)

metrics = [
    ("Wicket candidates", "wicket_candidates"),
    ("Tracked deliveries", "tracked_deliveries"),
    ("Context videos", "context_clips"),
    ("Ball observations", "ball_observations"),
    ("Bounce candidates", "bounce_candidates"),
    ("Compatible tracks", "score_compatible_tracks"),
    ("Association conflicts", "score_association_conflicts"),
    ("Mapped bounce candidates", "conditional_metric_bounce_positions")
]

for start in [0, 4]:

    columns = st.columns(4)

    for col, (label, key) in zip(
        columns,
        metrics[start:start+4]
    ):

        value = result.get(key)

        col.metric(
            label,
            value if value is not None else "N/A"
        )


overview, delivery, all_tracks, measurements, heatmaps, reports = st.tabs([
    "Match overview",
    "Delivery analysis",
    "All Wicket Trajectories",
    "Pitch geometry",
    "Heatmap Analytics",
    "Reports"
])

events = read_table(
    root / "wicket_candidates.csv"
)


# ----------------------------------------------------------
# TAB 1 - MATCH OVERVIEW
# ----------------------------------------------------------

with overview:

    st.subheader("Automatic wicket candidates")

    show_table(
        root / "wicket_candidates.csv"
    )

    st.subheader("Tracking summary")

    show_table(
        tracks / "fresh_tracking_summary.csv"
    )


# ----------------------------------------------------------
# TAB 2 - INDIVIDUAL DELIVERY ANALYSIS
# ----------------------------------------------------------

with delivery:

    if (
        not events.empty
        and "event_id" in events.columns
    ):

        eid = st.selectbox(
            "Select wicket candidate",
            events.event_id.tolist(),
            key="delivery_" + root.name
        )

        show_table(
            root / "wicket_candidates.csv",
            eid
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### Wicket context video")

            clip = (
                analysis /
                "context_clips" /
                f"{eid}_context.mp4"
            )

            if clip.exists():

                st.video(str(clip))

            else:

                st.info("Video unavailable.")

        with right:

            st.markdown("### Original candidate trajectory")

            plots = sorted(
                tracks.glob(
                    f"{eid}*trajectory*.png"
                )
            )

            if plots:

                show_image(plots[0])

            else:

                st.info("Trajectory unavailable.")



        show_bowling_replay(root, eid)

        show_conditional_pitch(root, eid)

        st.markdown(
            "### Earlier screening evidence (comparison)"
        )

        show_annotated_trajectory(
            root,
            eid
        )

        st.markdown("### Original interactive trajectory")

        show_interactive_trajectory(
            tracks,
            quality,
            eid
        )

        st.markdown("### Tracking evidence")

        show_image(
            tracks / f"{eid}_fresh_review.jpg"
        )

        st.markdown("### Delivery measurements")

        show_table(
            analysis / "delivery_analysis.csv",
            eid
        )

        st.markdown("### Association validation")

        show_table(
            quality / "association_audit.csv",
            eid
        )

    else:

        st.info(
            "No wicket candidates available."
        )


# ----------------------------------------------------------
# TAB 3 - PITCH GEOMETRY
# ----------------------------------------------------------


with all_tracks:

    cv_show_trajectory_quality(root)

    show_all_trajectories(
        root,
        events
    )


with measurements:

    cv_show_pitch_intelligence(root)

    show_conditional_pitch(root)

    st.divider()

    st.caption(
        "The following estimates are earlier baseline "
        "diagnostics, not corrected physical measurements."
    )

    st.subheader(
        "Perspective-based pitch analysis"
    )

    st.caption(
        "Distances assume the far end is the "
        "batting end and the detected point "
        "represents ground contact."
    )

    show_table(
        quality / "geometry_estimates.csv"
    )

    images = sorted(
        (
            quality / "geometry_images"
        ).glob("*.jpg")
    )

    for image in images:

        st.image(
            str(image),
            caption=image.stem
        )

    if not images:

        st.info(
            "Reliable calibration unavailable "
            "for this footage."
        )

    st.write(
        "Verified physical measurements:",
        result.get(
            "verified_physical_measurements",
            "Not established"
        )
    )


# ----------------------------------------------------------
# TAB 4 - DOWNLOADABLE REPORTS
# ----------------------------------------------------------

with heatmaps:
    cv_show_metric_heatmap(root, result)

    show_heatmap_analytics(root, events)

    st.divider()

    show_conditional_pitch(root)


with reports:

    st.subheader("Download reports")

    pitch_audit, pitch_folder = get_pitch_mapping(root)

    if not pitch_audit.empty:

        st.download_button(
            "Download pitch calibration audit",
            pitch_audit.to_csv(index=False).encode("utf-8"),
            file_name="pitch_mapping_audit.csv",
            mime="text/csv",
            key="pitch_audit_" + root.name
        )

        if pitch_audit.distance_if_contact_m.notna().any():

            sensitivity = (
                pitch_folder / "projection_sensitivity.csv"
            )

            if sensitivity.is_file():

                st.download_button(
                    "Download projection sensitivity experiment",
                    sensitivity.read_bytes(),
                    file_name="projection_sensitivity.csv",
                    mime="text/csv",
                    key="pitch_sensitivity_" + root.name
                )

            image = (
                pitch_folder /
                "match_02_I1_W02_conditional_pitch.png"
            )

            if image.is_file():

                st.download_button(
                    "Download conditional pitch map",
                    image.read_bytes(),
                    file_name=image.name,
                    mime="image/png",
                    key="conditional_pitch_" + root.name
                )

    bowling_index, bowling_path = get_bowling_review(root)

    if bowling_path is not None:

        st.download_button(
            "Download bowling-phase candidate coordinates",
            bowling_path.read_bytes(),
            file_name=bowling_path.name,
            mime="text/csv",
            key="report_bowling_" + root.name
        )

        audit_path = (
            bowling_path.parent / "automatic_phase_audit.csv"
            if bowling_label(bowling_path) == AUTO_LABEL else
            bowling_path.parent.parent / "bowling_phase_audit.csv"
        )

        if audit_path.is_file():

            a = read_table(audit_path)

            name = next(
                (
                    k for k, v in CONFIG["demos"].items()
                    if v["results_directory"] == str(root)
                ),
                None
            )

            if "match" in a.columns:
                a = a[a["match"] == name]

            st.download_button(
                "Download bowling-phase review audit",
                a.to_csv(index=False).encode("utf-8"),
                file_name=audit_path.name,
                mime="text/csv",
                key="report_bowling_audit_" + root.name
            )


    review_index, recovery_path = get_trajectory_review(root)

    if recovery_path is not None:

        for label, filename in [
            (
                "Download trajectory recovery audit",
                "trajectory_recovery_audit.csv"
            ),
            (
                "Download screened ball observations",
                "proposed_track_points.csv"
            )
        ]:

            report_path = recovery_path / filename

            if report_path.is_file():

                st.download_button(
                    label,
                    data=report_path.read_bytes(),
                    file_name=filename,
                    mime="text/csv",
                    key=f"review_report_{filename}"
                )



    st.download_button(
        "Download summary JSON",
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        file_name="analysis_summary.json",
        mime="application/json"
    )

    files = [
        (
            "Wicket candidates",
            root / "wicket_candidates.csv"
        ),
        (
            "Ball observations",
            tracks / "fresh_track_points.csv"
        ),
        (
            "Delivery analysis",
            analysis / "delivery_analysis.csv"
        ),
        (
            "Association audit",
            quality / "association_audit.csv"
        ),
        (
            "Original geometry estimates",
            quality / "geometry_estimates.csv"
        ),
        (
            "Conditional metric bounce coordinates",
            root / "conditional_pitch_geometry" /
            "conditional_bounce_positions.csv"
        )
    ]

    for label, path in files:

        if path.exists():

            st.download_button(
                "Download " + label,
                path.read_bytes(),
                file_name=path.name,
                mime="text/csv"
            )


st.divider()

st.caption(
    "CricketVision AI | Academic research prototype"
)
