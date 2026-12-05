
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from urllib.request import build_opener, ProxyHandler
from urllib.error import HTTPError
from io import BytesIO

from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

import numpy as np
import threading
import zipfile
import math
import json
import csv
import io
import re

app = FastAPI(title="CricketVision Report Center")

lock = threading.Lock()

opener = build_opener(ProxyHandler({}))


def get_json(url):

    import os

    url = url.replace(
        "http://127.0.0.1:8000",
        "http://127.0.0.1:" +
        os.environ.get("CV_API_PORT", "8000")
    ).replace(
        "http://127.0.0.1:8001",
        "http://127.0.0.1:" +
        os.environ.get("CV_PITCH_PORT", "8001")
    )


    with opener.open(url, timeout=30) as response:

        return json.loads(response.read())


def resolve(key, sha):

    if not re.fullmatch(r"[a-f0-9]{64}", sha):

        raise HTTPException(400, "Invalid source checksum")

    if key == "saved":

        endpoint = "/api/results"

    elif re.fullmatch(r"[a-f0-9]{32}", key):

        endpoint = f"/api/jobs/{key}/results"

    else:

        raise HTTPException(400, "Invalid analysis ID")

    try:

        data = get_json(
            "http://127.0.0.1:8000" + endpoint
        )

    except HTTPError as error:

        raise HTTPException(
            error.code, "Analysis unavailable"
        )

    if data["source"]["sha256"] != sha:

        raise HTTPException(
            409, "Analysis checksum mismatch"
        )

    try:

        pitch = get_json(
            f"http://127.0.0.1:8001"
            f"/analytics/pitch/{key}?sha256={sha}"
        )

        if pitch.get("source_sha256") != sha:

            raise ValueError("Pitch source mismatch")

    except Exception:

        pitch = {
            "status": "unavailable",
            "positions": [],
            "reason": "Pitch calibration unavailable"
        }

    return data, pitch


def safe_cell(value):

    if isinstance(value, (dict, list)):

        value = json.dumps(value)

    if isinstance(value, str):

        if re.match(r"^\s*[=+\-@]", value):

            return "'" + value

    return value


def image_bounce_samples(data):
    """One uniquely selected, observed candidate per delivery; never physical geometry."""
    width, height = data["source"]["width"], data["source"]["height"]
    def finite(v):
        return type(v) in (int, float) and math.isfinite(v)
    if not (finite(width) and finite(height) and width > 0 and height > 0):
        return []
    from collections import Counter
    counts = Counter(e["event_id"] for e in data["events"])
    samples = []
    for event in data["events"]:
        eid = event["event_id"]
        advanced = event.get("advanced") or {}
        frame = advanced.get("top_provisional_bounce_frame")
        if counts[eid] != 1 or not finite(frame) or frame < 0 or int(frame) != frame:
            continue
        candidates = [p for p in advanced.get("provisional_bounces") or [] if p.get("candidate_frame") == frame]
        observed = [p for p in advanced.get("trajectory") or [] if p.get("frame") == frame]
        if len(candidates) != 1 or len(observed) != 1:
            continue
        x, y = candidates[0].get("x"), candidates[0].get("y")
        px, py = observed[0].get("x"), observed[0].get("y")
        if not all(finite(v) for v in (x,y,px,py)) or not (0 <= x < width and 0 <= y < height) or math.hypot(x-px,y-py)>2:
            continue
        samples.append((eid, int(frame), x, y, math.floor(x/width*16), math.floor(y/height*9)))
    return samples


def image_bounce_bins(data):
    from collections import Counter
    counts = Counter((p[4],p[5]) for p in image_bounce_samples(data))
    return [(col,row,count) for (col,row),count in sorted(counts.items(),key=lambda item:item[0][1]*16+item[0][0])]


def make_tables(data, pitch):

    trajectory = []
    bounces = []
    deliveries = []
    positions = []

    for event in data["events"]:

        eid = event["event_id"]

        advanced = event.get("advanced") or {}

        loc = event.get("localization") or {}

        points = advanced.get("trajectory") or []

        for p in points:

            trajectory.append([
                eid, p.get("frame"), p.get("time"),
                p.get("x"), p.get("y"),
                p.get("confidence"), p.get("origin"),
                "source_image_pixels"
            ])

        for category, field in [
            ("provisional", "provisional_bounces"),
            ("rejected", "rejected_bounces")
        ]:

            for p in advanced.get(field) or []:

                bounces.append([
                    eid, category,
                    p.get("candidate_frame"),
                    p.get("timestamp"),
                    p.get("x"), p.get("y"),
                    p.get("score"),
                    p.get("mean_confidence"),
                    p.get("physical_contact_verified", False),
                    "source_image_pixels",
                    p.get("rejection_reasons", [])
                ])

        deliveries.append([
            eid,
            loc.get("start_seconds"),
            loc.get("end_seconds"),
            advanced.get("observations"),
            len(points),
            advanced.get("status")
        ])

    for p in pitch.get("positions") or []:

        positions.append([
            p["event_id"],
            p["frame_index"],
            p["lateral_m"],
            p["distance_m"],
            p["accepted_references"],
            p["camera_consistent_references"],
            False, False,
            "legacy_bounce_review",
            "conditional_ground_plane_metres"
        ])

    metadata = [
        ["source_sha256", data["source"]["sha256"]],
        ["width", data["source"]["width"]],
        ["height", data["source"]["height"]],
        ["fps", data["source"]["fps"]],
        ["pitch_status", pitch.get("status")],
        ["mapped_deliveries", len(positions)],
        ["image_space_selected_candidates", len(image_bounce_samples(data))],
        ["image_space_heatmap_limitation", "Mixed camera views; not calibrated pitch coordinates; ground contact unverified"],
        ["pitch_orientation", "Far end assumed batting end"],
        ["physical_calibration_verified", False],
        ["physical_ground_contact_verified", False]
    ]

    metadata += [
        [key, value]
        for key, value in data["summary"].items()
    ]

    metadata += [
        [key, value]
        for key, value in data.get("validation", {}).items()
    ]

    return {
        "Image bounce bins": (
            ["column_1_based", "row_1_based", "candidate_count", "coordinate_system"],
            [[col+1, row+1, count, "normalized_source_image"] for col,row,count in image_bounce_bins(data)]
        ),
        "Metadata": (
            ["metric", "value"], metadata
        ),
        "Trajectory": (
            [
                "delivery_id", "frame", "timestamp_seconds",
                "x_pixels", "y_pixels", "confidence",
                "tracking_origin", "coordinate_system"
            ],
            trajectory
        ),
        "Bounce candidates": (
            [
                "delivery_id", "candidate_type", "frame",
                "timestamp_seconds", "x_pixels", "y_pixels",
                "candidate_score", "mean_confidence",
                "ground_contact_verified", "coordinate_system",
                "rejection_reasons"
            ],
            bounces
        ),
        "Delivery summary": (
            [
                "delivery_id", "start_seconds",
                "end_seconds", "advanced_observations",
                "trajectory_points", "status"
            ],
            deliveries
        ),
        "Conditional pitch": (
            [
                "delivery_id", "frame", "lateral_m",
                "distance_m", "accepted_references",
                "camera_consistent_references",
                "calibration_verified",
                "ground_contact_verified",
                "tracking_source", "coordinate_system"
            ],
            positions
        )
    }


def make_excel(tables):

    book = Workbook()

    book.remove(book.active)

    for name, (headers, rows) in tables.items():

        sheet = book.create_sheet(name)

        sheet.append(headers)

        for row in rows:

            sheet.append([safe_cell(v) for v in row])

        for cell in sheet[1]:

            cell.font = Font(
                bold=True, color="FFFFFF"
            )

            cell.fill = PatternFill(
                "solid", fgColor="145A4B"
            )

        sheet.freeze_panes = "A2"

        sheet.auto_filter.ref = sheet.dimensions

        for column in sheet.columns:

            length = max(
                len(str(cell.value or ""))
                for cell in column
            )

            sheet.column_dimensions[
                column[0].column_letter
            ].width = min(length + 3, 65)

    buffer = BytesIO()

    book.save(buffer)

    return buffer.getvalue()


def make_csv(headers, rows):

    buffer = io.StringIO()

    writer = csv.writer(buffer)

    writer.writerow(headers)

    for row in rows:

        writer.writerow([safe_cell(v) for v in row])

    return buffer.getvalue().encode("utf-8-sig")


def new_figure(title, size=(11.7, 8.3)):

    fig = Figure(figsize=size, facecolor="white")

    fig.suptitle(
        title, fontsize=17,
        color="#145A4B", fontweight="bold"
    )

    return fig


def pitch_base(ax):

    ax.set_facecolor("#e6efe8")

    ax.add_patch(
        Rectangle(
            (-1.52, 0), 3.04, 20.12,
            facecolor="#c8b18b",
            edgecolor="#365c49"
        )
    )

    for d in [0, 1.22, 18.90, 20.12]:

        ax.hlines(
            d, -1.52, 1.52,
            color="white", linewidth=1.5
        )

    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(20.8, -0.6)
    ax.set_aspect("equal")

    ax.set_xlabel("Lateral offset (m)")
    ax.set_ylabel("Distance from assumed batting end (m)")


def make_visuals(data, pitch):

    figures = []

    width = float(data["source"]["width"])
    height = float(data["source"]["height"])
    fps = float(data["source"]["fps"])

    # Each delivery receives a separate trajectory page.

    for index, event in enumerate(data["events"]):

        advanced = event.get("advanced") or {}

        points = [
            p for p in advanced.get("trajectory") or []
            if all(
                isinstance(p.get(k), (int, float))
                and math.isfinite(p[k])
                for k in ["x", "y", "time"]
            )
            and 0 <= p["x"] <= width
            and 0 <= p["y"] <= height
        ]

        points.sort(key=lambda p: p["time"])

        fig = new_figure(
            "Observed trajectory | " + event["event_id"]
        )

        ax = fig.add_subplot(111)

        segments = []

        for p in points:

            if (
                not segments
                or p["time"] - segments[-1][-1]["time"]
                   > max(0.15, 2 / max(fps, 1))
            ):

                segments.append([p])

            else:

                segments[-1].append(p)

        for segment in segments:

            ax.plot(
                [p["x"] for p in segment],
                [p["y"] for p in segment],
                color="#16856c",
                marker="o",
                markersize=4,
                linewidth=1.5
            )

        for p in advanced.get("provisional_bounces") or []:

            if p.get("x") is None or p.get("y") is None:

                continue

            ax.scatter(
                p["x"], p["y"], s=140,
                facecolors="none",
                edgecolors="#d97706",
                linewidths=2
            )

        if not points:

            ax.text(
                0.5, 0.5,
                "No valid trajectory observations",
                transform=ax.transAxes,
                ha="center"
            )

        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_aspect("equal")
        ax.set_xlabel("Horizontal image coordinate (px)")
        ax.set_ylabel("Vertical image coordinate (px)")
        ax.grid(alpha=0.2)

        fig.text(
            0.5, 0.035,
            "Image-space observations only. "
            "Gaps are not interpolated. "
            "Orange rings indicate provisional bounces.",
            ha="center", fontsize=9
        )

        fig.subplots_adjust(bottom=0.14, top=0.88)

        figures.append((
            f"trajectory_{index + 1:03d}.png", fig
        ))

    positions = pitch.get("positions") or []

    # Separate pitch map.

    fig = new_figure("Conditional pitch map")
    ax = fig.add_subplot(111)

    pitch_base(ax)

    for p in positions:

        ax.scatter(
            p["lateral_m"], p["distance_m"],
            color="#f59e0b", edgecolors="black", s=80
        )

        ax.annotate(
            p["event_id"],
            (p["lateral_m"], p["distance_m"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8
        )

    if not positions:

        ax.text(
            0, 10, "No mapped points",
            ha="center", fontsize=9
        )

    fig.text(
        0.5, 0.035,
        "Conditional legacy bounce estimates; "
        "physical accuracy and contact are unverified.",
        ha="center", fontsize=9
    )

    fig.subplots_adjust(bottom=0.14, top=0.88)

    figures.append(("conditional_pitch_map.png", fig))

    # Separate count-based bowling heatmap.

    fig = new_figure("Conditional bowling heatmap")
    ax = fig.add_subplot(111)

    pitch_base(ax)

    if len(positions) >= 2:

        counts, xe, ye = np.histogram2d(
            [p["lateral_m"] for p in positions],
            [p["distance_m"] for p in positions],
            bins=[
                np.linspace(-1.52, 1.52, 9),
                np.linspace(0, 20.12, 21)
            ]
        )

        heat = ax.pcolormesh(
            xe, ye,
            np.ma.masked_equal(counts.T, 0),
            cmap="YlOrRd",
            vmin=0,
            vmax=max(1, counts.max()),
            shading="flat"
        )

        fig.colorbar(
            heat, ax=ax,
            label="Mapped candidate count"
        )

    else:

        ax.text(
            0, 10,
            "Insufficient\nmapped samples",
            ha="center",
            fontsize=10
        )

    fig.text(
        0.5, 0.035,
        "Conditional counts only. Minimum two mapped "
        "deliveries; small samples are not representative.",
        ha="center", fontsize=9
    )

    fig.subplots_adjust(bottom=0.14, top=0.88)

    figures.append(("conditional_heatmap.png", fig))

    # Image-space distribution is separate from conditional ground-plane analytics.
    fig = new_figure("Image-space bounce candidate heatmap")
    ax = fig.add_subplot(111)
    samples = image_bounce_samples(data)
    counts = np.zeros((9,16), dtype=int)
    for col,row,count in image_bounce_bins(data):
        counts[row,col] = count
    if samples:
        heat = ax.pcolormesh(np.linspace(0,100,17), np.linspace(0,100,10),
            np.ma.masked_equal(counts,0), cmap="YlOrRd", vmin=0, vmax=max(1,counts.max()), shading="flat")
        fig.colorbar(heat, ax=ax, label="Selected candidate count")
        for col,row,count in image_bounce_bins(data):
            ax.text((col+.5)*100/16,(row+.5)*100/9,str(count),ha="center",va="center",fontsize=10)
    else:
        ax.text(50,50,"No eligible selected observations",ha="center")
    ax.set(xlim=(0,100),ylim=(100,0),xlabel="Horizontal frame coordinate (%)",ylabel="Vertical frame coordinate (%)")
    ax.set_aspect(9/16)
    ax.set_title(f"{len(samples)} selected candidates | 16 x 9 count bins")
    fig.text(.5,.045,"Mixed camera views are not aligned. Not a physical pitch map or verified ground contact.\nRaw counts; no smoothing. Small samples are not representative.",ha="center",fontsize=9)
    fig.subplots_adjust(bottom=.16,top=.86)
    figures.append(("image_space_bounce_heatmap.png",fig))
    return figures


def make_pdf(data, pitch, figures):

    buffer = BytesIO()

    with PdfPages(buffer) as pdf:

        fig = new_figure(
            "CRICKETVISION AI | Analytical Report"
        )

        ax = fig.add_subplot(111)
        ax.axis("off")

        lines = [
            "Automated wicket-taking delivery analysis",
            "",
            "Source checksum:",
            data["source"]["sha256"],
            "",
            "ANALYTICAL SUMMARY"
        ]

        for key, value in data["summary"].items():

            lines.append(
                key.replace("_", " ").capitalize()
                + ": " + str(value)
            )

        lines += [
            "",
            "VALIDATION AND LIMITATIONS",
            "Pitch calibration status: "
                + str(pitch.get("status")),
            "Conditional mapped deliveries: "
                + str(len(pitch.get("positions") or [])),
            "Verified physical ground contact: No",
            "Verified physical airborne trajectory: No",
            "Independent accuracy verified: "
                + str(data.get("validation", {}).get(
                    "independent_accuracy_verified", False
                )),
            "Coordinates and estimates are not "
                "official ball-tracking measurements."
        ]

        ax.text(
            0.02, 0.98,
            "\n".join(lines),
            va="top",
            fontsize=10,
            linespacing=1.45,
            transform=ax.transAxes
        )

        pdf.savefig(fig)
        fig.clear()

        for _, visual in figures:

            pdf.savefig(visual)

    return buffer.getvalue()


@app.get("/reports/health")
def health():

    return {"status": "ok", "service": "report_center"}


@app.get("/reports/{key}/{format}")
def export(key: str, format: str, sha256: str):

    if format not in {"pdf", "xlsx", "zip"}:

        raise HTTPException(400, "Unsupported report format")

    if not lock.acquire(blocking=False):

        raise HTTPException(503, "Report service busy")

    figures = []

    try:

        data, pitch = resolve(key, sha256)

        tables = make_tables(data, pitch)

        # Excel requests need no plotting.
        if format == "xlsx":

            content = make_excel(tables)

            mime = (
                "application/vnd.openxmlformats-"
                "officedocument.spreadsheetml.sheet"
            )

        else:

            figures = make_visuals(data, pitch)

            pdf = make_pdf(data, pitch, figures)

            if format == "pdf":

                content = pdf
                mime = "application/pdf"

            else:

                buffer = BytesIO()

                with zipfile.ZipFile(
                    buffer, "w",
                    compression=zipfile.ZIP_DEFLATED
                ) as archive:

                    archive.writestr(
                        "Analytical_Report.pdf", pdf
                    )

                    archive.writestr(
                        "Analytical_Workbook.xlsx",
                        make_excel(tables)
                    )

                    archive.writestr(
                        "unified_results.json",
                        json.dumps(data, indent=2)
                    )

                    archive.writestr(
                        "conditional_pitch.json",
                        json.dumps(pitch, indent=2)
                    )

                    for name, (headers, rows) in tables.items():

                        archive.writestr(
                            name.lower().replace(" ", "_")
                            + ".csv",
                            make_csv(headers, rows)
                        )

                    for name, visual in figures:

                        png = BytesIO()

                        visual.savefig(
                            png, format="png", dpi=150
                        )

                        archive.writestr(
                            "visualizations/" + name,
                            png.getvalue()
                        )

                content = buffer.getvalue()

                mime = "application/zip"

        filename = (
            "CricketVision_" + sha256[:12] + "." + format
        )

        return Response(
            content=content,
            media_type=mime,
            headers={
                "Content-Disposition":
                    f'attachment; filename="{filename}"',
                "Cache-Control": "no-store"
            }
        )

    finally:

        for _, visual in figures:

            visual.clear()

        lock.release()
