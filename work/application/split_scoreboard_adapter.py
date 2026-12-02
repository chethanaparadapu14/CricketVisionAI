
import cv2
import re
import tempfile
import numpy as np

from pathlib import Path
PANELS = {
    "primary": (248, 310, 296, 356),
    "balls": (296, 310, 344, 356),
    "wickets": (344, 310, 393, 356),
    "target": (595, 297, 627, 329),
    "actual_runs": (13, 297, 45, 329)
}

LIMITS = {
    "primary": (0, 999),
    "balls": (0, 100),
    "wickets": (0, 10),
    "target": (1, 999),
    "actual_runs": (0, 999)
}

def number_crop(frame, field):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = PANELS[field]

    panel = frame[
        round(y1 * h / 360):round(y2 * h / 360),
        round(x1 * w / 640):round(x2 * w / 640)
    ]

    assert panel.size > 0

    ph, pw = panel.shape[:2]

    crop = panel[
        max(1, round(ph * 0.06)):
        round(ph * 0.60),
        max(1, round(pw * 0.08)):
        round(pw * 0.92)
    ]

    assert crop.size > 0

    return cv2.resize(
        crop,
        None,
        fx=6,
        fy=6,
        interpolation=cv2.INTER_CUBIC
    )

def foreground_mask(channel):

    channel = cv2.normalize(
        channel,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    _, mask = cv2.threshold(
        channel,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    border = np.concatenate([
        mask[0, :],
        mask[-1, :],
        mask[:, 0],
        mask[:, -1]
    ])

    if np.median(border) > 127:

        mask = 255 - mask

    return mask

def zero_shape_supported(mask):

    count, component_map, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    if count <= 1:

        return False

    areas = stats[1:, cv2.CC_STAT_AREA]

    largest = int(np.max(areas))

    significant = [
        i + 1
        for i, area in enumerate(areas)
        if area >= max(20, largest * 0.12)
    ]

    if len(significant) != 1:

        return False

    selected = significant[0]

    isolated = (
        component_map == selected
    ).astype(np.uint8) * 255

    contours, hierarchy = cv2.findContours(
        isolated,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:

        return False

    outer = [
        i for i, item in enumerate(hierarchy[0])
        if item[3] == -1
    ]

    if len(outer) != 1:

        return False

    idx = outer[0]

    holes = [
        i for i, item in enumerate(hierarchy[0])
        if item[3] == idx
    ]

    if len(holes) != 1:

        return False

    x, y, w, h = cv2.boundingRect(contours[idx])

    if not 0.55 <= w / max(h, 1) <= 1.25:

        return False

    outer_area = cv2.contourArea(contours[idx])

    hole_area = cv2.contourArea(contours[holes[0]])

    if outer_area <= 0:

        return False

    if not 0.12 <= hole_area / outer_area <= 0.72:

        return False

    moments = cv2.moments(contours[holes[0]])

    if moments["m00"] == 0:

        return False

    hx = moments["m10"] / moments["m00"]

    hy = moments["m01"] / moments["m00"]

    return (
        0.30 <= (hx - x) / w <= 0.70
        and 0.30 <= (hy - y) / h <= 0.70
    )



class SplitScoreboardAdapter:

    def __init__(self, ocr):

        self.ocr = ocr

    def read_image(self, image, filename, variant):

        assert cv2.imwrite(str(filename), image)

        records = []

        for page in self.ocr.predict(str(filename)):

            for text, confidence, polygon in zip(
                page["rec_texts"],
                page["rec_scores"],
                page["rec_polys"]
            ):

                polygon = np.asarray(
                    polygon
                ).reshape(-1, 2)

                records.append({
                    "text": str(text).strip(),
                    "confidence": float(confidence),
                    "center_y": float(
                        polygon[:, 1].mean()
                        / image.shape[0]
                    ),
                    "variant": variant
                })

        return records

    def panel_crop(self, frame, field):

        h, w = frame.shape[:2]

        x1, y1, x2, y2 = PANELS[field]

        panel = frame[
            round(y1 * h / 360):
            round(y2 * h / 360),

            round(x1 * w / 640):
            round(x2 * w / 640)
        ]

        if panel.size == 0:

            raise ValueError("Empty scoreboard panel")

        return panel

    def numeric_candidates(self, rows, field):

        lower, upper = LIMITS[field]

        candidates = []

        for row in rows:

            text = row["text"]

            if not re.fullmatch(r"[0-9]{1,3}", text):

                continue

            if row["confidence"] < 0.65:

                continue

            if (
                row["variant"] == "full_panel"
                and row["center_y"] > 0.65
            ):

                continue

            value = int(text)

            if lower <= value <= upper:

                candidates.append({
                    "value": value,
                    "confidence": row["confidence"],
                    "variant": row["variant"]
                })

        return candidates

    def panel_labels(self, rows):

        return {
            re.sub(
                r"[^a-z]",
                "",
                row["text"].lower()
            )
            for row in rows
            if row["variant"] == "full_panel"
            and row["confidence"] >= 0.80
        }

    def read_panel(self, frame, field, filename):

        panel = self.panel_crop(frame, field)

        all_rows = []

        for variant in [
            "full_panel",
            "number_region"
        ]:

            if variant == "full_panel":

                region = panel.copy()

            else:

                region = panel[
                    :round(panel.shape[0] * 0.60)
                ].copy()

            region = cv2.resize(
                region,
                None,
                fx=4,
                fy=4,
                interpolation=cv2.INTER_CUBIC
            )

            region = cv2.copyMakeBorder(
                region,
                12, 12, 12, 12,
                cv2.BORDER_REPLICATE
            )

            rows = self.read_image(
                region,
                filename,
                variant
            )

            all_rows.extend(rows)

            candidates = self.numeric_candidates(
                rows,
                field
            )

            distinct = {
                c["value"] for c in candidates
            }

            if len(distinct) == 1:

                return {
                    "value": next(iter(distinct)),
                    "labels": self.panel_labels(all_rows),
                    "rows": all_rows,
                    "method": "Direct panel OCR"
                }

            if len(distinct) > 1:

                return {
                    "value": None,
                    "labels": self.panel_labels(all_rows),
                    "rows": all_rows,
                    "method": "Conflicting panel digits"
                }

        return {
            "value": None,
            "labels": self.panel_labels(all_rows),
            "rows": all_rows,
            "method": "Missing numeric field"
        }

    def recognize_mode(self, panels):

        primary = panels["primary"]["labels"]

        balls = panels["balls"]["labels"]

        wickets = panels["wickets"]["labels"]

        base_labels = (
            "runs" in primary
            and "balls" in balls
            and bool(
                wickets & {"wkt", "wkts", "wickets"}
            )
        )

        if not base_labels:

            return None

        chase_labels = [
            "needed" in primary,
            "left" in balls,
            "down" in wickets
        ]

        if all(chase_labels):

            return "chase"

        if not any(chase_labels):

            return "batting"

        return None

    def retry_numeric(
        self,
        frame,
        field,
        original,
        filename
    ):

        if original["method"] == "Conflicting panel digits":

            return original

        crop = number_crop(frame, field)

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        hsv = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2HSV
        )

        masks = {
            "gray_binary": foreground_mask(gray),
            "saturation_binary": foreground_mask(
                hsv[:, :, 1]
            )
        }

        ring_supported = any(
            zero_shape_supported(mask)
            for mask in masks.values()
        )

        variants = {
            "enhanced_color": crop,
            "enhanced_gray": gray,
            "gray_binary": 255 - masks["gray_binary"],
            "saturation_binary":
                255 - masks["saturation_binary"]
        }

        candidates = []

        all_rows = list(original["rows"])

        zero_evidence = {
            row["variant"]
            for row in all_rows
            if row["text"] in {"O", "o"}
            and row["confidence"] >= 0.40
        }

        for variant, image in variants.items():

            image = cv2.copyMakeBorder(
                image,
                24, 24, 24, 24,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255)
            )

            rows = self.read_image(
                image,
                filename,
                variant
            )

            all_rows.extend(rows)

            candidates.extend(
                self.numeric_candidates(rows, field)
            )

            zero_evidence.update({
                variant
                for row in rows
                if row["text"] in {"O", "o"}
                and row["confidence"] >= 0.40
            })

        distinct = {
            c["value"] for c in candidates
        }

        value = None

        method = "Insufficient numeric evidence"

        if len(distinct) > 1:

            method = "Conflicting numeric evidence"

        elif len(distinct) == 1:

            candidate = next(iter(distinct))

            support = {
                c["variant"] for c in candidates
            }

            confidence = max(
                c["confidence"] for c in candidates
            )

            if len(support) >= 2 or confidence >= 0.90:

                value = candidate

                method = "Enhanced numeric OCR"

        if (
            value is None
            and field in {"wickets", "balls"}
            and ring_supported
            and len(zero_evidence) >= 2
            and distinct.issubset({0})
        ):

            value = 0

            method = "Numeric O-to-zero with shape support"

        return {
            "value": value,
            "labels": original["labels"],
            "rows": all_rows,
            "method": method
        }

    def predict(self, frame):

        with tempfile.TemporaryDirectory() as directory:

            filename = Path(directory) / "panel.png"

            panels = {
                field: self.read_panel(
                    frame,
                    field,
                    filename
                )
                for field in [
                    "primary",
                    "balls",
                    "wickets"
                ]
            }

            mode = self.recognize_mode(panels)

            if mode is None:

                return {
                    "layout_detected": False,
                    "mode": None,
                    "raw_score": None,
                    "runs": None,
                    "wickets": None,
                    "balls": None,
                    "status": "Unsupported or uncertain layout",
                    "methods": {}
                }

            if mode == "chase":

                for field in [
                    "target",
                    "actual_runs"
                ]:

                    panels[field] = self.read_panel(
                        frame,
                        field,
                        filename
                    )

            for field in panels:

                if panels[field]["value"] is None:

                    panels[field] = self.retry_numeric(
                        frame,
                        field,
                        panels[field],
                        filename
                    )

            values = {
                field: item["value"]
                for field, item in panels.items()
            }

            runs = None

            if mode == "batting":

                runs = values["primary"]

            elif mode == "chase":

                target = values["target"]

                needed = values["primary"]

                actual = values["actual_runs"]

                target_label = bool(
                    panels["target"]["labels"]
                    & {"target", "torget"}
                )

                actual_label = (
                    "runs"
                    in panels["actual_runs"]["labels"]
                )

                if (
                    target_label
                    and actual_label
                    and target is not None
                    and needed is not None
                    and actual is not None
                    and target >= needed
                    and target - needed == actual
                ):

                    runs = actual

            wickets = values["wickets"]

            score = (
                f"{runs}-{wickets}"
                if runs is not None
                and wickets is not None
                else None
            )

            return {
                "layout_detected": True,
                "mode": mode,
                "raw_score": score,
                "runs": runs,
                "wickets": wickets,
                "balls": values["balls"],
                "target": values.get("target"),
                "runs_needed": (
                    values["primary"]
                    if mode == "chase"
                    else None
                ),
                "status": (
                    "Provisional"
                    if score is not None
                    else "Missing"
                ),
                "methods": {
                    field: item["method"]
                    for field, item in panels.items()
                }
            }
