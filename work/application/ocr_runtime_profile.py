
"""Runtime OCR selection without changing trained AI models."""

import os


def select_ocr_profile(requested, cuda_available):

    requested = requested.strip().lower()

    if requested not in ("auto", "standard", "fast"):

        raise ValueError(
            "CV_OCR_PROFILE must be auto, standard or fast"
        )

    if requested == "auto":

        return "standard" if cuda_available else "fast"

    if requested == "fast" and cuda_available:

        raise ValueError(
            "Fast OCR requires CPU mode. "
            "Launch with --cpu to disable CUDA."
        )

    return requested


def configure_ocr_profile():

    import torch

    available = torch.cuda.is_available()

    selected = select_ocr_profile(
        os.environ.get("CV_OCR_PROFILE", "auto"),
        available
    )

    os.environ["CV_OCR_PROFILE"] = selected

    print(
        "[OCR PROFILE]",
        selected,
        "| Device:",
        "GPU" if available else "CPU",
        flush=True
    )

    return selected
