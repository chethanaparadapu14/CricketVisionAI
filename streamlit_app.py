
import os
import sys
import json
import hmac
import hashlib
import runpy
import shutil
import subprocess

from pathlib import Path

# Configure hosted inference before importing the backend.

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CRICKETVISION_MODE"] = "full"
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import streamlit as st

ROOT = Path(__file__).resolve().parent


def configured_access_code():

    try:

        return str(
            st.secrets.get(
                "CV_ANALYSIS_ACCESS_CODE", ""
            )
        ).strip()

    except (FileNotFoundError, KeyError):

        return ""

    except Exception as error:

        if type(error).__name__ == "StreamlitSecretNotFoundError":

            return ""

        raise


access_code = configured_access_code()

analysis_configured = len(access_code) >= 16

access_fingerprint = (
    hashlib.sha256(
        access_code.encode("utf-8")
    ).hexdigest()
    if analysis_configured
    else None
)

authorized = (
    analysis_configured
    and st.session_state.get(
        "cv_analysis_authorization"
    ) == access_fingerprint
)


# Public project overview is available without authentication.

if not authorized:

    st.set_page_config(
        page_title="CricketVision AI",
        page_icon="🏏",
        layout="wide"
    )

    st.title("🏏 CricketVision AI")

    st.subheader(
        "Automated Wicket-Taking Delivery Analysis "
        "Using Computer Vision"
    )

    st.caption(
        "Academic computer vision research project "
        "| v1.4 Development"
    )

    st.markdown(
        "CricketVision AI is designed to analyze "
        "supported broadcast cricket footage using "
        "scoreboard recognition, wicket-candidate "
        "identification, delivery localization, "
        "ball tracking and conditional pitch geometry."
    )

    a, b, c = st.columns(3)

    a.metric("Project models", "4")
    b.metric("Cached datasets evaluated", "7")
    c.metric("Website tests passed", "11/11")

    st.markdown("### Application workflow")

    st.markdown(
        "Video upload → Scoreboard detection → "
        "OCR → Wicket candidate identification → "
        "Delivery localization → Ball tracking → "
        "Evidence-based analysis"
    )

    st.info(
        "This is a development version. "
        "Fresh end-to-end inference and independent "
        "accuracy validation remain pending."
    )

    st.markdown("### Video analysis")

    if not analysis_configured:

        st.warning(
            "Hosted video analysis is not yet enabled. "
            "The project overview is publicly available."
        )

        st.stop()

    st.caption(
        "Authorized faculty and project testers can "
        "access the video-analysis interface."
    )

    with st.form("cv_analysis_access_form"):

        supplied_code = st.text_input(
            "Analysis access code",
            type="password"
        )

        submitted = st.form_submit_button(
            "Open video analysis"
        )

    if submitted:

        if hmac.compare_digest(
            supplied_code.encode("utf-8"),
            access_code.encode("utf-8")
        ):

            st.session_state[
                "cv_analysis_authorization"
            ] = access_fingerprint

            st.rerun()

        else:

            st.error("Incorrect analysis access code.")

    st.stop()


# Only authorized sessions reach the full analysis application.

@st.cache_resource(show_spinner=False)
def prepare_cloud_application(
    root,
    python_path,
    config_hash
):

    root = Path(root)

    configuration = subprocess.run(
        [
            python_path,
            str(root / "prepare.py")
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=120
    )

    if configuration.returncode != 0:

        raise RuntimeError(
            "Portable configuration preparation failed."
        )

    manifest = json.loads(
        (
            root /
            "MODEL_MANIFEST.json"
        ).read_text()
    )

    for relative, expected in (
        manifest["models"].items()
    ):

        model_path = root / relative

        if not model_path.is_file():

            raise RuntimeError(
                "A required trained model is missing."
            )

        digest = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        if digest != expected["sha256"]:

            raise RuntimeError(
                "A trained model failed its integrity check."
            )

    if not shutil.which("ffmpeg"):

        raise RuntimeError("FFmpeg is unavailable.")

    if not shutil.which("ffprobe"):

        raise RuntimeError("FFprobe is unavailable.")

    import cv2
    import sklearn
    import joblib

    if cv2.__version__ != "4.10.0":

        raise RuntimeError(
            "OpenCV version is incompatible."
        )

    bundle = joblib.load(
        root /
        "work/application/bowling_phase_model.joblib"
    )

    if bundle["sklearn_version"] != sklearn.__version__:

        raise RuntimeError(
            "Classifier dependency version mismatch."
        )

    return True


try:

    config_hash = hashlib.sha256(
        (
            ROOT /
            "work/website/config.json.template"
        ).read_bytes()
    ).hexdigest()

    prepare_cloud_application(
        str(ROOT),
        sys.executable,
        config_hash
    )

except Exception:

    st.set_page_config(
        page_title="CricketVision AI",
        page_icon="🏏",
        layout="wide"
    )

    st.error(
        "The analysis environment could not be initialized. "
        "Contact the project administrator."
    )

    raise


# Execute the existing website without rewriting its backend.

runpy.run_path(
    str(ROOT / "work/website/app.py"),
    run_name="__main__"
)
