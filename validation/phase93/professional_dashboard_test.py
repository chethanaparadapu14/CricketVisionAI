
import os
import sys
import json

from pathlib import Path

from streamlit.testing.v1 import AppTest

os.environ["CRICKETVISION_MODE"] = "demo"

website = Path(sys.argv[1])

config = json.loads(
    website.with_name("config.json").read_text()
)

checks = []

for name in config["demos"]:

    app = AppTest.from_file(
        str(website),
        default_timeout=180
    )

    app.run()

    assert not app.exception, str(app.exception)

    selector = next(
        item for item in app.selectbox
        if item.label == "Select demonstration video"
    )

    selector.set_value(name)

    app.run()

    assert not app.exception, str(app.exception)

    assert len(app.tabs) == 6

    metrics = {
        item.label: str(item.value)
        for item in app.metric
    }

    assert metrics["Verified pitch bounces"] == "0"

    assert "Delivery observations" in metrics

    assert "Peak cell count" in metrics

    control = next(
        item for item in app.radio
        if item.label == "3D visualization"
    )

    assert control.value == "Observation density"

    assert len(app.get("plotly_chart")) >= 2

    control.set_value(
        "Spatiotemporal trajectory"
    )

    app.run()

    assert not app.exception, str(app.exception)

    assert len(app.get("plotly_chart")) >= 2

    markers = next(
        item for item in app.checkbox
        if item.label ==
        "Show observed ball positions"
    )

    markers.set_value(False)

    app.run()

    assert not app.exception, str(app.exception)

    if name == "Highest Scoring Match":

        event = next(
            item for item in app.selectbox
            if item.label ==
            "Select wicket for spatial heatmap"
        )

        event.set_value("I2_W01")

        app.run()

        assert not app.exception, str(app.exception)

        metrics = {
            item.label: str(item.value)
            for item in app.metric
        }

        assert metrics["Delivery observations"] == "7"

        assert metrics["Occupied cells"] == "6/36"

        assert metrics["Peak cell count"] == "2"

        print(
            "Actual 7-point heatmap counts: PASSED",
            flush=True
        )

    checks.append({
        "demonstration": name,
        "original_six_tabs_preserved": True,
        "professional_pitch_rendered": True,
        "3d_density_rendered": True,
        "3d_time_rendered": True,
        "marker_toggle_passed": True
    })

    print(
        "DASHBOARD PASSED |", name,
        flush=True
    )

Path(sys.argv[2]).write_text(
    json.dumps(checks, indent=2)
)
