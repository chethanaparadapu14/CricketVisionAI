
import sys
import time
import json

from pathlib import Path

from fastapi.testclient import TestClient

from live_app import create_live_app

results, video, jobs, backend, base = sys.argv[1:]

app = create_live_app(
    results, video, jobs, backend, base
)

with TestClient(app) as client:

    capabilities = client.get(
        "/api/jobs/capabilities"
    )

    assert capabilities.status_code == 200
    assert capabilities.json()["live_analysis_enabled"]

    print("Live capabilities: PASSED", flush=True)

    invalid = client.post(
        "/api/jobs",
        content=b"invalid",
        headers={"Content-Type": "text/plain"}
    )

    assert invalid.status_code == 415

    empty = client.post(
        "/api/jobs",
        content=b"",
        headers={"Content-Type": "video/mp4"}
    )

    assert empty.status_code == 400

    assert client.get(
        "/api/jobs/unknown"
    ).status_code == 404

    print("Invalid request handling: PASSED", flush=True)

    print("Uploading real validation video...", flush=True)

    uploaded = client.post(

        "/api/jobs",

        content=Path(video).read_bytes(),

        headers={"Content-Type": "video/mp4"}

    )

    assert uploaded.status_code == 202, uploaded.text

    job_id = uploaded.json()["job_id"]

    print("Job created:", job_id, flush=True)

    deadline = time.monotonic() + 3660

    previous = None

    while time.monotonic() < deadline:

        response = client.get(
            f"/api/jobs/{job_id}"
        )

        assert response.status_code == 200

        state = response.json()

        current = (
            state["status"],
            state["current_stage"]
        )

        if current != previous:

            print("Actual job status:", current, flush=True)

            previous = current

        if state["status"] in {

            "completed",

            "failed",

            "review_required"

        }:

            break

        time.sleep(3)

    assert state["status"] == "completed", (
        state,
        str(Path(jobs) / job_id)
    )

    response = client.get(
        f"/api/jobs/{job_id}/results"
    )

    assert response.status_code == 200

    payload = response.json()

    print("\nFRESH LIVE ANALYSIS RESULTS")

    print(json.dumps(
        payload["summary"], indent=2
    ))

    events = {
        event["event_id"]: event
        for event in payload["events"]
    }

    assert set(events) == {
        "I1_W07", "I1_W08"
    }

    assert payload["summary"][
        "advanced_events_unavailable"
    ] == 0

    assert payload["summary"][
        "advanced_observations"
    ] == 40

    assert events["I1_W07"]["advanced"][
        "top_provisional_bounce_frame"
    ] == 216

    assert events["I1_W08"]["advanced"][
        "top_provisional_bounce_frame"
    ] is None

    print("Fresh automatic analysis: PASSED")

    print("Automatic unified publication: PASSED")

    response = client.get(

        f"/api/jobs/{job_id}/video",

        headers={"Range": "bytes=0-1023"}

    )

    assert response.status_code == 206

    assert len(response.content) == 1024

    print("Uploaded video streaming: PASSED")

    for event_id in events:

        response = client.get(
            f"/api/jobs/{job_id}/deliveries/{event_id}"
        )

        assert response.status_code == 200

        response = client.get(

            f"/api/jobs/{job_id}/deliveries/{event_id}/context",

            headers={"Range": "bytes=0-1023"}

        )

        assert response.status_code == 206

    print("Job delivery and context endpoints: PASSED")

    exported = client.get(
        f"/api/jobs/{job_id}/export"
    )

    assert exported.status_code == 200

    assert exported.json() == payload

    print("Job-specific report export: PASSED")

    record = {

        "job_id": job_id,

        "status": "completed",

        "fresh_upload_test": True,

        "automatic_publication_verified": True,

        "summary": payload["summary"],

        "independent_accuracy_verified": False,

        "production_approved": False

    }

    (
        Path(jobs).parent /
        "live_api_validation.json"
    ).write_text(
        json.dumps(record, indent=2)
    )

print("\nALL LIVE ANALYSIS API TESTS: PASSED")
