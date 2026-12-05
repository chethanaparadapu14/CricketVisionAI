
import sys

from fastapi.testclient import TestClient

from main import create_app

app = create_app(
    sys.argv[1],
    sys.argv[2]
)

with TestClient(app) as client:

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    print("Health endpoint: PASSED")

    response = client.get("/api/results")

    assert response.status_code == 200

    data = response.json()

    assert data["summary"]["advanced_observations"] == 40

    print("Complete analysis endpoint: PASSED")

    response = client.get("/api/summary")

    assert response.status_code == 200

    assert response.json()["summary"][
        "legacy_observations"
    ] == 20

    print("Summary endpoint: PASSED")

    response = client.get("/api/deliveries")

    assert response.status_code == 200

    assert len(response.json()) == 2

    print("Delivery listing: PASSED")

    response = client.get(
        "/api/deliveries/I1_W07/trajectory"
    )

    assert response.status_code == 200

    w07 = response.json()

    assert len(w07["trajectory"]) == 19

    assert w07["top_provisional_bounce_frame"] == 216

    print("W07 trajectory: PASSED")

    response = client.get(
        "/api/deliveries/I1_W08/trajectory"
    )

    assert response.status_code == 200

    w08 = response.json()

    assert len(w08["trajectory"]) == 21

    assert w08["top_provisional_bounce_frame"] is None

    assert not w08["provisional_bounces"]

    print("W08 unresolved bounce: PASSED")

    response = client.get(
        "/api/deliveries/I1_W07"
    )

    assert response.status_code == 200

    print("Delivery details: PASSED")

    response = client.get(
        "/api/deliveries/UNKNOWN"
    )

    assert response.status_code == 404

    print("Unknown delivery handling: PASSED")

    response = client.get(
        "/api/video",
        headers={"Range": "bytes=0-1023"}
    )

    assert response.status_code == 206

    assert len(response.content) == 1024

    print("Source video streaming: PASSED")

    for event_id in ["I1_W07", "I1_W08"]:

        response = client.get(
            f"/api/deliveries/{event_id}/context",
            headers={"Range": "bytes=0-1023"}
        )

        assert response.status_code == 206

        assert len(response.content) == 1024

    print("Context video streaming: PASSED")

    response = client.get("/api/export")

    assert response.status_code == 200

    assert response.json() == data

    print("Analytical report download: PASSED")

    response = client.get("/openapi.json")

    assert response.status_code == 200

    print("OpenAPI specification: PASSED")

print("ALL FASTAPI TESTS: PASSED")
