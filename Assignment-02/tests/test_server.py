from fastapi.testclient import TestClient

from config import Settings
from server import create_app


def settings(tmp_path, **kw):
    return Settings(data_dir=tmp_path, student_name="Test Student", roll_no="42",
                    mock_delay_s=(0.0, 0.001), **kw)


def test_config_and_geometry(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        cfg = client.get("/api/config").json()
        assert cfg["student"] == {"name": "Test Student", "roll_no": "42"}
        assert len(cfg["lineups"]["mock"]) == 4
        assert cfg["budget"]["remaining"] == 65 and cfg["live_openrouter"] is False
        geo = client.get("/api/geometry").json()
        assert len(geo["stickers"]) == 54 and len(geo["solved"]) == 54


def test_start_preview_is_exactly_three_moves_and_reproducible(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        a = client.get("/api/start?seed=5").json()
        assert a == client.get("/api/start?seed=5").json()
        assert a["shortest_distance"] == 3 and len(a["scramble"]) == 3 and len(a["start"]) == 54


def test_page_files_are_never_cached(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        for path in ("/", "/app.js", "/style.css", "/stats.js"):
            assert client.get(path).headers["cache-control"] == "no-store"


def test_static_ui_is_served(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        page = client.get("/")
        assert page.status_code == 200 and "Rubik" in page.text
        assert client.get("/app.js").status_code == 200


def test_openrouter_refused_unless_live_and_confirmed(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.post("/api/race", json={"mode": "openrouter", "confirm": True}).status_code == 403
    live = settings(tmp_path, live_openrouter=True)
    with TestClient(create_app(live)) as client:  # live but no key
        assert client.post("/api/race", json={"mode": "openrouter", "confirm": True}).status_code == 403
    keyed = settings(tmp_path, live_openrouter=True, openrouter_api_key="sk-test")
    with TestClient(create_app(keyed)) as client:  # live and keyed but not confirmed
        assert client.post("/api/race", json={"mode": "openrouter"}).status_code == 400
    assert not (tmp_path / "budget.json").exists()  # nothing was spent


def test_ollama_cloud_needs_a_key(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.post("/api/race", json={"mode": "ollama"}).status_code == 403


def test_mock_race_streams_events_and_feeds_stats(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "hello"
            assert client.post("/api/race", json={"mode": "mock", "seed": 3}).status_code == 202
            seen = []
            while True:
                event = ws.receive_json()
                seen.append(event["type"])
                if event["type"] == "race_done":
                    break
        assert seen[0] == "race_start" and "move" in seen and seen.count("trial_done") == 4
        stats = client.get("/api/stats").json()
        assert len(stats["rows"]) == 4
        assert client.get("/api/stats?mode=ollama").json()["rows"] == []
    assert (tmp_path / "results.jsonl").exists()
