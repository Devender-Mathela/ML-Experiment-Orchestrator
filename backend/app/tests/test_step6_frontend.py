import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app


def test_frontend_static_assets_served():
    client = TestClient(app)
    for path, marker in [("/", "ML Experiment Orchestrator"), ("/styles.css", ".topbar"), ("/app.js", "/api/runs")]:
        res = client.get(path)
        assert res.status_code == 200
        assert marker in res.text
