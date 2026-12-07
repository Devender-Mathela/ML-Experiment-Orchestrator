import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app


def test_frontend_static_assets_served():
    client = TestClient(app)
    for path, marker in [
        ("/", "ML Experiment Orchestrator"),
        ("/styles.css", ".topbar"),
        ("/config.js", "ORCHESTRATOR_API_BASE"),
        ("/app.js", "/api/runs"),
    ]:
        res = client.get(path)
        assert res.status_code == 200
        assert marker in res.text


def test_frontend_uses_configured_render_api_base():
    app_js_path = Path(__file__).resolve().parents[3] / "frontend" / "app.js"
    harness = f"""
const fs = require('fs');
const vm = require('vm');
const noopEl = () => ({{
  textContent: '', innerHTML: '', value: '', disabled: false, dataset: {{}}, files: [], className: '',
  classList: {{ add(){{}}, remove(){{}}, toggle(){{}}, contains(){{ return false; }} }},
  addEventListener(){{}}, appendChild(){{}}, querySelectorAll(){{ return []; }},
}});
const ctx = {{
  window: {{ ORCHESTRATOR_API_BASE: 'https://demo.onrender.com', location: {{ protocol: 'https:' }} }},
  document: {{ getElementById: noopEl, querySelectorAll: () => [], querySelector: () => null, createElement: noopEl }},
  fetch: async () => ({{ ok: false, status: 404, json: async () => ({{}}) }}),
  console,
}};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(app_js_path))}, 'utf8'), ctx);
console.log(vm.runInContext('API_BASE', ctx));
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "https://demo.onrender.com"


def test_cors_allows_vercel_production_and_preview_origins():
    client = TestClient(app)
    for origin in [
        "https://ml-experiment-orchestrator-frontend.vercel.app",
        "https://ml-experiment-orchestrator-frontend-bg5mejf0f.vercel.app",
        "http://127.0.0.1:8000",
    ]:
        res = client.options(
            "/api/runs",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == origin
