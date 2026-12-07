# ML Experiment Orchestrator

## What it does
An agentic, human-in-the-loop ML Experiment Orchestrator that validates an uploaded CSV, splits train and holdout test first, runs fold-local preprocessing with CV benchmarking and Optuna hyperparameter tuning, and packages the approved winner for local inference.
Human review sits between CV evaluation and final holdout scoring so there is zero test-set leakage before approval.

**Flow:** `Upload + Validation -> Train/Test Split -> Automatic Preprocessing (fold-local) -> Models + CV + Optuna Tuning -> Hyperparameter Leaderboard & SHAP -> Model Approve Checkpoint -> Score Test Set Once -> Package + Predict`

---

## Architecture & Guarantees

Everything is selected on the training data with cross-validation. The test set is scored once, after I approve the model.

```mermaid
flowchart LR
  U["1. Upload CSV + Goal"] --> V["2. Validate + Split (train_raw / test_raw)"]
  V --> P["3. Fold-Local Prep (Impute + Scale + OneHot)"]
  P --> B["4. Core Benchmark + Optuna Tuning (CV on train_raw)"]
  B --> E["5. OOF Metrics + SHAP + Leaderboard"]
  E --> G{"6. Human Approval Gate"}
  G -- "Pick entry_id / Retrain" --> B
  G -- "Unsupported feedback" --> T["Tavily Advisory"] --> G
  G -- "Approve Winner" --> H["7. Score untouched test_raw ONCE"]
  H --> J["8. Package full_model.joblib + /predict"]
```

- **Zero Test-Set Leakage:** Uploaded CSVs are validated (`.csv` guardrail, Pandera schema, `>=50` rows, `>=2` columns, non-null columns/target, `>=2` rows per class) and split immediately into `train_raw` / `test_raw`. Benchmarking, Optuna tuning, OOF probability cutoff tuning, retries, and model switching run **strictly on `train_raw` inside fold-local pipelines**. Untouched `test_raw` is scored **once** only after human approval locks the winning candidate. Any rerun after final holdout evaluation is tagged **`exploratory`**.
- **Human Model Review (`waiting_deploy_approval` -> `packaged`):** Inspect the CV leaderboard, Validation OOF metrics/charts, and SHAP drivers; pick any row by `entry_id`, retrain with natural-language or typed settings (with Tavily web-search advisory fallback on unsupported requests), or approve to score `test_raw` once and package `full_model.joblib`.
- **Durable Postgres / Supabase Checkpoints & Client-Scoped History:** Run states, LangGraph checkpoints (`PostgresSaver`), portable cross-OS artifacts (`orchestrator_artifacts`), and job/event timelines survive restarts; Recent Runs are scoped per browser `client_id`.

---

## Quickstart (Docker — One Command)

Start **PostgreSQL + FastAPI Backend + Static Frontend** together:
```powershell
docker compose up --build
```
Open `http://127.0.0.1:8000` (health check at `GET /health`). Optional keys in `.env` (`GEMINI_API_KEY`, `TAVILY_API_KEY`) enable LLM feedback routing and Tavily advisory search.

---

## Local Setup (Without Docker)

### 1. Python Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Environment Variables (`.env`)
Create a root `.env` file (never commit real secrets):

```env
GEMINI_API_KEY=your_gemini_key_optional
GEMINI_MODEL=gemini-3.5-flash-lite
TAVILY_API_KEY=your_tavily_key_optional
DATABASE_URL=postgresql://postgres:your_password@localhost:5432/ml_orchestrator
MPLBACKEND=Agg
```

- **Offline Mode:** `GEMINI_API_KEY` and `TAVILY_API_KEY` are optional. When omitted, deterministic fallbacks run cleanly without external API calls.
- **Database:** `DATABASE_URL` accepts both `postgresql://` and `postgres://`. When omitted locally, runs fall back to in-memory `MemorySaver` (not persistent across restarts).

### 3. Run Locally
```powershell
cd backend
..\.venv\Scripts\uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser. Verify health at `GET /health`.

---

## Cloud Deployment (Render + Vercel + Supabase)

1. **Supabase Postgres (External Database):**
   - In Supabase: **Connect -> URI -> Method: Session pooler** (port `5432`, e.g. `aws-0-<region>.pooler.supabase.com:5432`, with `?sslmode=require`).
   - Do **not** use Direct connection (IPv6-only on free tier) or Transaction pooler (`6543`, incompatible with `PostgresSaver`).
2. **Render Web Service (`ml-experiment-orchestrator`):**
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
   - **Env Vars:** `PYTHON_VERSION=3.10.11`, `MPLBACKEND=Agg`, `GEMINI_MODEL=gemini-3.5-flash-lite`, `GEMINI_API_KEY`, `TAVILY_API_KEY`, `DATABASE_URL` (= Supabase Session pooler URI, port `5432`).
3. **Vercel Static Frontend:**
   - Ensure `window.ORCHESTRATOR_API_BASE` in `frontend/config.js` points to your Render URL (`https://ml-experiment-orchestrator.onrender.com`).
   - Import repo in Vercel with **Root Directory** = `frontend`, **Framework Preset** = `Other`, and empty Build/Output settings.

---

## Metrics & Limits

- **Validation Metrics (`val_metrics`):** Out-of-fold (OOF) CV estimates on `train_raw` used for ranking, threshold selection, retries, and human review before holdout evaluation.
- **Final Holdout Metrics (`test_metrics`):** Computed **once** on untouched `test_raw` after human approval locks the winning candidate and preprocessing pipeline.
- **Limits:**
  - Minimum **50 rows**, **>=2 columns**, no 100%-null columns, and **>=2 distinct values** (with `>=2` samples per class for stratified splitting/CV).
  - Non-predicting clustering algorithms (`AgglomerativeClustering`) are marked `benchmark_only` and cannot be packaged for `/predict`.
  - Render Free Tier spins down web containers after ~15 minutes of inactivity (first request takes ~30–60s to wake) and caps RAM at 512 MB. Large files (>12 MB artifact size) are skipped from Postgres blob backup.
  - Packaging produces a local `full_model.joblib` inference bundle (`status = "packaged"`) served via `/api/runs/{run_id}/predict`; it is not an external Kubernetes/microservice deploy.

---

## Smoke Tests & CI
GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the full offline `pytest` suite automatically on every push and pull request.

Run locally in offline mode:
```powershell
cd backend
$env:GEMINI_API_KEY=' '; $env:TAVILY_API_KEY=' '; $env:DATABASE_URL=' '
..\.venv\Scripts\python.exe -m pytest app/tests/ -q
```
