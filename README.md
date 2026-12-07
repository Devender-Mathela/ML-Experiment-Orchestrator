# ML Experiment Orchestrator

## What it does
An agentic, human-in-the-loop tabular ML workflow that takes a raw CSV from data validation and cleaning through cross-validated model tuning, explainability, and local inference packaging.
Every preprocessing decision and model selection runs with human checkpoints so there is zero test-set leakage before final approval.

**Flow:** `Upload CSV -> Validate and profile -> Review cleaning plan (human check 1) -> Clean + split + train preview -> Cross-validated training and tuning on train data -> Review model (human check 2 and 3) -> Score test set once -> Package`

---

## Architecture & Guarantees

Everything is selected on the training data with cross-validation. The test set is scored once, after I approve the model.

- **Zero Test-Set Leakage:** Raw data is cleaned with split-safe canonical rules and split into `train_raw` / `test_raw`. Benchmarking, Optuna tuning, OOF probability cutoff selection, retries, and manual model switching run **strictly on `train_raw` inside fold-local pipelines** (`PlanPreprocessor` + optional `SMOTE` inside each CV fold). Untouched `test_raw` is evaluated **once** only after human approval locks the winning model, params, and preprocessing. Any retraining after final holdout evaluation is explicitly tagged **`exploratory`**.
- **3 Human-in-the-Loop Checkpoints:**
  1. **Pre-Transform Plan Review (`waiting_approval`):** Review quality score, Plotly EDA, `ydata-profiling` HTML, canonical text lists, and cleaning plan. Submit natural-language feedback or typed overrides, or approve directly.
  2. **Post-Cleaning Handoff (`done`):** Inspect before/after diff, train/test split counts, and downloadable Phase 1B preview exports (`X_train_ready`, `X_test_ready`, `prep_pipeline`, `run_log`), then launch Phase 2.
  3. **Model Review & Packaging Gate (`waiting_deploy_approval` -> `packaged`):** Inspect the CV leaderboard, Validation OOF metrics/charts, and SHAP drivers; request changes via LLM tool-calling or manually pick a leaderboard candidate before locking the model, running final untouched holdout evaluation once, and packaging `full_model.joblib` for local inference.
- **Durable Postgres / Supabase Checkpoints & Artifacts:** Run states, LangGraph checkpoints (`PostgresSaver`), portable artifact blobs (`orchestrator_artifacts`), and job/event timelines (`orchestrator_jobs`, `orchestrator_events`) survive container restarts.

---

## Local Setup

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
  - Minimum **50 rows**, **>=2 columns**, and **>=2 distinct values** (with `>=2` samples per class for stratified splitting/CV).
  - Non-predicting clustering algorithms (`AgglomerativeClustering`) are marked `benchmark_only` and cannot be packaged for `/predict`.
  - Render Free Tier spins down web containers after ~15 minutes of inactivity (first request takes ~30–60s to wake) and caps RAM at 512 MB. Large files (>12 MB artifact size) are skipped from Postgres blob backup.
  - Packaging produces a local `full_model.joblib` inference bundle (`status = "packaged"`) served via `/api/runs/{run_id}/predict`; it is not an external Kubernetes/microservice deploy.

---

## Smoke Tests
Run all automated tests cleanly in offline mode:
```powershell
cd backend
$env:GEMINI_API_KEY=''; $env:TAVILY_API_KEY=''; $env:DATABASE_URL=''
..\.venv\Scripts\python.exe -m pytest app/tests/ -v
```
