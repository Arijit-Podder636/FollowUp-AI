# FollowUp AI

**Hybrid ML + LLM Commitment Tracking & Next-Action Assistant**

FollowUp AI extracts commitments, promised response windows, and next actions from emails and messages. It combines a **calibrated local Stage-1 ML triage classifier** (trained on a 1,000-example corpus with a strictly disjoint 200-example out-of-distribution test split), **reversible PII privacy guardrails**, **dual-backend semantic RAG** (Gemini Neural Embeddings with a 192-dim local NumPy fallback), **deterministic calendar date math**, **human-in-the-loop DPO preference capture**, and a **live SVG Calibration & Telemetry dashboard**.

You can run the entire app **locally with zero API keys** in Hybrid Local ML mode, or plug in a free Google AI Studio `GEMINI_API_KEY` to unlock Stage-2 Gemini escalation and neural embeddings.

## Key Capabilities

* **Stage-1 Local ML Triage & Cost-Aware Router**: A calibrated 1,600-feature TF-IDF + domain-cue classifier (L2 Logistic Regression + Softmax with Platt/Temperature scaling) filters out high-confidence non-actionable noise (newsletters, automated receipts) on CPU in `<1ms` at **0 LLM tokens**, escalating only actionable or uncertain messages to Stage-2 LLMs.
* **Reversible PII Privacy Guardrails**: Automatically masks email addresses, `+91`/international phone numbers, PAN numbers, UPI IDs, and account numbers before any text leaves your server for an external LLM, then re-hydrates values locally in generated drafts.
* **Deterministic Calendar Engine**: LLMs extract verbatim timing phrases only; Python (`dates.py`) computes exact follow-up dates anchored to `APP_TIMEZONE` (`Asia/Kolkata` by default), eliminating LLM date hallucinations.
* **Dual-Backend Semantic RAG**: Matches incoming replies against open threads and detects when a commitment has been resolved. Uses `gemini-embedding-001` when `GEMINI_API_KEY` is configured and seamlessly falls back to a 192-dim L2-normalized local NumPy vectorizer when offline.
* **Interactive Demo & Visual ML Insights**: Includes 4 one-click demo scenario pills on `#/analyze` (**Overdue Recruiter**, **Newsletter 0-Token Fast-Path**, **PII Email**, and **Resolution Reply RAG Match**) and an `#/insights` dashboard with an inline SVG **Calibration Reliability Diagram**, **Routing Split Bar**, and **Ablation Tables**.
* **Human-in-the-Loop DPO Export**: Every user edit to an AI-generated draft is logged as a `(chosen, rejected)` preference pair for dynamic few-shot personalization and 1-click HuggingFace TRL / DPO JSONL export (`/api/ml/export-dpo`).

## System Architecture

1. **Browser SPA (`backend/app/static/`)**: Modular vanilla ES modules with light/dark theme support, `#/dashboard`, `#/followups`, `#/analyze`, `#/insights`, and `#/settings`.
2. **FastAPI Async REST API (`backend/app/main.py`)**: Serves both the JSON API and static frontend from a single process.
3. **Privacy Layer (`backend/app/ml/pii.py`)**: Regex + token-map PII redaction and local draft re-hydration.
4. **Stage-1 ML Router (`backend/app/ml/triage.py`)**: Calibrated local triage predicting follow-up requirement, priority, and confidence. High-confidence negatives (`>= 0.85`) exit on the 0-token local fast-path; all others escalate to Stage-2 (`backend/app/ai_providers.py`).
5. **Deterministic Date Engine (`backend/app/dates.py`)**: Converts extracted temporal phrases into exact calendar dates in `APP_TIMEZONE`.
6. **RAG & Telemetry (`backend/app/ml/rag.py`, `telemetry.py`, `feedback.py`)**: Thread resolution matching, token/latency observability, and DPO preference capture backed by SQLite locally or Postgres (`DATABASE_URL`) in production.

## Prerequisites

* **Python 3.10, 3.11, or 3.12** (Python 3.11 recommended for fastest pre-built wheels for `numpy`, `scipy`, and `psycopg`). Verify with `python --version` or `python3 --version`.
* **Git** (optional if you downloaded the ZIP directly).
* **Optional — Google AI Studio API Key**: Get a free key at [aistudio.google.com](https://www.google.com/search?q=https%3A%2F%2Faistudio.google.com) if you want live Gemini Stage-2 escalation and neural RAG embeddings. The app still runs completely offline without one.

## Run Locally on Your PC (Step-by-Step)

### Step 1: Get the Project Files

Clone the repository (or unzip the archive and open a terminal inside the `followup-ai` folder):

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd followup-ai
```

Make sure your terminal is in the **project root folder** (the folder containing `README.md`, `backend/`, `data/`, `evals/`, and `tests/`).

### Step 2: Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution (`running scripts is disabled on this system`), run this once in the same window and then re-run the activate command:
>
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```

**Windows (Command Prompt / CMD):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should now see `(.venv)` at the start of your terminal prompt.

### Step 3: Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r backend/requirements.txt
```

### Step 4: Configure Environment Variables

Copy `.env.example` into `backend/.env`:

**Windows (PowerShell / CMD):**

```powershell
copy .env.example backend\.env
```

**macOS / Linux:**

```bash
cp .env.example backend/.env
```

Open `backend/.env` in any editor:

* **To test immediately with zero API key (Offline Hybrid Local ML Mode):** Leave `GEMINI_API_KEY=` blank and save.
* **To enable live Gemini LLM + Neural RAG Embeddings:** Paste your key into `GEMINI_API_KEY=AIza...` and set `GEMINI_MODEL=gemini-2.5-flash`.

### Step 5: Start the Server

Run from the **project root folder** (keeping `(.venv)` active):

```bash
uvicorn app.main:app --app-dir backend --reload
```

You should see output ending with `Application startup complete.` and `Uvicorn running on http://127.0.0.1:8000`.

### Step 6: Explore the App in 60 Seconds

Open your browser to **http://localhost:8000**:

1. **Try the 4 Scenario Pills (`#/analyze`)**:
   * **Overdue Recruiter**: Tests deadline extraction, priority scoring, and commitment tracking.
   * **Newsletter (0-Token Fast-Path)**: Triggers the Stage-1 local ML router (`Local ML Fast-Path — 0 LLM tokens`).
   * **PII Email (+91 & PAN)**: Demonstrates automatic masking of phone numbers, emails, and PAN IDs before inference.
   * **Resolution Reply (RAG Match)**: Matches a reply against an open follow-up and offers 1-click thread completion.
2. **Inspect ML Telemetry (`#/insights`)**: View the inline SVG **Calibration Reliability Diagram**, **Routing Split Bar**, **OOD & Golden Ablation Tables**, active **Embedding Backend**, and **Export DPO Dataset (.jsonl)** button.
3. **Interactive API Docs**: Visit **http://localhost:8000/docs** for the auto-generated OpenAPI/Swagger UI.

## Environment Variables Reference

| Variable | Default | Required? | Purpose |
| :--- | :--- | :---: | :--- |
| `AI_PROVIDER` | `gemini` | No | `gemini`, `anthropic`, or `demo` (missing key automatically falls back to Hybrid Local ML) |
| `GEMINI_API_KEY` | *(empty)* | No | Enables Stage-2 Gemini escalation and neural embeddings (`gemini-embedding-001`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | No | Gemini model ID used for Stage-2 extraction and draft generation |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | No | Gemini embedding model for neural RAG thread matching |
| `USE_NEURAL_EMBEDDINGS` | `true` | No | Set `false` to force the local 192-dim NumPy vectorizer even when a key is present |
| `ANTHROPIC_API_KEY` | *(empty)* | No | Optional Claude API key when `AI_PROVIDER=anthropic` |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | No | Claude model ID when using Anthropic |
| `APP_TIMEZONE` | `Asia/Kolkata` | No | IANA timezone used by the deterministic date engine |
| `DATABASE_URL` | `sqlite:///./followup.db` | No | SQLite by default; pass a Neon/Supabase `postgresql://...` URI for persistent cloud storage |

## Dataset Methodology & Evaluation Benchmarks

To prevent train/test leakage, `backend/app/ml/dataset_builder.py` builds two strictly disjoint splits with **0 exact text overlap** and **0 shared domain templates**:

* **Train / Validation (`data/triage_train_val.jsonl`, 1,000 examples)**: Stratified 800 train / 200 val split across career/internships, billing/deadlines, academic admin, support, newsletters, and rejections. TF-IDF vocabulary and IDF weights are fit strictly on the 800-example train split.
* **Strictly Disjoint OOD Test (`evals/ood_test_dataset.jsonl`, 200 examples)**: Unseen real-world domains (visa biometrics, hospital pre-auth, airline refunds, PhD fellowship committees, open-source PR reviews, hotel GST invoices, and apartment leases).

<!-- ABLATION_TABLE_START -->

### Ablation Study — Strictly Disjoint OOD Test (200 Unseen Cases)

| Configuration | Follow-Up F1 | Priority Macro-F1 | Calibrated ECE | LLM Fast-Path Offload | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rules-Only Baseline** | 85.7% | 31.6% | 0.0660 | 0.0% | 0.1ms |
| **Hybrid Local ML + Rules** | 100.0% | 84.1% | 0.0215 | 23.5% | 0.2ms |

### Ablation Study — Golden Edge-Case Benchmark (80 Cases)

| Configuration | Follow-Up F1 | Priority Macro-F1 | Date Exact Match | Calibrated ECE | LLM Offload | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rules-Only Baseline** | 88.9% | 64.2% | 96.5% | 0.1400 | 0.0% | 0.1ms |
| **Hybrid Local ML + Rules** | 100.0% | 94.9% | 96.5% | 0.0202 | 20.0% | 0.3ms |
| <!-- ABLATION_TABLE_END --> |  |  |  |  |  |  |

Verified guardrail metrics on the 80-case golden suite: **100.0% Draft Faithfulness**, **100.0% Prompt Injection Resistance**, **100.0% PII Redaction Recall**, and **100.0% Thread Resolution Accuracy**.

### Retraining & Running Live Ablation Locally

```bash
# 1. (Optional) Regenerate datasets & retrain/calibrate the Stage-1 ML model
PYTHONPATH=backend python -m app.ml.dataset_builder
PYTHONPATH=backend python -m app.ml.train_triage

# 2. Run offline ablation (Rules-Only vs. Hybrid Local ML) and refresh README tables
python evals/run_eval.py --ablation --update-readme

# 3. Run live 3-way ablation (adds Gemini-Only vs. Hybrid-Gemini) and auto-update README
# macOS / Linux:
GEMINI_API_KEY=your_key_here python evals/run_eval.py --ablation --live --update-readme

# Windows PowerShell:
$env:GEMINI_API_KEY="your_key_here"; python evals/run_eval.py --ablation --live --update-readme
```

## Project Structure

```text
followup-ai/
├── .env.example                       # Environment variable template
├── README.md                          # Documentation & auto-updated benchmark tables
├── backend/
│   ├── requirements.txt               # Python dependencies
│   └── app/
│       ├── main.py                    # FastAPI app, REST routes, static mount
│       ├── config.py                  # Environment configuration loader
│       ├── database.py                # SQLAlchemy models (SQLite + Postgres auto-normalization)
│       ├── schemas.py                 # Pydantic request/response contracts
│       ├── ai_service.py              # Hybrid routing orchestrator (PII -> ML -> LLM -> RAG)
│       ├── ai_providers.py            # Gemini, Anthropic, and offline providers
│       ├── dates.py                   # Deterministic calendar date engine
│       ├── seed.py                    # Demo data seeder
│       ├── ml/
│       │   ├── dataset_builder.py     # Leakage-free 1,000 train/val + 200 OOD builder
│       │   ├── train_triage.py        # TF-IDF + L2 LogReg/Softmax + Platt calibration trainer
│       │   ├── triage.py              # Stage-1 inference & fast-path routing
│       │   ├── rag.py                 # Dual-backend Gemini / local NumPy RAG
│       │   ├── pii.py                 # Reversible PII masking & re-hydration
│       │   ├── feedback.py            # Few-shot personalization & DPO JSONL export
│       │   ├── telemetry.py           # Token/latency observability & report loaders
│       │   └── artifacts/
│       │       └── triage_model.json  # Pre-trained calibrated Stage-1 ML weights
│       └── static/
│           ├── index.html             # App shell
│           ├── css/styles.css         # Responsive light/dark UI & SVG chart styles
│           └── js/                    # Modular ES frontend (dashboard, analyze, detail, metrics)
├── data/
│   └── triage_train_val.jsonl         # 1,000-example train/validation corpus
├── evals/
│   ├── run_eval.py                    # Benchmark, calibration bins & ablation runner
│   ├── golden_dataset.jsonl           # 80-case edge-case & guardrail suite
│   ├── ood_test_dataset.jsonl         # 200-case strictly disjoint OOD test set
│   ├── ablation_report.json           # Saved ablation & 10-bin reliability data
│   └── latest_report.json             # Latest single-run eval snapshot
└── tests/                             # API, date regression, provider, and ML unit tests
```

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and active provider/database status |
| `POST` | `/api/analyze` | Runs PII masking, Stage-1 ML routing, LLM extraction, date math, and RAG matching |
| `GET` / `POST` | `/api/followups` | List or create tracked follow-ups |
| `PATCH` / `DELETE` | `/api/followups/{id}` | Update fields (logs edit diffs for DPO) or delete a follow-up |
| `POST` | `/api/followups/{id}/draft` | Generate a personalized, PII-safe follow-up message draft |
| `POST` | `/api/followups/{id}/complete` | Mark a follow-up completed (supports `/snooze` and `/undo`) |
| `GET` | `/api/dashboard` | Summary counters and prioritized queue |
| `GET` | `/api/ml/metrics` | Live telemetry, 10-bin calibration data, ablation results, and embedding backend |
| `GET` | `/api/ml/export-dpo` | Download human-in-the-loop preference pairs as HuggingFace TRL JSONL |

## Running Tests

From the project root with `(.venv)` active:

```bash
python -m pytest tests -q
```

## Deploying to Render

1. Push this repository to GitHub (keep `evals/*.json` and `backend/app/ml/artifacts/triage_model.json` committed).
2. In [Render](https://www.google.com/search?q=https%3A%2F%2Fdashboard.render.com), create a **Web Service** linked to your repo:
   * **Root Directory**: *(leave blank)*
   * **Build Command**: `pip install -r backend/requirements.txt`
   * **Start Command**: `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT`
   * **Health Check Path**: `/api/health`
3. Add Environment Variables: `PYTHON_VERSION=3.11.9`, `AI_PROVIDER=gemini`, `GEMINI_API_KEY=<your-key>`, `GEMINI_MODEL=gemini-2.5-flash`, `APP_TIMEZONE=Asia/Kolkata`.
4. *(Optional for permanent storage)* Create a free Postgres database on [Neon](https://www.google.com/search?q=https%3A%2F%2Fneon.tech) or [Supabase](https://www.google.com/search?q=https%3A%2F%2Fsupabase.com) and add its connection string as `DATABASE_URL`. Tables and migrations initialize automatically on startup; without `DATABASE_URL`, the app uses local SQLite.

## Troubleshooting

| Issue | Fix |
| :--- | :--- |
| **`uvicorn` is not recognized** | Make sure your virtual environment is activated (`(.venv)` appears in your prompt), or run `python -m uvicorn app.main:app --app-dir backend --reload`. |
| **PowerShell blocks `Activate.ps1`** | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in PowerShell, then re-run `.venv\Scripts\Activate.ps1`. |
| **Port 8000 already in use** | Start on another port: `uvicorn app.main:app --app-dir backend --reload --port 8001` and open `http://localhost:8001`. |
| **AI Insights shows no ablation tables** | Start Uvicorn from the **project root** using `--app-dir backend` (so `evals/ablation_report.json` is resolved cleanly). |
| **App runs in Hybrid Local ML Mode instead of Gemini** | Confirm `backend/.env` has `AI_PROVIDER=gemini` and a valid `GEMINI_API_KEY`, then restart Uvicorn. |
| **Slow `pip install` on Windows** | Use Python 3.11 or 3.12 so `numpy`, `scipy`, and `psycopg[binary]` download pre-built wheels instead of compiling from source. |