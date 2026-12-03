# DriftGuard

**An Explainable Framework for ML Model Drift Detection and Adaptive Retraining**

MCA Major Project — Machine Learning · Research · Full-Stack Web Development

> **Status: complete (version 1.0.0).**
> - **Built:** all twelve development phases.
> - **Tested:** 341 backend tests pass with 96 % line coverage. A real-browser run of the whole
>   workflow (17 steps) passed, and data was confirmed to persist across a backend restart.
> - **Not included:** results on real-world data (OpenML Electricity). The build environment had no
>   internet access, so these must be generated on your machine; see
>   [Research methodology](#research-methodology). Nothing in this project is invented.

---

## Contents

1. [Abstract](#abstract) · [Problem statement](#problem-statement) · [Objectives](#objectives)
2. [Existing system](#existing-system) · [Proposed system](#proposed-system) · [Features](#features)
3. [System architecture](#system-architecture) (architecture, data flow, use case, sequence and ER diagrams)
4. [Technology stack](#technology-stack) · [Folder structure](#folder-structure)
5. [Installation](#installation) · [Backend setup](#backend-setup) · [Frontend setup](#frontend-setup) · [Database setup](#database-setup)
6. [Execution instructions](#execution-instructions) · [API documentation](#api-documentation) · [Testing](#testing)
7. [Research methodology](#research-methodology) · [Dataset details](#dataset-details)
8. [Limitations](#limitations) · [Future enhancements](#future-enhancements) · [Documentation index](#documentation-index)

---

## Abstract

Machine-learning models are trained on historical data, but the data they see after deployment
keeps changing. When incoming data stops looking like the training data (**data drift**), or the
relationship between inputs and outcomes changes (**concept drift**), a model can silently become
less accurate.

DriftGuard is a web application that monitors an already-trained scikit-learn model:
- It compares new data with reference data, using per-feature statistical tests (Kolmogorov–Smirnov
  and chi-square, with Holm correction) together with the Population Stability Index (PSI) and a
  multivariate domain-classifier check.
- It analyses how the model's predictions have shifted.
- It measures performance with bootstrap confidence intervals, but only when true labels are
  available.
- It combines all this evidence in a transparent rule engine, which recommends **Monitor**,
  **Investigate** or **Retraining Recommended** and explains why.
- When retraining is justified, it trains a candidate model on leak-free data splits and compares
  it fairly with the existing model. The replacement is never applied without human approval.

The project also includes a research framework. It compares no retraining, periodic retraining,
and persistence-based drift-triggered retraining on controlled synthetic drift streams, with
ablations and paired confidence intervals.

The results are mixed, and they are reported as such:
- The persistence strategy avoided unnecessary updates under benign drift.
- It matched or beat periodic retraining in most harmful-drift scenarios, with fewer updates.
- It missed a small concept drift that periodic retraining caught.

## Problem statement

Organisations deploy ML models and assume they stay accurate. In practice:

- Input data changes over time: new customer groups, seasons, sensors, or policies.
- Labels (the true outcomes) often arrive late or never, so accuracy cannot always be measured.
- A statistically detectable change is not necessarily a harmful one. Retraining on every alarm
  wastes resources and can make a model worse.
- Retraining that is done carelessly can leak test data into training, which makes a new model
  look better than it really is.
- Automatic model replacement removes human accountability.

**The problem addressed:** build a system that detects and *explains* drift, separates "the data
changed" from "the model got worse", recommends a proportionate action, and supports safe, fair,
human-approved retraining. Then evaluate when drift-triggered retraining is actually better than
the simple alternatives.

## Objectives

1. Accept a trained scikit-learn model (`.joblib`), reference data and new data, and validate them
   thoroughly.
2. Detect drift per feature, with statistical tests and effect sizes that control false alarms
   across many features.
3. Analyse prediction behaviour without using labels.
4. Evaluate performance degradation with uncertainty, only when labels exist.
5. Produce one explainable recommendation, with the evidence and the rules that led to it.
6. Train and compare candidate models without data leakage, and require human approval, with
   versioning and rollback.
7. Store everything in a database, and generate PDF/JSON reports and prediction CSVs.
8. Run reproducible experiments comparing retraining strategies, and report them honestly with a
   literature review.

## Existing system

How drift is usually handled, and the gaps DriftGuard addresses:

| Existing practice | Gap |
|---|---|
| **No monitoring:** the model is deployed and forgotten | Degradation is discovered late, often by users |
| **Periodic retraining** on a fixed schedule | Simple and strong for accuracy, but retrains even when nothing changed, and cannot explain *why* a model changed |
| **Dashboards of raw metrics**, or single drift scores such as PSI alone | Many features means many false alarms; no statistical control; no link between drift and actual performance |
| **Open-source drift libraries** (detectors such as DDM, ADWIN and Page–Hinkley, and report generators) | They detect *that* something changed, but leave the decision and the safe retraining workflow to the user |
| **Automatic "retrain on alarm" pipelines** | Retrain too often, can replace a good model with a worse one, and give no human checkpoint |

The literature (see `research/literature_review/literature_review.md`) shows that periodic
retraining is a strong accuracy baseline. Drift-triggered retraining tends to win on cost (fewer
updates) and under recurring drift.

## Proposed system

DriftGuard adds an **explainable decision layer** and a **safe retraining workflow** on top of
established statistics:

- **Evidence from several angles:** input drift, prediction shift, performance (when labels
  exist), drift history (persistence), and data quality.
- **Statistical discipline:**
  - Holm correction across features.
  - Drift is declared only when a change is both *significant* and *practically large*
    (PSI ≥ 0.10).
  - Bootstrap confidence intervals for performance change, plus a practical tolerance.
- **Transparent rules:** 11 documented rules (R1–R3 for retraining, I1–I8 for investigation)
  produce one recommendation, and the full rule trace is shown.
- **Safe retraining:**
  - The test split is locked away first.
  - Candidates are chosen on a validation split.
  - The existing and candidate models are compared on the same test rows with a paired bootstrap.
  - Three acceptance criteria must pass.
  - Replacement needs explicit approval. The old version is archived, can be rolled back, and
    every action is recorded in an audit log.
- **Research:** a controlled comparison of retraining strategies, with ablations, run in the same
  codebase.

## Features

| Area | What you can do |
|---|---|
| Models | Upload a trusted `.joblib` model (Pipeline or estimator); inspect estimator, features, classes; version history; approve / reject candidates; roll back; audit log |
| Datasets | Upload reference / new CSVs; automatic profiling and validation (15 example files show every rule) |
| Analysis | 7-step wizard; labels optional; per-run threshold overrides |
| Drift | KS (numeric) and chi-square (categorical) tests with Holm correction; PSI; Cramér's V; drift status per feature and for the dataset; multivariate AUC check; distribution charts |
| Predictions | Output distribution shift, class shares, confidence analysis, extreme-prediction warnings — without labels |
| Performance | Classification (accuracy, precision, recall, macro F1, ROC-AUC, confusion matrix) and regression (MAE, RMSE, R², bias); bootstrap CI; statuses from *Degradation Confirmed* to *Improved*; *Not Evaluated* when labels are missing |
| Recommendation | Monitor / Investigate / Retraining Recommended with priority, reasons, evidence, next actions, risks and rule trace |
| Retraining | Leak-free splits (random or chronological), several algorithms, new-only vs combined data, paired-bootstrap comparison, backward-compatibility check, acceptance criteria |
| Reports | 8-section PDF (with charts) and JSON report for every analysis, including failed ones; predictions CSV; command-line export |
| Research | Experiment runner and results viewer comparing 5 strategies; literature review |
| Operations | Dashboard with real database counts, history with filters, validated settings, health check |

---

## System architecture

### Architecture diagram

```mermaid
flowchart TB
    user(["User — ML engineer / analyst"])

    subgraph FE["Frontend — React 19 + Vite (port 5173)"]
        pages["Pages<br/>Dashboard · Models · Datasets · New Analysis · Results<br/>Retraining · Experiments · History · Settings"]
        client["services/api.js (Axios)"]
        pages --> client
    end

    subgraph BE["Backend — FastAPI (port 8000)"]
        routers["API routers<br/>health · models · datasets · analyses · retraining<br/>experiments · dashboard · settings"]
        services["Services<br/>analysis · model · dataset · retraining<br/>report (JSON) · pdf_report (PDF) · experiment · settings"]
        ml["ML engine (app/ml) — pure Python, no web or database code<br/>validation & model loading · drift detection & statistics<br/>prediction analysis · performance evaluation · recommendation engine<br/>retraining · model comparison · model lifecycle · experiments · real data"]
        routers --> services --> ml
    end

    db[("SQLite<br/>storage/driftguard.db · 10 tables")]
    files[("Files<br/>storage/models · storage/datasets · reports/")]
    research[("research/results<br/>experiment outputs")]

    user --> pages
    client -- "HTTP /api — JSON, PDF, CSV" --> routers
    services <--> db
    services <--> files
    services --> research
```

**How the layers divide the work.**
- *API routers* only handle HTTP: input validation and status codes.
- *Services* coordinate the work: they read and write the database and files, and call the ML
  engine.
- The *ML engine* is pure Python with no web or database code. That makes it testable on its own,
  and the command-line scripts and the research experiments reuse it.
- Large results (full analysis JSON, prediction tables, model files) are stored as files. The
  database holds metadata and summaries.

### Data flow diagram

**Level 0 (context):**

```mermaid
flowchart LR
    U(["User"]) -- "model file, reference CSV, new CSV,<br/>settings, approval decisions" --> S["DriftGuard"]
    S -- "validation results, drift / performance findings,<br/>recommendation, reports, candidate comparison" --> U
    OML(["OpenML (optional)"]) -- "Electricity dataset" --> S
```

**Level 1:**

```mermaid
flowchart TB
    U(["User"])
    P1["1. Upload & validate<br/>model and datasets"]
    P2["2. Validate analysis inputs<br/>(compatibility, labels)"]
    P3["3. Detect input drift<br/>(KS / chi-square, PSI, Holm,<br/>domain classifier)"]
    P4["4. Predict & analyse outputs<br/>(features only)"]
    P5["5. Evaluate performance<br/>(only if labels)"]
    P6["6. Recommend<br/>(rule engine)"]
    P7["7. Retrain & compare<br/>(leak-free splits)"]
    P8["8. Approve / reject / roll back"]
    P9["9. Generate reports<br/>(PDF, JSON, CSV)"]
    D1[("D1 Model files")]
    D2[("D2 Dataset files")]
    D3[("D3 Database")]
    D4[("D4 Analysis results")]

    U --> P1
    P1 --> D1
    P1 --> D2
    P1 --> D3
    U -- "choose model, datasets, target" --> P2
    D1 --> P2
    D2 --> P2
    P2 --> P3 --> P4 --> P5 --> P6
    D3 -- "drift history" --> P6
    P6 --> D4
    P6 --> D3
    U -- "request candidate" --> P7
    D4 --> P7
    P7 -- "candidate version" --> D1
    P7 --> D3
    U -- "decision" --> P8
    P8 --> D3
    D3 --> P9
    D4 --> P9
    P9 -- "PDF / JSON / CSV" --> U
```

### Use case diagram

Mermaid has no native use-case diagram, so this flowchart uses the same notation: actors on the
outside, use cases in ovals, and the system boundary as a box.

```mermaid
flowchart LR
    analyst(["👤 ML engineer /<br/>analyst"])
    approver(["👤 Model owner<br/>(approver)"])
    researcher(["👤 Researcher"])

    subgraph SYS["DriftGuard"]
        uc1(["Upload model"])
        uc2(["Upload reference / new data"])
        uc3(["Run drift analysis"])
        uc4(["View results & explanations"])
        uc5(["Download report / predictions"])
        uc6(["Train candidate model"])
        uc7(["Approve or reject candidate"])
        uc8(["Roll back to earlier version"])
        uc9(["Configure thresholds"])
        uc10(["View history & dashboard"])
        uc11(["Run retraining experiments"])
        uc12(["View experiment results"])
        uc13(["Validate inputs"])
    end

    analyst --- uc1 & uc2 & uc3 & uc4 & uc5 & uc6 & uc9 & uc10
    approver --- uc7 & uc8 & uc4
    researcher --- uc11 & uc12
    uc3 -. "«include»" .-> uc13
    uc1 -. "«include»" .-> uc13
    uc6 -. "«extend» (only if labels)" .-> uc3
```

### Sequence diagram — analysis, retraining and approval

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as React frontend
    participant API as FastAPI
    participant AS as Analysis service
    participant ML as ML engine
    participant DB as SQLite + files

    U->>FE: Choose model, reference, new data, target
    FE->>API: POST /api/analyses
    API->>AS: run_analysis()
    AS->>DB: load model version + datasets
    AS->>ML: validate inputs
    alt inputs invalid
        ML-->>AS: errors
        AS->>DB: save analysis (status = invalid)
        API-->>FE: 422 + validation report
    else inputs valid
        AS->>ML: detect_drift(reference, new)
        AS->>ML: predict (features only) + prediction analysis
        opt labels available
            AS->>ML: evaluate_performance (bootstrap CI)
        end
        AS->>DB: read drift history
        AS->>ML: recommend(evidence, history)
        AS->>DB: save analysis, drift + performance rows, result file
        API-->>FE: 201 analysis summary
    end
    FE-->>U: Results page (recommendation + evidence)

    U->>FE: Train candidate (Retraining Center)
    FE->>API: POST /api/analyses/{id}/retrain
    API->>ML: split test first → select on validation → refit → paired bootstrap
    ML-->>API: comparison + decision
    API->>DB: save candidate version (status = candidate)
    FE-->>U: Comparison shown, active model unchanged

    U->>FE: Approve (confirm = true)
    FE->>API: POST /api/models/{m}/versions/{v}/approve
    API->>DB: candidate → active, old → archived, audit log entry
    FE-->>U: New version active (rollback available)
```

### Database ER diagram

```mermaid
erDiagram
    models ||--o{ model_versions : "has versions"
    models ||--o{ datasets : "linked reference data"
    models ||--o{ analyses : "is analysed in"
    models ||--o{ audit_log : "has actions"
    models ||--o{ retraining_records : "is retrained in"
    model_versions ||--o{ analyses : "version used"
    datasets ||--o{ analyses : "reference dataset"
    datasets ||--o{ analyses : "new dataset"
    analyses ||--o{ drift_results : "per feature"
    analyses ||--o{ performance_results : "per metric"
    analyses ||--o{ retraining_records : "starts"
    model_versions ||--o{ retraining_records : "existing / candidate"

    models {
        string id PK
        string name
        string task_type "classification | regression"
        datetime created_at
    }
    model_versions {
        string id PK
        string model_id FK
        int version_number
        string status "active | candidate | archived | rejected"
        string source "upload | retraining"
        string stored_name
        string sha256
        string estimator
        json info
        string approved_by
        datetime approved_at
    }
    datasets {
        string id PK
        string kind "reference | new"
        string name
        int n_rows
        int n_columns
        json column_types
        string validation_status
        string model_id FK
    }
    analyses {
        string id PK
        string model_id FK
        string model_version_id FK
        string reference_dataset_id FK
        string new_dataset_id FK
        string target
        string status "completed | invalid | failed"
        string drift_status
        string performance_status
        string recommendation
        string priority
        json config
        string result_file
        datetime created_at
    }
    drift_results {
        int id PK
        string analysis_id FK
        string feature
        string test
        float statistic
        float adjusted_p_value
        float psi
        string status
    }
    performance_results {
        int id PK
        string analysis_id FK
        string metric
        float reference_value
        float new_value
        float relative_change
        bool is_primary
    }
    retraining_records {
        string id PK
        string analysis_id FK
        string model_id FK
        string existing_version_id FK
        string candidate_version_id FK
        string decision
        string data_strategy
        float existing_value
        float candidate_value
    }
    experiment_runs {
        string id PK
        string name
        string status "running | completed | failed"
        json config
        json summary
        float duration_seconds
    }
    audit_log {
        int id PK
        string model_id FK
        string version_id
        string action
        string actor
        json details
        datetime created_at
    }
    app_settings {
        string key PK
        json value
        datetime updated_at
    }
```

`experiment_runs` and `app_settings` are standalone tables. The full column list is in
`backend/app/database/models.py`.

---

## Technology stack

| Layer | Tools | Why |
|---|---|---|
| Frontend | React 19, Vite 8, Tailwind CSS 4, React Router 7, Axios, Recharts 3, Lucide React | Component-based UI, fast dev server, consistent styling, charts |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic 2 | Typed request validation, automatic API docs, async server |
| ML / data | scikit-learn 1.9, pandas 3, NumPy 2, SciPy, joblib | Models, statistics (KS, chi-square, t-distribution), data handling |
| Database | SQLite + SQLAlchemy 2 | Zero-install relational database; ORM with foreign keys |
| Reports | ReportLab (PDF), JSON, CSV | Pure-Python PDF with vector charts |
| Testing | pytest, FastAPI TestClient (httpx), pypdf; Playwright for browser checks during development | Unit, API, integration and PDF-content tests |

Exact versions are pinned in `backend/requirements.txt` and `frontend/package.json`.

## Folder structure

```
DriftGuard_New/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app: CORS, error handlers, routers, start-up
│   │   ├── api/                    # HTTP endpoints (one file per area)
│   │   ├── core/                   # config.py (settings, .env), errors.py (error → HTTP status)
│   │   ├── database/               # engine/session, 10 SQLAlchemy tables
│   │   ├── ml/                     # ML engine — no web/database code
│   │   │   ├── synthetic_data.py   baseline_training.py   model_loader.py
│   │   │   ├── data_validation.py  preprocessing.py       validation_report.py
│   │   │   ├── drift_statistics.py drift_detection.py     prediction_analysis.py
│   │   │   ├── performance_evaluation.py  recommendation_engine.py
│   │   │   ├── retraining.py       model_comparison.py    model_lifecycle.py
│   │   │   └── experiments.py      real_data.py
│   │   ├── services/               # orchestration: analysis, models, datasets, retraining,
│   │   │                           #   report (JSON), pdf_report (PDF), experiments, settings
│   │   ├── schemas/                # Pydantic request/response models
│   │   └── utils/                  # safe file handling, logging
│   ├── tests/                      # 341 tests (unit, API, integration, reports)
│   ├── requirements.txt  pytest.ini
├── frontend/
│   ├── src/
│   │   ├── pages/                  # one file per screen
│   │   ├── components/             # ui/, drift/, performance/, recommendation/, retraining/, experiments/
│   │   ├── layouts/  hooks/  services/api.js  utils/
│   │   └── App.jsx  main.jsx  index.css
│   ├── package.json  vite.config.js
├── data/
│   ├── sample/                     # synthetic datasets + baseline models + 15 invalid examples
│   ├── experiments/                # generated experiment streams
│   └── real/                       # electricity.csv cache (created when downloaded)
├── research/
│   ├── literature_review/          # literature review and research positioning
│   ├── experiments/                # where the experiment code lives (see README there)
│   └── results/                    # false-alarm simulation, synthetic suite results + interpretation
├── scripts/                        # command-line tools (see Execution instructions)
├── docs/                           # PHASE_1 … PHASE_12_EXPLAINED.md, VIVA_EXPLANATION.md, diagrams/, samples/
├── storage/                        # created at run time: driftguard.db, uploaded models & datasets (git-ignored)
├── reports/                        # created at run time: analysis results, exports (git-ignored)
├── setup.bat  start-backend.bat  start-frontend.bat  generate-and-train.bat
├── .env.example  .gitignore
└── README.md
```

Uploaded models live in `storage/models/`, not in a top-level `models/` folder. That keeps every
user-uploaded file in one controlled directory, separate from the source code, which makes the
path-traversal protection and the `.gitignore` rules simpler.

---

## Installation

**Prerequisites (Windows):**
- Python **3.11**. Check with `py -3.11 --version`.
- Node.js **20.19+ or 22.12+**. Check with `node --version`.
- About 1 GB of disk space for the packages.

**Quick way:**
1. Double-click **`setup.bat`** once. It creates the Python virtual environment, installs the
   backend packages, runs the test suite, and installs the frontend packages.
2. Run **`start-backend.bat`** and **`start-frontend.bat`** in two windows.

## Backend setup

```powershell
cd D:\DriftGuard_New\backend
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                   # optional: should end with "341 passed"
uvicorn app.main:app --reload --port 8000
```

Configuration is optional. To change anything, copy `.env.example` to `.env` (in the project
root) and edit it. Every setting has a safe default and uses the `DRIFTGUARD_` prefix: storage
and reports folders, database URL, upload size limits, CORS origins and environment name. No
secrets are needed, and none are hard-coded.

## Frontend setup

```powershell
cd D:\DriftGuard_New\frontend
npm install
npm run dev                                 # http://localhost:5173
```

In development, Vite forwards `/api` and `/docs` to the backend on port 8000. For a separate
deployment, set `VITE_API_BASE_URL` (for example `http://localhost:8000`) and run `npm run build`.

## Database setup

No manual setup is needed.
- When the backend starts, it creates the SQLite database `storage/driftguard.db` and all 10
  tables if they don't exist (`init_db`). Foreign-key enforcement is switched on for every
  connection.
- **Reset everything:** stop the backend, then delete the `storage/` and `reports/` folders.
- **Use another location:** set `DRIFTGUARD_STORAGE_DIR`, or set `DRIFTGUARD_DATABASE_URL`
  (for example `sqlite:///D:/data/driftguard.db`).
- **Inspect it:** use any SQLite browser (for example *DB Browser for SQLite*). The tables are
  shown in the [ER diagram](#database-er-diagram).
- **Interrupted experiments:** if the server stops while an experiment is running, that run is
  marked *failed* at the next start-up, so it can never block new runs.

---

## Execution instructions

### 1. Start the application

Run `start-backend.bat`, then `start-frontend.bat`. Then open:

| URL | What |
|---|---|
| http://localhost:5173 | DriftGuard web app |
| http://localhost:8000/docs | Interactive API documentation (Swagger UI; loads its page assets from the internet) |
| http://localhost:8000/api/health | Health check (JSON) |

### 2. Walk through a full analysis (about 3 minutes)

1. **Models** → upload `data/sample/regression/baseline_model.joblib` and tick *"I trust this file"*.
2. **Datasets** → upload `data/sample/regression/reference.csv` as **reference** and
   `new_covariate_drift.csv` as **new**.
3. **New Analysis** → choose the model and both datasets, set the target to `energy_kwh`, and run.
4. The **results** show *Retraining Recommended*. Open a feature row to see its distribution, and
   download **Report (PDF)**, **Report (JSON)** or **Predictions CSV**.
5. **Retraining Center** → *Train candidate* → review the comparison → **Approve** (or Reject).
6. **Models** → the version history shows v2 active and v1 archived; *Roll back* is available.
7. Try the opposite cases:
   - `new_stable.csv` without a target gives *Monitor*.
   - Any file in `data/sample/invalid_examples/` gives a clear validation error.
   - The **Research Experiments** page shows the stored experiment results.

### 3. Command-line tools (run from the project folder)

| Command | Purpose |
|---|---|
| `backend\.venv\Scripts\python.exe scripts\generate_sample_data.py` | Regenerate the synthetic datasets (fixed seeds) |
| `... scripts\train_baseline.py` | Retrain the two baseline models |
| `... scripts\make_invalid_examples.py` | Rebuild the 15 invalid example files |
| `... scripts\validate_inputs.py --model … --reference … --new … [--target …]` | Validation report only |
| `... scripts\detect_drift.py --model … --reference … --new …` | Drift report only |
| `... scripts\analyze_model.py --model … --reference … --new … [--target …]` | Full analysis + recommendation in the terminal |
| `... scripts\retrain_model.py --model … --reference … --new … --target …` | Train and compare a candidate |
| `... scripts\simulate_false_alarms.py` | False-alarm experiment: Holm vs no correction |
| `... scripts\run_experiments.py --suite synthetic\|electricity\|all [--quick]` | Retraining-strategy experiments |
| `... scripts\demo_api_workflow.py` | Whole workflow over HTTP (backend must be running) |
| `... scripts\export_report.py [id\|--all]` | Save PDF/JSON/CSV reports to `reports/exports/` |

`generate-and-train.bat` runs the first three in order.

---

## API documentation

All endpoints are under `/api`. Errors return JSON in the form `{"code": "...", "detail": "..."}`,
with no internal paths or stack traces. The interactive documentation, where you can try every
endpoint, is at **http://localhost:8000/docs**.

| Method | Endpoint | Purpose | Main responses |
|---|---|---|---|
| GET | `/api/health` | Service, database and storage status; library versions | 200 |
| POST | `/api/models/upload` | Upload a trusted `.joblib` (multipart: `file`, `name`, `description`, …); a second upload to the same model becomes a candidate version | 201, 400 (invalid or too large), 409 (task type mismatch) |
| GET | `/api/models` | List models | 200 |
| GET | `/api/models/{model_id}` | Details, versions, reference datasets, audit log | 200, 404 |
| PUT | `/api/models/{model_id}/reference-dataset` | Link a reference dataset | 200, 404, 409 |
| POST | `/api/models/{model_id}/versions/{version_id}/approve` | Activate a candidate (`confirm: true` required) | 200, 409 |
| POST | `/api/models/{model_id}/versions/{version_id}/reject` | Reject a candidate | 200, 409 |
| POST | `/api/models/{model_id}/versions/{version_id}/rollback` | Re-activate an archived version | 200, 409 |
| POST | `/api/datasets/reference` · `/api/datasets/new` | Upload a CSV (validated and profiled) | 201, 400 (unreadable or too large) |
| GET | `/api/datasets` · `/api/datasets/{dataset_id}` | List / details with validation report | 200, 404 |
| POST | `/api/analyses` | Run an analysis | 201, 404, 409, 422 (invalid inputs; the analysis is still saved) |
| GET | `/api/analyses` | History (filters: `model_id`, `status`; `limit`, `offset`) | 200 |
| GET | `/api/analyses/{analysis_id}` | Full result | 200, 404 |
| GET | `/api/analyses/{analysis_id}/report` | 8-section report: JSON; `?format=pdf` for PDF; `?download=true` for a JSON file | 200, 404, 422 |
| GET | `/api/analyses/{analysis_id}/predictions` | Predictions CSV | 200, 404, 409 |
| POST | `/api/analyses/{analysis_id}/retrain` | Train and compare a candidate (needs labels) | 201, 409, 422 |
| GET | `/api/models/{model_id}/comparison` | Retraining comparisons for a model | 200, 404 |
| GET | `/api/retraining/{retraining_id}` | One retraining record | 200, 404 |
| POST | `/api/experiments/run` | Start an experiment in the background | 202, 409 (one already running), 422 |
| GET | `/api/experiments/results` · `/results/{id}` | App-run experiments | 200, 404 |
| GET | `/api/experiments/bundled` · `/options` | Results in `research/results/` · form options | 200 |
| GET | `/api/dashboard/summary` | Counts from the database | 200 |
| GET · PUT · DELETE | `/api/settings` | Read, update (validated) or reset analysis settings | 200, 422 |

`docs/PHASE_8_EXPLAINED.md` contains request and response examples.

---

## Testing

```powershell
cd backend
.venv\Scripts\activate
pytest -q                     # 341 tests, about 1.5 minutes
pytest -q tests\test_reports.py tests\test_integration_workflow.py    # a subset
```

| Kind | Files | What is covered |
|---|---|---|
| Unit | `test_data_validation`, `test_model_loader`, `test_drift_statistics`, `test_drift_detection`, `test_prediction_analysis`, `test_performance_evaluation`, `test_recommendation_engine`, `test_retraining`, `test_model_lifecycle`, `test_experiments`, `test_synthetic_data`, `test_baseline_training`, `test_file_utils` | Data validation and feature compatibility; KS test; PSI; chi-square (including rare-category merging); Holm correction; prediction analysis; classification and regression metrics; bootstrap degradation; every recommendation rule; leak-free splits; model comparison and acceptance criteria; lifecycle and rollback; experiment simulation (no look-ahead, reproducibility) |
| API | `test_health`, `test_api`, `test_reports`, `test_analysis_service` | Every endpoint; status codes; upload limits; path-traversal protection; errors that never leak paths; report PDF/JSON; experiment endpoint |
| Integration | `test_integration_workflow` | **Successful workflow:** train → save joblib → upload → reference → new → analyse → drift → predictions → performance → recommendation → report (JSON + PDF) → download → retrain → approve → roll back → persistence. **Failed workflow:** real broken files from `invalid_examples/` are refused or saved as *invalid* with the reason; no predictions or retraining for invalid analyses; retraining refused without labels; active model never changed. |

**Results of the final run (Phase 12):**
- `pytest`: **341 passed**, with 96 % line coverage of `backend/app`.
- The lowest coverage is in the experiment service (78 %). Its untested lines are mainly the
  Electricity download path, which needs internet access.
- Frontend: `oxlint` reports 0 problems, and `npm run build` succeeds.
- **Browser test** (Playwright, real Chromium, starting from an empty database), 17 steps, all
  passing: upload, rejection of an untrained model, analysis wizard, results, downloads (JSON, PDF,
  CSV), candidate training, approval, rollback, an unlabelled analysis, an invalid analysis,
  history filters, settings validation, an experiment run, the dashboard, and the mobile layout.
  There were no unexpected console errors.
- **Persistence:** after the backend was restarted, models, analyses, dashboard counts and
  experiment runs were identical, and reports still downloaded.

---

## Research methodology

**Research question.** Does *persistence-based drift-triggered retraining* keep predictive
performance while avoiding unnecessary model updates, compared with *no retraining* and *periodic
retraining*?

**Strategies compared.**

| Key | Strategy | When it retrains |
|---|---|---|
| A | No retraining | Never |
| B | Periodic | Every 5 windows |
| C | **Persistence-based (proposed)** | After drift signals in k = 3 consecutive windows, if at least one of them showed degradation evidence, **and** the candidate beats the current model by ≥ 1 % on recent held-out data |
| C1 | Ablation | As C, with k = 1 (no persistence) |
| Cs | Ablation | As C, counting only *confirmed* degradation |

**Protocol.**
- **Prequential (test-then-train) evaluation.** Each window is first scored by the current model,
  and only then are its labels used for training, so no window is predicted by a model trained on it.
- **Streams.** 2 tasks × 5 designs (stable, covariate sudden / gradual / repeated, concept sudden).
  Each has 30 windows of 300 rows, and drift starts at window 10.
- **Seeds.** Design choices were fixed on pilot seeds 1–2. The reported runs use seeds 11–15.
- **Metrics:**
  - primary metric overall and after drift (macro F1 / RMSE);
  - number of updates;
  - unnecessary updates (updates before any drift);
  - detection delay;
  - false-alarm rate;
  - training time;
  - stability.
- **Statistics.** Mean ± std across seeds. C is compared with every baseline paired by seed, with
  t-based 95 % confidence intervals.

**Synthetic results** (`research/results/synthetic/report.md`, interpreted in `INTERPRETATION.md`):
- **Benign covariate drift** (classification): C detected the drift in every run and made **0**
  updates, with no loss. B made 5 updates per run for no measurable gain.
- **Harmful drift** (regression): C was far better than A, and matched or beat B. It was clearly
  better on repeated and concept drift, while making 2–4 fewer updates.
- **Small concept drift** (classification, about −5 % F1): C caught it in only 40 % of seeds, and
  **B was clearly better**.
- **Persistence is not free:** under recurring drift, k = 1 beat k = 3.
- **Conclusion:** the hypothesis is *partly* supported. A literature review was done before
  interpreting the results. It shows the strategy's ingredients already exist, so **no novelty is
  claimed for the strategy**. The contribution is the integrated, explainable framework and an
  honest, controlled comparison with ablations.

**Real-world experiment.** OpenML Electricity (dataset id 151): 45,312 half-hourly records; the
label is price UP or DOWN. The loader verifies the schema, row count, classes, ordering and value
ranges, and reports the naive "repeat the previous label" baseline, because the labels are
strongly autocorrelated. **These results are not included**: the build environment could not reach
openml.org. Generate them with
`python scripts/run_experiments.py --suite electricity` on a machine with internet access.

A separate Phase 4 simulation (300 repetitions with no real drift) measured how often at least one
feature was wrongly flagged: 13.7–24.0 % without correction, and 2.7–5.7 % with Holm correction.

## Dataset details

All bundled data is **synthetic**, generated by `backend/app/ml/synthetic_data.py` with fixed seeds,
so it is fully reproducible and every drift is known exactly. Data dictionary, seeds and
fingerprints: `data/sample/README.md` and `data/sample/manifest.json`.

| Task | Target | Features | Baseline model (held-out test) |
|---|---|---|---|
| Credit default (classification) | `default` (0/1, ~32 % positives) | age, annual_income, credit_score, debt_to_income, loan_amount, employment_type, region | Logistic Regression — F1 0.782, ROC-AUC 0.884 |
| Building energy (regression) | `energy_kwh` | temperature_c, humidity_pct, hour, occupancy, building_type, day_type | Random Forest — RMSE 14.05, R² 0.913 |

Each task folder contains:
- `development.csv` and `train.csv` (used to build the model);
- `reference.csv` (1,200 held-out rows the model never saw);
- new datasets: `new_stable`, `new_covariate_drift` (P(X) changes), `new_concept_drift` (P(y|X)
  changes), `new_covariate_and_concept_drift` and an unlabelled variant;
- `baseline_model.joblib` with its metadata.

`data/sample/invalid_examples/` has 15 broken files, each breaking one validation rule. The
real-world dataset is OpenML Electricity, described [above](#research-methodology).

---

## Limitations

- **Synthetic evidence only.** The research results come from controlled synthetic streams with 5
  seeds and one fixed configuration. They show behaviour under these generators, not real-world
  performance. The Electricity results still need to be run, and the 40 paired comparisons are not
  corrected for multiple testing.
- **Trusted models only.** Joblib/pickle files can run code when loaded. No check can make an
  untrusted file safe, so only upload models you or your team created.
- **Supported models:** fitted scikit-learn classifiers and regressors, including Pipelines.
  Deep-learning, time-series and multi-output models are not supported.
- **Tabular data only:** CSV files, with numeric and categorical columns. No text, image or
  free-form date features.
- **Labels decide performance.** Without labels, DriftGuard can say the data or predictions changed,
  but not whether the model is worse. Concept drift with unchanged inputs is invisible until labels
  arrive.
- **Thresholds are conventions.** Alpha 0.05, PSI bands 0.10 / 0.25, and tolerances of 5 % F1 /
  10 % RMSE are documented and configurable, and the results depend on them.
- **Reference baseline bias.** The reference metrics are a fair baseline only if the reference data
  was not used to train the model.
- **Prototype scope.** Single user, no authentication. Experiments run in-process one at a time.
  The whole dataset is loaded into memory (upload limits apply). The interactive API docs page
  needs internet access for its scripts.

## Future enhancements

- Run the Electricity suite and other real streams (for example, Airlines or covertype), with more
  seeds, label delay, sensitivity analysis of k and of the tolerance, and multiple-comparison
  correction.
- Safer model formats (`skops`) to remove the trusted-file requirement.
- User accounts and roles, so the person who uploads a model is not the one who approves it.
- Scheduled monitoring: watch a folder or database table and analyse new batches automatically
  (recommendations only, never automatic replacement).
- More detectors (ADWIN, Page–Hinkley, MMD for multivariate drift) and feature-attribution
  explanations of performance change (for example, SHAP).
- Notifications (email or Slack) for *Retraining Recommended*.
- PostgreSQL and a task queue for multi-user deployment, with Docker packaging.

## Documentation index

| Document | Contents |
|---|---|
| `docs/VIVA_EXPLANATION.md` | **Start here for the viva:** the whole project in beginner-friendly language |
| `docs/PHASE_1_EXPLAINED.md` … `PHASE_12_EXPLAINED.md` | What each phase built, why, how it was tested, likely viva questions |
| `docs/samples/sample_analysis_report.pdf` / `.json` | A real generated report |
| `docs/diagrams/` | All six diagrams as PNG and SVG, for the project report and slides |
| `research/literature_review/literature_review.md` | Literature review and research positioning |
| `research/results/synthetic/report.md` · `INTERPRETATION.md` | Experiment results and their honest reading |
| `data/sample/README.md` · `invalid_examples/README.md` | Data dictionary · what each broken file tests |
#   D r i f t g u a t d  
 