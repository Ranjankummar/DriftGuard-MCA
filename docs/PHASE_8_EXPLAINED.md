# Phase 8 — Backend API and Database (explained for the viva)

## 1. What Phase 8 adds

Phases 2–7 built the ML engine as Python functions. Phase 8 makes it a **web service**:
- a **SQLite database** that remembers models, versions, datasets, analyses and decisions;
- a **REST API** (FastAPI) that the React frontend, or any client, calls over HTTP;
- **history**: every analysis, retraining and approval is stored and can be revisited.

```mermaid
flowchart LR
    UI[React frontend] -- HTTP / JSON --> API[FastAPI routers<br/>app/api]
    API --> SV[Services<br/>app/services]
    SV --> ML[ML engine<br/>app/ml — Phases 2-7]
    SV --> DB[(SQLite<br/>metadata + summaries)]
    SV --> FS[[Files<br/>storage/ + reports/]]
```

**Layers** (each only talks to the one below):

| Layer | Folder | Job |
|---|---|---|
| Routers | `app/api` | HTTP: parse requests, return responses and status codes |
| Schemas | `app/schemas` | Pydantic shapes of requests and responses (validated automatically) |
| Services | `app/services` | Business workflow: load records, call ML, save results |
| ML engine | `app/ml` | Pure statistics and ML; knows nothing about HTTP or databases |
| Database | `app/database` | Tables (ORM) and sessions |

Keeping ML code free of web/database code is why the same functions run in the CLI scripts,
the API and the tests.

## 2. Database design

```mermaid
erDiagram
    MODELS ||--o{ MODEL_VERSIONS : "has versions"
    MODELS ||--o{ DATASETS : "reference data (optional link)"
    MODELS ||--o{ ANALYSES : "is analysed"
    MODELS ||--o{ AUDIT_LOG : "history of actions"
    MODEL_VERSIONS ||--o{ ANALYSES : "version used"
    DATASETS ||--o{ ANALYSES : "reference / new"
    ANALYSES ||--o{ DRIFT_RESULTS : "one per feature"
    ANALYSES ||--o{ PERFORMANCE_RESULTS : "one per metric"
    ANALYSES ||--o{ RETRAINING_RECORDS : "may trigger"
    MODEL_VERSIONS ||--o| RETRAINING_RECORDS : "candidate created"

    MODELS { string id PK  string name  string task_type  datetime created_at }
    MODEL_VERSIONS { string id PK  string model_id FK  int version_number  string status  string source  string stored_name  string sha256  json info  string comparison_decision  string approved_by  datetime approved_at }
    DATASETS { string id PK  string kind  string stored_name  int n_rows  int n_columns  json columns  string validation_status  string model_id FK }
    ANALYSES { string id PK  string model_id FK  string model_version_id FK  string reference_dataset_id FK  string new_dataset_id FK  string target  string status  string drift_status  string performance_status  string recommendation  string priority  json config  string result_file }
    DRIFT_RESULTS { int id PK  string analysis_id FK  string feature  string test  float p_value  float adjusted_p_value  float psi  string status }
    PERFORMANCE_RESULTS { int id PK  string analysis_id FK  string metric  float reference_value  float new_value  bool is_primary }
    RETRAINING_RECORDS { string id PK  string analysis_id FK  string candidate_version_id FK  string decision  string chosen_algorithm  float existing_value  float candidate_value }
    AUDIT_LOG { int id PK  string model_id FK  string version_id  string action  string actor  json details }
    EXPERIMENT_RUNS { string id PK  string name  string status  json config  json summary }
    APP_SETTINGS { string key PK  json value }
```

Design decisions:
- **Metadata in the database, content in files.** CSV data, model files, full analysis results
  (with chart data) and prediction CSVs are files. The database stores summaries plus a
  generated file name. This keeps SQLite small and fast, and a file can never be reached
  through a user-supplied path.
- **Drift and performance results are also stored as rows**, so history and the dashboard can
  be queried with SQL (e.g. "how many analyses found drift?") without opening files.
- **IDs are random UUIDs** (not 1, 2, 3), so they cannot be guessed.
- **Foreign keys are enforced** (SQLite needs `PRAGMA foreign_keys=ON`, set on every connection).
- **Timestamps** on every record; **status** fields track each record's life
  (analysis: completed/invalid/failed; version: active/candidate/archived/rejected).
- **Why SQLite?** Zero installation, one file, perfect for a single-user prototype. Because
  everything goes through SQLAlchemy, moving to PostgreSQL only means changing `DATABASE_URL`.

## 3. API reference

Interactive documentation (try any endpoint in the browser): **http://localhost:8000/docs**

| Method | Endpoint | Purpose | Main status codes |
|---|---|---|---|
| GET | `/api/health` | API, database and storage status | 200 |
| POST | `/api/models/upload` | Upload a trusted `.joblib` model (new model, or candidate version with `model_id`) | 201, 400, 409 |
| GET | `/api/models` | List models with active version | 200 |
| GET | `/api/models/{id}` | Details, versions, reference datasets, audit log | 200, 404 |
| PUT | `/api/models/{id}/reference-dataset` | Link a reference dataset | 200, 404, 409 |
| POST | `/api/models/{id}/versions/{v}/approve` | Approve candidate (`confirm: true`, approver, reason if overriding) | 200, 409 |
| POST | `/api/models/{id}/versions/{v}/reject` | Reject candidate | 200, 409 |
| POST | `/api/models/{id}/versions/{v}/rollback` | Re-activate archived version (reason required) | 200, 409 |
| POST | `/api/datasets/reference` | Upload reference CSV (optional `model_id`) | 201, 400 |
| POST | `/api/datasets/new` | Upload new CSV | 201, 400 |
| GET | `/api/datasets` | List (`?kind=reference\|new`, `?model_id=`) | 200 |
| GET | `/api/datasets/{id}` | Metadata + validation report | 200, 404 |
| POST | `/api/analyses` | Run full analysis (optional `target`, per-run `settings`) | 201, 404, 409, 422 |
| GET | `/api/analyses` | History (`?model_id=`, `?status=`, `limit`, `offset`) | 200 |
| GET | `/api/analyses/{id}` | Full result | 200, 404 |
| GET | `/api/analyses/{id}/report` | 8-section report (JSON; PDF in Phase 11) | 200, 404 |
| GET | `/api/analyses/{id}/predictions` | Predictions CSV download | 200, 404, 409 |
| POST | `/api/analyses/{id}/retrain` | Train + compare candidate (labels required) | 201, 409, 422 |
| GET | `/api/models/{id}/comparison` | All candidate-vs-existing comparisons | 200, 404 |
| GET | `/api/retraining/{id}` | One retraining record | 200, 404 |
| GET | `/api/dashboard/summary` | Counts and recent analyses (all from the database) | 200 |
| GET / PUT / DELETE | `/api/settings` | Read / update (validated) / reset analysis settings | 200, 422 |
| POST | `/api/experiments/run` | **501 until Phase 10** (honest "not implemented") | 501 |
| GET | `/api/experiments/results[/{id}]` | Stored experiment runs | 200, 404 |

**Status codes:** 201 created · 400 bad upload (with machine-readable `code`) · 404 not found ·
409 not allowed in the current state (e.g. approving without confirmation) · 422 invalid
settings, validation failed or retraining impossible · 501 not implemented yet · 500 unexpected
(a generic message; details only in the server log).

## 4. Important behaviours

- **Invalid analyses are saved too** (status `invalid`, with the validation report) and return 422,
  so the history shows every attempt and why it failed.
- **Persistence for recommendations:** before each analysis, the service reads the drift results of
  earlier analyses of the same model and passes them to the recommendation engine. The
  integration test shows priority going medium → medium → **high** on the third consecutive drift.
- **Approval rules are not re-implemented.** The service loads versions into the tested
  `ModelRegistry` from Phase 7, applies the action there, then saves the result, so the database
  obeys exactly the same rules.
- **Retraining only from a current analysis:** if the model was replaced after an analysis, retraining
  from that old analysis is refused (409), because it would compare against the wrong model.
- **A second upload to an existing model becomes a candidate.** It has no comparison, so approving it
  requires a written override reason.
- **Settings** are validated by actually building the config objects, so e.g. `psi_moderate ≥ psi_major`
  is rejected with 422 instead of being saved.
- **Tests never touch your real data:** every test gets a temporary folder and database.

## 5. Tests

| File | Tests | Covers |
|---|---|---|
| `tests/test_api.py` | 20 | Every endpoint group: success, 400/404/409/422/501, file clean-up after rejected uploads, size limit, path traversal, no internal paths in errors, settings validation |
| `tests/test_integration_workflow.py` | 2 | The full brief workflow (train → save → upload → datasets → analyse → drift → predictions → performance → recommendation → report → downloads) + retrain → candidate → approve → better model → rollback → audit log → persistence after restart; drift persistence raising priority |

**Total: 306 tests passing.**

Live check against a running server (`scripts/demo_api_workflow.py`): heat-wave data →
*Retraining Recommended* → candidate RMSE 30.4 → 19.8 → *Recommend Replacement*, awaiting approval;
credit covariate drift → *Investigate (low)*; predictions CSV and the 8-section report downloaded;
CORS verified for the frontend; zero server errors.

## 6. Try it

```powershell
start-backend.bat                                  # terminal 1
backend\.venv\Scripts\python.exe scripts\demo_api_workflow.py --task regression --scenario covariate_drift
# then open http://localhost:8000/docs and approve the candidate yourself
```

## 7. Likely viva questions

1. **What is a REST API?** A way for programs to talk over HTTP using URLs for resources
   (`/api/models/{id}`) and methods for actions (GET read, POST create, PUT update, DELETE remove).
2. **Why FastAPI?** Automatic request validation with Pydantic, automatic interactive docs, and
   type hints. Less code and fewer bugs.
3. **Why not store CSVs in the database?** Databases are slow and bloated with large blobs; files are
   efficient. The database keeps a reference and a SHA-256 fingerprint to detect tampering.
4. **What is an ORM?** Object-Relational Mapping: tables become Python classes (`Analysis`), rows become
   objects, so we write Python instead of raw SQL, and SQL injection is avoided.
5. **How do you keep tests from damaging real data?** FastAPI dependency overrides give every test its
   own temporary database and storage folder.
6. **What happens if two people approve at once?** For this single-user prototype SQLite's transactions
   are enough. A multi-user deployment would add authentication and row locking (listed under
   future work).
