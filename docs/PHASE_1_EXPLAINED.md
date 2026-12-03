# Phase 1 — Project Setup (explained for the viva)

## 1. What Phase 1 achieves

Phase 1 builds the **foundation** that every later feature sits on:

- a **backend** (Python + FastAPI) that can answer requests,
- a **frontend** (React) that shows a dashboard in the browser,
- a **database** (SQLite) that is connected and ready,
- a **storage folder** for uploaded files,
- **automated tests** proving the above work,
- a working **connection** between frontend and backend.

No machine learning yet — that starts in Phase 2. But if this layer is wrong,
everything built on it breaks, so it is tested first.

## 2. The architecture in one picture

```mermaid
flowchart LR
    U[User's browser] -->|http://localhost:5173| F[React frontend<br/>Vite dev server]
    F -->|/api/* requests<br/>forwarded by Vite proxy| B[FastAPI backend<br/>port 8000]
    B --> D[(SQLite database<br/>storage/driftguard.db)]
    B --> S[[storage/ folder<br/>models + datasets]]
```

This is a **client–server, three-tier architecture**:

| Tier | Technology | Responsibility |
|------|-----------|----------------|
| Presentation | React | What the user sees and clicks |
| Application  | FastAPI | Business logic, ML, validation |
| Data         | SQLite + files | Persisting metadata and uploads |

**Viva tip:** *"Why separate frontend and backend?"* — The ML code needs Python libraries
(scikit-learn, SciPy). The UI is best built in JavaScript. Separating them through a REST
API means each can be developed, tested and replaced independently.

## 3. How a request flows (the health check)

```mermaid
sequenceDiagram
    participant Browser
    participant React as React (useHealth hook)
    participant Vite as Vite proxy
    participant API as FastAPI /api/health
    participant DB as SQLite
    Browser->>React: open dashboard
    React->>Vite: GET /api/health
    Vite->>API: forward to 127.0.0.1:8000
    API->>DB: SELECT 1
    DB-->>API: OK
    API-->>React: JSON {status:"ok", components:{...}}
    React-->>Browser: green "Healthy" badges
```

The dashboard repeats this every 15 seconds, and the **Refresh** button does it on demand.
If the backend is stopped, the dashboard shows *"Cannot reach the DriftGuard backend"*
instead of crashing or showing fake values.

## 4. Key files and what they do

### Backend
| File | Purpose |
|------|---------|
| `app/main.py` | Creates the FastAPI app, enables CORS, adds a global error handler, registers routes |
| `app/core/config.py` | All settings in one place; can be overridden by a `.env` file |
| `app/database/database.py` | Connects to SQLite with SQLAlchemy; `get_db()` gives each request its own session |
| `app/api/health.py` | The `GET /api/health` endpoint |
| `app/schemas/health_schema.py` | Pydantic model describing the exact shape of the health response |
| `tests/test_health.py` | 4 automated tests |

### Frontend
| File | Purpose |
|------|---------|
| `vite.config.js` | Enables React + Tailwind; forwards `/api` to the backend (the *proxy*) |
| `src/services/api.js` | One Axios instance for all API calls; turns errors into readable messages |
| `src/hooks/useHealth.js` | Custom React hook that fetches health data and auto-refreshes |
| `src/layouts/AppLayout.jsx` | Sidebar + top bar shared by every page |
| `src/pages/DashboardPage.jsx` | The dashboard itself |
| `src/index.css` | Tailwind import + DriftGuard colour theme (dark navy) |

## 5. Important concepts in simple words

**FastAPI** — A Python framework for building web APIs. You write a normal Python function,
add `@router.get("/health")`, and it becomes a URL. It also auto-generates documentation at `/docs`.

**Pydantic schema** — A class that says "the response must have these fields with these types".
FastAPI checks every response against it, so the frontend always receives predictable data.

**SQLAlchemy** — Lets us talk to the database using Python objects instead of raw SQL.
The tables themselves are created in Phase 8.

**CORS (Cross-Origin Resource Sharing)** — Browsers block a page from one address
(`localhost:5173`) calling another (`localhost:8000`) unless the server allows it. We allow
only our frontend's address — not everyone (`*`).

**Vite proxy** — During development, the frontend sends `/api/...` to its own server, which
quietly forwards it to FastAPI. The browser thinks it's one website, which is simpler and safer.

**Virtual environment (`.venv`)** — A private folder of Python packages just for this project,
so versions don't clash with other projects on your computer.

**Pinned versions** — `requirements.txt` lists exact versions (e.g. `scikit-learn==1.9.1`).
Anyone installing the project gets the same, tested combination. This matters for ML because
a model saved with one scikit-learn version may not load in another.

**Global error handler** — If anything unexpected fails, the server logs full details for the
developer but sends users only *"Internal server error"* — never internal file paths
(a security requirement of the project).

## 6. Design decisions you can defend

| Decision | Reason |
|----------|--------|
| Locked sidebar items instead of empty pages | Project rule: no buttons that only *look* functional |
| Dashboard shows no fake statistics | Counts like "Total models" appear only once real data exists in the DB |
| Uploads in `storage/` (not top-level `models/`) | One controlled directory for all user files → easier path-traversal protection |
| `.env.example` committed, `.env` ignored | Configuration is documented, but no real secrets reach Git |
| Tailwind v4 via `@tailwindcss/vite` plugin | Current official setup; no separate `tailwind.config.js` needed |

## 7. Test results

```
tests/test_health.py::test_health_endpoint_returns_ok      PASSED
tests/test_health.py::test_root_endpoint                   PASSED
tests/test_health.py::test_unknown_route_returns_404       PASSED
tests/test_health.py::test_cors_allows_frontend_origin     PASSED
4 passed
```

Also verified manually: frontend production build succeeds, linter reports no issues,
the dashboard loads with zero browser console errors, and the offline message appears
when the backend is stopped.

## 8. Likely viva questions

1. **Why FastAPI instead of Flask or Django?** Built-in data validation (Pydantic), automatic
   API docs, high performance, and modern Python type hints. Django is heavier than needed;
   Flask would need extra libraries for validation and docs.
2. **Why SQLite?** No server to install, a single file, ideal for a single-user prototype.
   Because we use SQLAlchemy, switching to PostgreSQL later needs only a new `DATABASE_URL`.
3. **What does the health endpoint prove?** That the API runs, the database answers a query,
   and the storage folder is writable — the three things every later feature depends on.
4. **Why store files on disk rather than in the database?** Datasets and models can be large;
   databases are inefficient for big binary blobs. The DB stores metadata + a safe file reference.
