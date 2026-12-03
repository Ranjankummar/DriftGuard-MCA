# Phase 9 — Frontend (explained for the viva)

## 1. What Phase 9 delivers

A complete web interface for every DriftGuard feature, connected to the Phase 8 API.
Every number on every screen comes from the backend; nothing is hard-coded or simulated.

| Page | Route | What you can do |
|---|---|---|
| **Dashboard** | `/` | Totals (models, analyses, drift alerts, retraining recommendations, candidates awaiting approval), recent analyses, recommendation summary, backend status |
| **Model Management** | `/models` | Upload a `.joblib` model (only after confirming it is trusted), list models |
| **Model detail** | `/models/:id` | Model facts (estimator, pipeline steps, features, classes), version history, roll back archived versions, link reference datasets, audit log |
| **Dataset Management** | `/datasets` | Upload reference / new CSVs, filter, view column types and every validation issue |
| **New Analysis** | `/analysis/new` | 7-step wizard: model → reference → new dataset (choose or upload) → target or "no labels" → thresholds → run → results |
| **Analysis Results** | `/analyses/:id` | Recommendation card (with the rule trace), summary tiles, drift chart and table (click a feature for its distribution), predictions, performance, validation warnings, report and CSV downloads |
| **Retraining Center** | `/retraining` | Train a candidate from a labelled analysis (split method, data strategies), review the comparison, approve or reject, comparison history |
| **Analysis History** | `/history` | Every analysis (including invalid ones), filters by model and status, pagination, downloads |
| **Settings** | `/settings` | All thresholds with explanations; validated save; reset to defaults |
| **Research Experiments** | `/experiments` | Locked until Phase 10. The page states this plainly and shows only stored runs (none yet). |

## 2. How the frontend is organised

```
frontend/src/
├── services/api.js          every API call in one place (Axios)
├── hooks/useApi.js          load data with loading / error / reload state
├── hooks/useToast.js        notifications after actions
├── components/ui/           Button, Alert, Table, FileInput, Field, StatTile, StatusPill, toasts
├── components/drift/        FeatureDriftChart, DistributionChart          (Phase 4)
├── components/performance/  ConfusionMatrix, MetricComparison, PredictedVsActual (Phase 5)
├── components/recommendation/RecommendationCard                          (Phase 6)
├── components/retraining/   ModelComparisonCard + approval panel          (Phase 7)
├── components/ValidationIssues.jsx
├── layouts/AppLayout.jsx    sidebar, mobile menu, API status
└── pages/                   one file per page (loaded on demand)
```

**Data flow:** a page calls `useApi(() => api.models.list())` → `services/api.js` sends the HTTP
request (through the Vite proxy in development) → FastAPI → JSON back → React renders it. Actions
(upload, run, approve) call the same service, show a toast, then reload the data.

**Design choices**
- **Status is never shown by colour alone.** Every `StatusPill` has an icon and text, so it works
  for colour-blind users and in print.
- **Buttons only appear when they work.** Approve stays disabled until the box is ticked and a
  name is entered (and a reason, if overriding the advice). Upload model stays disabled until the
  "trusted source" box is ticked. Experiments stays locked.
- **Errors explain themselves:** the backend's plain-English messages and validation codes are
  shown directly, never "something went wrong".
- **Each page is loaded only when opened (lazy loading),** which keeps the first page load small
  and removed the bundle-size warning.
- **Responsive:** the sidebar becomes a slide-in menu on phones (tested at 390 px wide).

## 3. How it was tested

A real browser (Chromium, automated with Playwright) clicked through the whole application
against a live backend with an **empty database**, using the sample files:

| # | Step | Result |
|---|---|---|
| 1 | Dashboard with no data shows a "No models yet" guide | ✓ |
| 2 | Upload reference + new datasets, including a file with infinite values (flagged *invalid*) | ✓ |
| 3 | Upload a model: button locked until "trusted source" is ticked → opens model page | ✓ |
| 4 | Upload an untrained model → rejected with the reason | ✓ |
| 5 | Wizard (heat-wave data, target `energy_kwh`) → **Retraining Recommended** | ✓ |
| 6 | Expand a feature row → distribution chart + explanation | ✓ |
| 7 | Download the report (JSON) and predictions (CSV) | ✓ |
| 8 | Retraining Center → train candidate → **Recommend Replacement** | ✓ |
| 9 | Approve: locked until name + confirmation → v2 active, v1 archived | ✓ |
| 10 | Roll back to v1 from the model page | ✓ |
| 11 | Unlabelled stable data → **Monitor**, "performance not calculated" | ✓ |
| 12 | Mismatched dataset → "Inputs failed validation" with the issue list | ✓ |
| 13 | History lists all 3 analyses; status filter works | ✓ |
| 14 | Settings: invalid value refused, valid value saved, reset to defaults | ✓ |
| 15 | Experiments shows the honest "Phase 10" notice | ✓ |
| 16 | Dashboard shows the real totals | ✓ |
| 17 | Mobile layout and menu | ✓ |

**0 JavaScript errors, 0 server errors.** The only failed requests were the 3 deliberate ones
(rejected model, invalid analysis, invalid setting). All 306 backend tests still pass, and the
linter reports no issues.

## 4. Problems found by testing, and fixed

| Problem | Fix |
|---|---|
| **Upload race:** choosing a new file while a previous upload was still running made the finished upload clear the new choice | The file picker is locked during an upload, and the form only clears the file it actually uploaded |
| Rejected model showed the same message twice | The issue list now shows only the *other* problems |
| Invalid analysis: alert title and text said the same thing | The text now says what to do next |
| Results feature table was squeezed beside the chart (status column cut off) | Chart above, full-width table below; test names shortened to KS / χ² with a legend |
| Explanations read "adjusted p = < 0.001" and "Mean 5.979e+04" | Now "adjusted p < 0.001" and "Mean 59,793"; chart bins too |
| Lint: setting state inside effects (wizard); mixed exports breaking fast refresh | Values are derived during render; constants and hooks moved to their own files |

## 5. Try it

```powershell
start-backend.bat        (terminal 1)
start-frontend.bat       (terminal 2)
```
Open **http://localhost:5173** and follow the same steps as the table above, using the files in
`data\sample\regression\` (model `baseline_model.joblib`, reference `reference.csv`, new
`new_covariate_drift.csv`, target `energy_kwh`).

## 6. Likely viva questions

1. **Why React?** Component-based: the same `StatusPill` or chart is reused across pages, and the UI
   updates automatically when data changes.
2. **How does the frontend talk to the backend?** HTTP requests with Axios to the REST API. In
   development Vite forwards `/api` to port 8000, so the browser sees a single website.
3. **Where is the business logic?** In the backend. The frontend only displays results and sends user
   actions, so the rules (e.g. approval requirements) cannot be bypassed from the browser. The API
   enforces them even if someone skips the UI.
4. **How did you test the UI?** Automated real-browser runs covering every page and button against a
   live backend from an empty database, with screenshots and console/server error checks.
5. **What accessibility measures exist?** Icon + text for every status, labelled form fields, keyboard-
   operable file picker, colour-blind-checked chart colours, and a usable mobile layout.
