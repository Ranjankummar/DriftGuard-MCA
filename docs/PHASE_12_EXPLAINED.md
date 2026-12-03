# Phase 12 — Final testing and documentation (explained for the viva)

## 1. What Phase 12 delivers

| Item | Where |
|---|---|
| Complete README: all 21 sections required by the brief | `README.md` |
| Architecture, data-flow (levels 0 and 1), use-case, sequence and ER diagrams (Mermaid) | `README.md`, plus PNG/SVG copies in `docs/diagrams/` |
| Viva explanation document (the 13 required questions, a demo script, quick answers, key numbers) | `docs/VIVA_EXPLANATION.md` |
| Failed-workflow integration test | `backend/tests/test_integration_workflow.py` |
| Final verification of tests, the browser workflow and persistence | this document |

## 2. Testing against the brief

**Unit tests.** Every item in the brief's list has tests: data validation, feature compatibility,
the KS test, PSI, chi-square, Holm correction, prediction analysis, classification and regression
metrics, the recommendation engine, retraining logic and model comparison. See the
[Testing](../README.md#testing) table in the README for the files.

**API tests.** The brief lists health, model upload, dataset upload, analysis creation and
retrieval, report generation, retraining and experiments. All are covered, including error status
codes and a check that no error message leaks an internal path.

**Integration tests.** Both of the brief's workflows are covered:
- **Successful:** the 12 steps from the brief (train → save joblib → upload → reference → new →
  analyse → drift → predictions → performance → recommendation → report → download), followed by
  retraining, approval, rollback and persistence.
- **Failed** (new in this phase): the real broken files from `data/sample/invalid_examples/` are used.
  - Corrupt, non-model and untrained model files are rejected, and nothing is stored.
  - Empty, malformed and duplicate-column CSVs are rejected at upload.
  - Missing columns, wrong labels and infinite values produce *invalid* analyses with the correct
    reason codes. These analyses still produce a PDF report, but give no predictions and allow no
    retraining.
  - Retraining is refused without labels.
  - The active model is never changed.

## 3. Final results

| Check | Result |
|---|---|
| `pytest` (backend) | **341 passed** |
| Line coverage of `backend/app` (`coverage run -m pytest`) | **96 %**; lowest is the experiment service at 78 %, mainly the Electricity download path, which needs internet |
| Frontend lint (`oxlint`) and production build (`npm run build`) | 0 problems; build succeeds |
| Real-browser workflow (Playwright + Chromium, empty database) | **17 / 17 steps passed**, with no unexpected console errors (the three 4xx responses were intentional rejections) |
| Database persistence | After a backend restart, models, analyses, dashboard counts and experiment runs were **identical**; the analysis page and PDF download still worked |
| Report downloads | PDF (`%PDF-` header), JSON and CSV downloaded from the analysis page and History |
| Mermaid diagrams | All 6 render without errors (checked with Mermaid 11 in Chromium) |

## 4. Problems found in this phase, and fixed

| Problem | Fix |
|---|---|
| The sidebar still said "Development phase 10 of 12", and the page-locking code was no longer needed | Removed; the sidebar shows the app version (`v1.0.0`) and a link to the API docs |
| The "API docs" link did not work from the frontend port | `/docs` and `/openapi.json` added to the Vite proxy |
| The "Roll back" button text wrapped onto two lines | Kept on one line |
| "Partial Drift" had no colour in the PDF (it showed grey) | Shown in amber, as in the app |
| The sequence diagram failed to render: Mermaid treats `;` as a line break | Message reworded |
| The architecture diagram was too wide to read | Redrawn top-to-bottom, with one box per layer |
| The README listed HTTP 413 for oversized uploads, but the API returns 400 | README corrected |
| Leftover runtime files from development servers were in `reports/` | Removed; tests use temporary folders and leave the project clean |

## 5. What is not done, and why

- **Electricity (real-world) experiment results.** The code, data checks and tests exist, but the
  build environment could not reach openml.org. Run
  `python scripts/run_experiments.py --suite electricity` on a machine with internet access. The
  results then appear in `research/results/electricity/` and on the Research Experiments page.
- **The Windows `.bat` files were reviewed but not executed.** The build environment is Linux. All
  the commands inside them were run on Linux. Run `setup.bat` once on your machine; it ends by running
  the test suite, which confirms the setup.
- **The interactive API docs page** (`/docs`) loads its scripts from the internet, so it needs a
  network connection. The API itself does not.

## 6. Likely viva questions

1. **How do you know the project works?** It has 341 automated tests (96 % coverage), including a
   test of the failure paths with real broken files, plus a full browser run and a persistence check
   after a restart.
2. **What is the difference between unit, API and integration tests?**
   - Unit tests check one function, for example that PSI is 0 for identical data.
   - API tests check one endpoint through HTTP.
   - Integration tests check a whole user journey across all layers.
3. **Why test failures as well as successes?** In monitoring, the bad inputs are the common case. The
   system must refuse them clearly and never silently produce a wrong answer.
4. **What does code coverage mean?** It is the share of code lines executed by the tests. 96 % is
   high, but coverage only shows that code *ran*. The tests' assertions are what check that it is
   *correct*.
