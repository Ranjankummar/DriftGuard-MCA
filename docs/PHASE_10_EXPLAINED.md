# Phase 10 — Research experiment framework (explained for the viva)

## 1. What Phase 10 delivers

Phases 1–9 built a tool that detects drift and recommends retraining. Phase 10 asks a research question
about one part of that tool, the retraining policy, and answers it by experiment:

> **Does persistence-based drift-triggered retraining keep predictive performance while avoiding
> unnecessary model updates, compared with no retraining and periodic retraining?**

| Part | File | What it does |
|---|---|---|
| Literature review | `research/literature_review/literature_review.md` | What is already known about when to retrain; what is and is not new here |
| Simulation engine | `backend/app/ml/experiments.py` | Runs a strategy over a stream of data windows and measures it |
| Real dataset loader | `backend/app/ml/real_data.py` | Downloads, caches and checks the OpenML **Electricity** dataset |
| Experiment runner | `scripts/run_experiments.py` | Runs the whole design and writes JSON, CSV and a Markdown report |
| API | `backend/app/api/experiments.py`, `services/experiment_service.py` | Starts runs in the background, lists results |
| Web page | `frontend/src/pages/ExperimentsPage.jsx` | Shows results as charts and tables, and starts new runs |
| Results | `research/results/synthetic/` | The real output of the synthetic suite, plus `INTERPRETATION.md` |

## 2. The strategies compared

| Key | Strategy | When does it retrain? |
|---|---|---|
| **A** | No retraining | Never. This is the "do nothing" baseline. |
| **B** | Periodic | Every 5 windows, whatever happens. This is the common industry baseline. |
| **C** | Persistence drift-triggered (proposed) | After a drift signal in **k = 3 consecutive windows**, if at least one of them showed performance degradation, **and** the new model beats the old one by at least 1 % on held-out recent data (acceptance gate). |
| **C1** | Ablation: no persistence | Same as C with k = 1, to test whether persistence matters. |
| **Cs** | Ablation: strict evidence | Same as C, but only "Degradation Confirmed" counts, not "Possible Degradation". |

A **drift signal** in a window means the input drift test (Phase 4) flagged drift, **or** the
performance check (Phase 5) found degradation. That check pools the labelled windows since the
current model was deployed, up to the last k of them.

An **ablation** removes or changes one part of the proposed method to see whether that part really
matters.

## 3. How one experiment works (prequential evaluation)

A stream is a sequence of windows (synthetic: 30 windows of 300 rows; drift starts at window 10).
1. The first 3 windows train the initial model (70 %) and set its baseline performance (30 %).
2. For every later window, **first** the current model predicts it and the score is recorded
   (*test*). **Then** the window's labels become available and the strategy decides whether to retrain
   (*then train*). The model is never scored on data it has been trained on. This is called
   **prequential** or *test-then-train* evaluation.
3. Retraining uses the most recent 3 labelled windows.
4. Every strategy sees exactly the same stream with the same seed, so the comparison is fair.

## 4. Data

- **Synthetic streams (controlled):** 2 tasks (credit-risk classification, energy-use regression) ×
  5 designs (stable, covariate sudden / gradual / repeated, concept sudden) = 10 streams. Because the
  drift is generated, the drift type and start window are known exactly. That makes detection delay
  and false alarms measurable.
- **Real stream (Electricity, OpenML id 151):** 45,312 half-hour records of the Australian NSW
  electricity market. The label says whether the price went UP or DOWN. Before use, the loader checks
  the row count, columns, classes, missing values, ordering and value ranges. Windows of 336 rows
  are used (one week). Known issue: the labels are strongly autocorrelated. Simply repeating the
  previous label scores about 85 %, so the report shows this naive baseline next to the results.
  **This build environment could not reach openml.org, so no Electricity results exist in the
  project.** To produce them, run the suite on a machine with internet access (see section 7).

## 5. What is measured

| Metric | Meaning |
|---|---|
| Overall / post-drift performance | Macro F1 (classification) or RMSE (regression), pooled over all scored windows / after drift |
| Updates | How many times the model was replaced |
| Unnecessary updates | Replacements **before** any drift existed (synthetic only) |
| Detection delay | Windows from the true drift start to the first persistent alarm |
| False-alarm rate | Alarms per window before the drift |
| Training time, stability | Total seconds spent training; std of the per-window score |

Each stream is run with **5 seeds** (11–15). The design choices were made earlier on pilot seeds 1–2,
so the reported results were not tuned on the seeds they are reported for. Results are shown as
mean ± std. C is compared with each baseline **paired by seed**, with a t-based 95 % confidence
interval. If the interval excludes 0, the difference is called clear. If not, the report says
"no clear difference".

## 6. Results (synthetic, seeds 11–15)

The full tables are in `research/results/synthetic/report.md`. The honest reading is in
`INTERPRETATION.md`. In short:

- **Benign covariate drift (classification):** C detected the drift every time, made **0 updates**, and
  lost nothing. B made 5 updates for no measurable gain.
- **Harmful drift (regression):** C beat no-retraining by a wide margin and matched or beat periodic
  retraining. It was clearly better than B on repeated and concept drift, and made 2–4 fewer updates.
- **Weakness:** a small concept drift in classification (about −5 % F1, the same size as the
  tolerance) was caught in only 40 % of seeds. **B was clearly better there.**
- **Persistence was not always better:** under repeated drift, k = 1 reacted faster and beat k = 3.
- **Hypothesis: partly supported.** The literature review does not support a novelty claim. The
  contribution is the integrated, explainable framework and this honest comparison.

## 7. Try it

```powershell
# full synthetic suite (about 7 minutes) or a 1-minute smoke run
backend\.venv\Scripts\python.exe scripts\run_experiments.py --suite synthetic
backend\.venv\Scripts\python.exe scripts\run_experiments.py --suite synthetic --quick
# real-world suite (needs internet once, then uses data\real\electricity.csv)
backend\.venv\Scripts\python.exe scripts\run_experiments.py --suite electricity
```

In the web app, open **Research Experiments**. The page has three parts:
- stored results: choose a stream to see the per-window chart (dashed line = drift start), the
  metrics table, the update counts and C-versus-baseline comparisons;
- a form to start a smaller run (at most 5 seeds) in the background. The page checks progress
  every 3 seconds;
- the run history.

A run with a single seed shows no confidence interval and says "needs ≥ 2 seeds to judge", because
one repetition cannot measure variability.

## 8. Testing

- `backend/tests/test_experiments.py` (23 tests) checks:
  - test-then-train ordering (the model never sees a window before it is scored);
  - that A never retrains and that B retrains exactly on schedule;
  - that C rarely alarms on a stable stream, reacts to strong drift with a delay of at least k − 1
    windows, and does not retrain without performance evidence;
  - the acceptance gate, the metrics and the confidence intervals (including the single-seed case);
  - the Electricity verification checks and windowing, using a small fake frame (no download);
  - that a second run is refused while one is running (409), and that runs interrupted by a server
    restart are marked failed, so they do not block new runs.
- `test_api.py`: a run started through the API returns 202 and completes, and invalid
  configurations return 422.
- Full backend suite: **all tests pass** (`pytest`).
- Browser check: the page loaded, a stream was switched, a run was started, watched until
  "completed" and opened, with no console or server errors.

### Problems found and fixed in this phase

| Problem | Fix |
|---|---|
| In pilots, C missed the credit concept drift because one window gave too little evidence | Evidence pooled over the windows since deployment (up to k); "Possible" counts as evidence. Decided on pilot seeds only. |
| A single-seed run showed a zero-width confidence interval and said "C better" | No interval for one seed; the page says "needs ≥ 2 seeds" |
| A run cut off by a server restart stayed "running" for ever and blocked all new runs (409) | Marked failed at start-up |
| The OpenML download is blocked in the build environment | Not worked around. The loader is written and tested for the user's machine, and no numbers are invented. |

## 9. Likely viva questions

1. **Why simulate instead of using a real deployment?** In a real deployment the true drift start is
   unknown, so detection delay and false alarms cannot be measured. Synthetic streams give ground
   truth, and Electricity adds realism.
2. **What is prequential evaluation and why use it?** Each window is predicted before its labels are
   used for training, just as in production. This prevents the model from being tested on data it
   has already learned from (leakage).
3. **Why several seeds and confidence intervals?** One run can be lucky. Five seeds show the spread,
   and paired intervals show whether a difference is larger than the noise.
4. **Why ablations?** To show which part of C matters. C1 shows what persistence does, and Cs shows
   what the evidence rule does.
5. **Did your method win?** Not everywhere. It avoided useless updates and handled harmful drift well,
   but periodic retraining beat it on a small concept drift, and k = 1 beat it on recurring drift.
   Reporting this honestly is part of the contribution.
6. **Is the strategy novel?** No. Persistence triggers, periodic baselines and acceptance gates exist in
   the literature. The contribution is an integrated, explainable framework plus a controlled,
   reproducible comparison with ablations.
7. **What would you do next?** Run Electricity and more real streams, more seeds, label delay,
   sensitivity analysis of k and of the tolerance, and correction for multiple comparisons.
