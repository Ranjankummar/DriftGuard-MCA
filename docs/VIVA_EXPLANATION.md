# DriftGuard — Project explanation for the MCA viva

*Written in plain language. Every number below comes from this project's own code, tests or
experiment results, and each section says where. Read this first. The `PHASE_*_EXPLAINED.md` files
go deeper into each part.*

---

## The project in one minute

> DriftGuard is a web application that watches a machine-learning model after it has been
> deployed. It compares the data the model sees today with the data it was originally checked on.
> It tests, with proper statistics, whether anything important has changed. It checks whether the
> model has actually become worse when true answers are available, and it recommends one of three
> actions: **Monitor**, **Investigate** or **Retraining Recommended**, always explaining why. If
> retraining is justified, it trains a new candidate model and compares it fairly with the old one.
> It never replaces the model without a human's approval. I also ran experiments to test *when* this
> kind of drift-triggered retraining is better than simply retraining on a schedule, and I report
> where it worked and where it did not.

---

## 1. What is DriftGuard?

DriftGuard is a **monitoring and decision-support system for ML models**. You give it three things:

1. a **trained model**: a scikit-learn model saved as a `.joblib` file;
2. **reference data**: data the model is known to work well on (in the samples, 1,200 rows the
   model never saw during training);
3. **new data**: recent data from "today", with or without the true answers (labels).

It then produces:
- a drift analysis per feature;
- an analysis of how the model's predictions changed;
- a performance check, only when labels exist;
- one recommendation, with its reasons;
- optionally, a retrained candidate model with a fair comparison;
- a downloadable PDF/JSON report and a CSV of predictions.

**Technology:**
- Frontend: React web interface.
- Backend: FastAPI (Python).
- ML: scikit-learn, SciPy, pandas.
- Storage: SQLite database, plus files for models, datasets and reports.

**Analogy:** a car's dashboard warning light. It doesn't repair the engine on its own. It tells
you *what* looks wrong, *how sure* it is, and whether you should keep driving, get it checked, or
book a repair. The mechanic (you) decides.

## 2. Why is this project needed?

A model is trained once, but the world keeps changing. A credit-risk model trained on last year's
applicants meets new kinds of applicants this year, and an energy model trained in spring meets
summer. A model doesn't announce that it has become wrong. It just keeps producing confident-looking
answers.

Common practice has problems:

- **No monitoring:** problems are found late, often by unhappy users.
- **Retrain on a fixed schedule:** simple, but it retrains even when nothing changed. That wastes
  computing time, and every new model is a new risk.
- **Retrain automatically on every alarm:** statistical alarms are frequent and often harmless.
  Retraining blindly can replace a good model with a worse one, and nobody is accountable.

DriftGuard addresses this by explaining what changed, separating "the data changed" from "the model
got worse", and supporting safe, fair, human-approved retraining.

## 3. What is data drift?

**Data drift** (also called *covariate drift*) means the **inputs** have changed. The new data no
longer looks like the reference data. In notation, P(X) changed, where X is the input features.

*Example from this project:* in the energy dataset `new_covariate_drift.csv`, the outside
temperature and the number of people in the building are distributed differently from the reference
data. DriftGuard flagged `temperature_c` (PSI 1.66) and `occupancy` (PSI 3.04) as drifted.

**Important:** drift does not automatically mean the model is worse. If the model learned the true
relationship well, it may handle the new inputs fine. In the credit sample, covariate drift changed
the inputs and the predictions but **did not** reduce accuracy (Phase 5 finding). That is why
DriftGuard never retrains on drift alone.

## 4. What is concept drift?

**Concept drift** means the **relationship between inputs and the answer** has changed. The same
inputs now lead to different outcomes. In notation, P(y | X) changed.

*Example:* the applicants look exactly the same as before (same ages, incomes, credit scores), but
because of an economic downturn, people with the same profile now default more often. The model's
rules are outdated, even though the inputs did not change.

**Why it is harder:** the inputs look unchanged, so input-drift tests can't see it. Only the true
labels reveal it. In this project's synthetic concept-drift data, input drift tests found almost
nothing, while the performance check with labels did find the drop.

| | Data (covariate) drift | Concept drift |
|---|---|---|
| What changes | The inputs X | The rule linking X to y |
| Visible without labels? | Yes, with drift tests | Usually **no** |
| Always harmful? | No | Usually yes |

## 5. What is model performance degradation?

**Performance degradation** means the model's **predictions have become less accurate**, measured
against the true answers. It needs labels.

- For classification, DriftGuard measures accuracy, precision, recall, macro F1 (the main metric)
  and ROC-AUC.
- For regression, it measures MAE, RMSE (the main metric), R² and bias.

A small difference could be luck, so DriftGuard uses a **bootstrap confidence interval**. It
resamples the data 1,000 times to see how much the metric naturally varies. It also uses a
**practical tolerance**: at least 5 % worse F1, or 10 % worse RMSE.

| Status | Meaning |
|---|---|
| **Degradation Confirmed** | Statistically clear **and** larger than the tolerance |
| **Possible Degradation** / **Minor Degradation** | Some evidence, but not both conditions |
| **No Significant Degradation** / **Improved** | No meaningful drop / it got better |
| **Not Evaluated** | No labels, so DriftGuard refuses to guess |

*Example:* on the sample energy data, RMSE went from 14.05 to 27.74, which is 97.5 % worse. The
95 % interval of the change was [+10.5, +17.3], entirely on the "worse" side, so the result was
**Degradation Confirmed** (see `docs/samples/sample_analysis_report.pdf`).

## 6. How does the system work?

```
Upload model + reference data + new data
        │
        ▼
1. Validate      files readable? model fitted? columns match? labels valid?   → errors stop the analysis
2. Input drift   each feature: KS or chi-square test + PSI; Holm correction; multivariate check
3. Predictions   run the model on features only (labels are never given to it); did outputs shift?
4. Performance   only if labels exist: metrics + bootstrap interval + tolerance
5. Recommend     11 transparent rules → Monitor / Investigate / Retraining Recommended + reasons
6. Report        everything saved in the database; PDF / JSON report; predictions CSV
        │
        ▼ (only if the user chooses, and labels exist)
7. Retrain       split the test set off FIRST → train candidates → choose on validation
                 → compare old vs new on the same untouched test rows
8. Approve       a human approves or rejects; the old model is archived and can be rolled back
```

**The recommendation rules, simplified:**
- **Retraining Recommended** only if *all* of these are true:
  - R1: labels are available;
  - R2: degradation is *confirmed*;
  - R3: there are enough labelled rows (at least 500 in total, 200 of them new).
- Otherwise **Investigate** if *any* warning sign is present:
  - I1: the inputs drifted;
  - I2: the multivariate check can tell the datasets apart;
  - I3: the predictions shifted;
  - I4: unusual predictions were found;
  - I5: performance is uncertain;
  - I6: degradation is confirmed but there is too little data to retrain;
  - I7: there are data-quality warnings;
  - I8: (optional policy) labels are missing.
- Otherwise **Monitor**.

The full list of rules checked is shown in the app and the report, so every recommendation can be
traced.

**Where this happens in the code:**
- `backend/app/ml/`: one file per step (`data_validation.py`, `drift_detection.py`,
  `prediction_analysis.py`, `performance_evaluation.py`, `recommendation_engine.py`,
  `retraining.py`, `model_comparison.py`).
- `backend/app/services/analysis_service.py` runs the steps in order.

## 7. Why do we use the KS test?

The **Kolmogorov–Smirnov (KS) test** compares two sets of **numbers**, for example the temperatures
in the reference data and in the new data, and asks: *could these come from the same distribution?*

**How it works, simply:**
1. Sort each sample and draw its "cumulative" curve: for each value, what fraction of rows are below it.
2. The KS statistic **D** is the **largest vertical gap** between the two curves (between 0 and 1).
3. The **p-value** says how likely a gap this big would be by pure chance if nothing had changed.
   A small p-value (below 0.05) means the change is probably real.

**Why KS:**
- It makes **no assumption about the shape** of the data (no normal distribution needed). Real
  features are often skewed.
- It reacts to **any** kind of change: in the average, the spread or the shape.
- It is standard, well understood, and available in SciPy (`scipy.stats.ks_2samp`).

**Its weakness, and how DriftGuard handles it:** with thousands of rows, KS calls even tiny,
harmless differences "significant". So DriftGuard never relies on the p-value alone. It also
requires a practically large PSI (next question).

For **categorical** features (such as region or building type), KS doesn't apply, so DriftGuard uses
the **chi-square test**, which compares category counts. Rare categories are merged so the test
stays valid. **Cramér's V** is reported as the effect size.

## 8. Why do we use PSI?

The **Population Stability Index (PSI)** measures **how big** the shift in a distribution is, as one
number.

**How it is calculated:**
1. Split the reference values into bins, for example 10 bins with the same number of rows each.
2. For each bin, compare the share of reference rows (R) with the share of new rows (N).
3. PSI = sum over all bins of **(N − R) × ln(N ÷ R)**.

**How to read it** (the usual industry bands, used in DriftGuard):

| PSI | Meaning |
|---|---|
| below 0.10 | small / stable |
| 0.10 – 0.25 | moderate shift |
| above 0.25 | major shift |

**Why PSI, as well as KS:** KS answers *"is the change real?"* and PSI answers *"is the change big
enough to matter?"* DriftGuard marks a feature as **Drift Detected** only when **both** are true:
- the corrected p-value is below 0.05, **and**
- PSI ≥ 0.10.

If only one is true, the feature is **Inconclusive**, and the reason is explained. This combination
prevents both false alarms (a tiny significant change in a huge dataset) and over-reactions (a big
apparent change in a tiny dataset).

**Technical details handled:**
- Empty bins would make ln(0) undefined, so a tiny floor value is used.
- With small samples, fewer bins are used, so each bin has enough rows.

## 9. Why do we use Holm correction?

**The problem: multiple testing.** If you test one feature at the 5 % level, there is a 5 % chance
of a false alarm. If you test 10 features, the chance that **at least one** of them gives a false
alarm is much higher: about 40 % if the features were independent. More features mean more false
alarms, even when nothing changed.

**Holm–Bonferroni correction** fixes this:
1. Sort the m p-values from smallest to largest.
2. Compare the smallest with 0.05 ÷ m, the next with 0.05 ÷ (m − 1), the next with 0.05 ÷ (m − 2),
   and so on.
3. Stop at the first p-value that fails. It, and all larger ones, are "not significant".

*Example with 6 features:* the smallest p-value must beat 0.05/6 ≈ 0.0083, the next 0.05/5 = 0.01,
and so on.

**Why Holm and not plain Bonferroni:**
- Bonferroni compares *every* p-value with 0.05 ÷ m, which is very strict and misses real drift.
- Holm gives the same protection against false alarms (the "family-wise error rate" stays at 5 %)
  but is **always at least as powerful**, so it misses less real drift.

**Measured in this project** (`scripts/simulate_false_alarms.py`, 300 repetitions with **no** real
drift): at least one feature was wrongly flagged in **13.7–24.0 %** of runs without correction, and
in only **2.7–5.7 %** with Holm.

## 10. What is persistence-based retraining?

**Idea:** don't react to a single alarm. Wait until the evidence **persists**, and retrain only if
that is likely to help.

In DriftGuard's research strategy **C**:
- Each new window of data gives a **drift signal** if the inputs drifted *or* performance degraded.
- Retraining is triggered only after signals in **k = 3 consecutive windows**, and only if at least
  one of them showed degradation evidence.
- Even then, the new model must beat the current one by at least 1 % on recent held-out data. This
  is the **acceptance gate**. Otherwise the current model is kept.

**Analogy:** a doctor doesn't prescribe medicine because one temperature reading is slightly high.
They check whether the fever persists and whether the patient is actually unwell.

**The trade-off:** waiting reduces false alarms and needless retraining, but it reacts later to
real changes.

**In the web app**, persistence affects the recommendation's **priority**: drift in 3 consecutive
analyses raises the priority to *high*. It never triggers automatic retraining.

**What the experiments showed** (synthetic data, 5 seeds; `research/results/synthetic/`):
- **Harmless drift:** C detected it every time and made **0** updates, while periodic retraining
  made 5 per run for no gain.
- **Harmful drift (energy model):** C was as good as or better than periodic retraining, and made
  2–4 fewer updates.
- **Weakness:** a small concept drift (about −5 % F1) was caught in only 40 % of runs, and periodic
  retraining did better there.
- **Recurring drift:** reacting immediately (k = 1) beat waiting (k = 3).

## 11. Why is retraining not automatic?

1. **Drift is not proof of a problem.** Many drifts are harmless, as the credit covariate drift
   showed.
2. **A new model can be worse.** It might learn from too little data, or from a short-lived pattern.
   DriftGuard tests this: candidates must pass three criteria on data they have never seen:
   - C1: the main metric improves by ≥ 2 %;
   - C2: the 95 % paired-bootstrap interval of the improvement is above zero;
   - C3: no other metric gets more than 5 % worse.
3. **Fair testing needs care.** The test rows are split off **first** and locked away, so they are
   never used for training or choosing the model. Otherwise the new model would look better than it
   really is (data leakage).
4. **Accountability.** In real organisations someone must sign off a model change. DriftGuard
   records who approved it and when, in an audit log.
5. **Reversibility.** The old model is archived, not deleted, and can be **rolled back** with one
   click.

So DriftGuard **recommends and prepares**; a person **decides**.

## 12. What is the research contribution?

I first did a literature review (`research/literature_review/literature_review.md`). It shows that
drift detection tests, PSI, periodic retraining, drift-triggered retraining, persistence rules and
acceptance checks **already exist** separately. So I **do not claim** the retraining strategy is
new.

The contribution is:
1. **An integrated, explainable framework.** It combines statistical drift tests with multiple-testing
   correction and effect sizes, a label-aware performance check with uncertainty, a transparent rule
   engine that separates "data changed" from "model got worse", and a leak-free, human-approved
   retraining workflow, all in one working, tested application.
2. **A controlled, reproducible comparison.** It compares no retraining, periodic retraining and
   persistence-based retraining, with **ablations** (k = 1, and strict evidence) that show which
   part of the design matters. It uses paired confidence intervals over seeds, with design choices
   fixed on separate pilot seeds.
3. **Honest reporting.** This includes where the proposed strategy *lost*: small concept drift and
   recurring drift. This matches the literature's finding that periodic retraining is a strong
   baseline.

## 13. What are the limitations?

- **Synthetic experiments only so far.** The real-world Electricity experiment is implemented but
  was not run, because the build environment had no internet access. The synthetic results show
  behaviour under controlled drift, not proof for every real system. They use 5 seeds, and the 40
  comparisons are not corrected for multiple testing.
- **Labels are essential for the final verdict.** Without them, DriftGuard can only say "something
  changed". Concept drift with unchanged inputs stays invisible until labels arrive.
- **Thresholds are choices.** Alpha 0.05, PSI 0.10 / 0.25 and the 5 % / 10 % tolerances are standard
  conventions. They can be changed in Settings, and results depend on them.
- **Trusted model files only.** Loading a `.joblib` file can run code, so only upload your own
  models.
- **Scope.** scikit-learn models and CSV tabular data only; a single-user prototype without login;
  experiments run one at a time.
- **Reference bias.** The reference metrics are only a fair baseline if the reference data was not
  used to train the model. The bundled samples respect this.

---

## Demo script for the viva (about 5 minutes)

1. **Dashboard:** "These numbers come straight from the database."
2. **Models → upload** `data/sample/regression/baseline_model.joblib`: "Notice the trust warning.
   Pickle files can run code."
3. **Datasets:**
   - upload `reference.csv` and `new_covariate_drift.csv`;
   - upload `invalid_examples/missing_column.csv` to show a clear validation error.
4. **New Analysis**, with target `energy_kwh`:
   - the result is *Retraining Recommended*;
   - open `temperature_c` to show its distribution chart, KS statistic and PSI;
   - explain "Drift Detected = significant **and** PSI ≥ 0.10";
   - show the rule trace: "R1, R2, R3 are all true".
5. **Report (PDF):** open it and show the eight sections.
6. **Retraining Center → Train candidate:** "The test rows were locked away first. RMSE 30.4 → 19.8,
   and the interval excludes zero. All three criteria pass." Then **Approve** and show the version
   history and audit log, and **Roll back**.
7. **Contrast:**
   - `new_stable.csv` without a target gives *Monitor*, and performance shows *Not Evaluated*:
     "it refuses to guess without labels";
   - `new_concept_drift.csv` without labels: "concept drift is invisible without labels; that's
     a limitation I can explain."
8. **Research Experiments:** choose `regression/covariate_repeated` and `classification/concept_sudden`
   to show one win and one loss.

## Quick answers to likely follow-up questions

| Question | Short answer |
|---|---|
| Why FastAPI? | Fast, typed with Pydantic, validates requests automatically, and generates interactive API docs |
| Why SQLite? | No installation, a single file, real SQL with foreign keys; enough for a single-user prototype. SQLAlchemy makes switching to PostgreSQL easy |
| Why React? | Reusable components, and the UI updates when data changes; the most widely used UI library |
| Why store results as files and not only in the DB? | Full results (charts, tables) are large JSON; the DB stores summaries for fast lists and filters, and the file holds the detail |
| How do you prevent data leakage? | The test split is taken first and never touched until the final comparison; candidates are chosen on a separate validation split; labels are never passed to the model during prediction |
| What is a bootstrap? | Resample the rows with replacement many times (1,000), recompute the metric each time, and use the spread as the uncertainty. It needs no formula for the metric's distribution |
| What is a paired bootstrap? | Old and new models are scored on the **same** resampled rows each time, so the comparison is fair and more precise |
| What is the multivariate check? | A classifier tries to tell reference rows from new rows. AUC ≈ 0.5 means it can't (no change); AUC well above 0.55 means the datasets differ, even if each feature alone looks similar |
| What is prequential evaluation? | Test-then-train: each window is predicted before its labels are used for learning, as in real deployment |
| What is an ablation? | Removing or changing one part of a method to see whether that part matters (C1 removes persistence; Cs makes the evidence stricter) |
| Why did periodic retraining sometimes win? | It retrains regardless of evidence, so it catches small changes that a cautious, evidence-based trigger misses |
| How was it tested? | 341 automated tests (unit, API, integration, including a failed-workflow test with real broken files); 96 % code coverage; a real-browser run of the full workflow; persistence verified across a restart |
| How is security handled? | Trusted-model warning; file-type, size and path-traversal checks; randomised stored file names; error messages without internal paths; no secrets in code (`.env.example`) |
| What would you improve next? | Real-data experiments, safer model format (skops), user roles for approval, scheduled monitoring, more detectors |

## Numbers worth remembering

| Number | What it is |
|---|---|
| 0.05 | Significance level (alpha) |
| 0.10 / 0.25 | PSI bands: moderate / major |
| 30 % | Share of features that must drift to call it *Dataset Drift* |
| 0.55 | Multivariate AUC threshold |
| 5 % / 10 % | Degradation tolerance: F1 / RMSE |
| 1,000 | Bootstrap resamples (analysis and model comparison) |
| 30 / 20 / 50 % | Retraining split: test / validation / train |
| 2 % · CI > 0 · ≤ 5 % | Acceptance criteria C1, C2, C3 |
| 500 / 200 | Labelled rows needed to recommend retraining (total / new) |
| k = 3 | Persistence: consecutive drift signals |
| 13.7–24.0 % → 2.7–5.7 % | False alarms without → with Holm correction |
| 341 · 96 % | Automated tests · code coverage |
