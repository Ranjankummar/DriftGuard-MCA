# Phase 2 — Baseline ML Model (explained for the viva)

## 1. What Phase 2 achieves

DriftGuard monitors a model that **already exists**. Before we can monitor anything we need:

1. **Data** — with a known, controllable "truth" about what changes over time.
2. **A real trained model** — saved the way a real user would upload it (`.joblib`).
3. **Reference and new datasets** — the inputs every later phase works on.

Phase 2 builds all three, reproducibly, and tests them.

## 2. Why synthetic data first?

With real data you never know *for sure* whether drift happened, when, or how big
it was. So you cannot check whether a drift detector is right.

With synthetic data, **we inject the drift ourselves**. If DriftGuard later says
"`annual_income` drifted, `region` did not", we can confirm it, because we wrote
the code that shifted income and left region alone. This is called a
**controlled experiment**, and it is standard practice in drift-detection research.

Limitation (say this in the viva): synthetic data is simpler than reality, so
results on it show the method *works as designed*, not that it works on every real
problem. That is why a real dataset (OpenML Electricity) is added in Phase 10, and
the two kinds of results are always reported separately.

## 3. The key theory: P(X) and P(y | X)

A labelled dataset is generated in two steps, and the code keeps them separate:

| Symbol | Meaning | In code |
|--------|---------|---------|
| **P(X)** | How the inputs are distributed | `CreditDistribution`, `EnergyDistribution` |
| **P(y \| X)** | The rule linking inputs to the label (the "concept") | `CreditConcept`, `EnergyConcept` |

This gives precise definitions:

- **Covariate (data) drift**: P(X) changes, P(y|X) stays the same.
  *Example:* in a recession, applicants have lower incomes, but the link between
  income and default is unchanged.
- **Concept drift**: P(y|X) changes. *Example:* after a policy change, debt predicts
  default much more strongly than before, even though applicants look the same.

```mermaid
flowchart LR
    D[Distribution<br/>P of X] --> G[Generator] --> DF[(Dataset)]
    C[Concept<br/>P of y given X] --> G
    D -. change only this .-> CV[Covariate drift]
    C -. change only this .-> CD[Concept drift]
```

**Important consequence:** concept drift is *invisible* to tests that only look at the
inputs. The test `test_concept_drift_keeps_inputs_but_changes_label_relationship`
proves this: the feature columns are byte-for-byte identical, yet the labels differ.
This is why DriftGuard needs actual labels to confirm real performance problems.

## 4. Drift patterns over time

For the research phase, data arrives in **windows** (batches over time). The
`drift_weight` of a window is the share of its rows drawn from the drifted regime.

| Pattern | Drift weight by window (drift starts at window 3) |
|---------|------|
| Stable  | 0 0 0 0 0 0 0 0 |
| Sudden  | 0 0 0 1 1 1 1 1 |
| Gradual | 0 0 0 ¼ ½ ¾ 1 1 |
| Repeated (recurring) | 0 0 0 1 1 0 0 1 |

The true weights are saved in a **separate** `_truth.csv` file. Later we compare
*when DriftGuard raised an alarm* with *when drift really started* to measure
**detection delay** and **false alarm rate**.

## 5. Training the baseline correctly

```mermaid
flowchart TD
    A[(development.csv<br/>6000 rows)] --> S{Random stratified split}
    S --> TR[Train 60 %<br/>3600]
    S --> VA[Validation 20 %<br/>1200]
    S --> TE[Test 20 %<br/>1200]
    TR --> F[Fit 3 candidate algorithms]
    F --> V[Score each on Validation]
    VA --> V
    V --> B[Pick the best]
    B --> R[Refit best on Train + Validation]
    R --> E[Score ONCE on Test]
    TE --> E
    E --> M[[baseline_model.joblib]]
    TE --> REF[(reference.csv)]
```

**Why three parts?**
- **Train** — the model learns from it.
- **Validation** — used to *choose* between algorithms. Because it influences a
  decision, its score is slightly optimistic.
- **Test** — touched **once**, after every decision is made, so its score is an honest
  estimate of performance on new data. Using it earlier would be **data leakage**.

**Stratified** means each part keeps the same share of defaults (~32 %), so no part
is accidentally easier or harder. A test checks the three parts never share a row.

**Why the test set becomes `reference.csv`:** the reference dataset must represent
the training distribution (for drift comparison) *and* give an unbiased reference
performance. The held-out test set does both. If we used training rows instead, the
reference accuracy would be inflated, and every new batch would look like it got
worse.

**Candidates compared:**

| Classification (choose by F1) | Regression (choose by RMSE) |
|------------------------------|-----------------------------|
| Logistic Regression | Ridge (linear) Regression |
| Decision Tree | Decision Tree |
| Random Forest | Random Forest |

## 6. Why save a Pipeline?

The saved `.joblib` is a scikit-learn **Pipeline**: `preprocess → model`.

- `StandardScaler` rescales numeric columns.
- `OneHotEncoder` turns categories into 0/1 columns.

Because the preprocessing is *inside* the saved file, DriftGuard never has to guess
how data was prepared, so predictions can't silently change (a project requirement).
The pipeline also:
- ignores unexpected extra columns (`remainder="drop"`), and
- does not crash on a category it has never seen (`handle_unknown="ignore"`).
Both behaviours are tested.

The `.metadata.json` file stores the feature list and order, the algorithm, split
sizes, seed, metrics, a fingerprint of the exact data used, and the
**scikit-learn version**. That matters because a joblib model is only guaranteed to
load in the same scikit-learn version that saved it.

## 7. Results (synthetic data, seed 42)

### Model selection on the validation set

| Task | Algorithm | Primary metric |
|------|-----------|---------------|
| Credit | **Logistic Regression** ✓ | F1 0.791 |
| Credit | Random Forest | F1 0.751 |
| Credit | Decision Tree | F1 0.717 |
| Energy | **Random Forest** ✓ | RMSE 15.13 |
| Energy | Decision Tree | RMSE 19.82 |
| Energy | Ridge Regression | RMSE 34.66 |

**Why does Logistic Regression win for credit?** The true label rule *is* a logistic
formula, so the simplest model matches it exactly. For energy, the true rule has a
squared temperature term and building-specific effects that a straight line can't
capture, so the flexible forest wins. Lesson: *no algorithm is best for every problem*,
which is why we compare candidates instead of assuming.

### Final held-out test scores (this is the reference performance)

- Credit: accuracy 0.817, F1 (macro) 0.782, ROC-AUC 0.884
- Energy: MAE 10.86 kWh, RMSE 14.05 kWh, R² 0.913

### Sanity check across scenarios (confirms the generator, *not* research results)

| Scenario | Credit F1 | Credit ROC-AUC | Energy RMSE | Energy R² |
|----------|-----------|---------------|-------------|-----------|
| Reference | 0.782 | 0.884 | 14.05 | 0.913 |
| Stable | 0.788 | 0.879 | 14.51 | 0.909 |
| Covariate drift | 0.783 | 0.868 | 27.74 | 0.866 |
| Concept drift | 0.739 | 0.830 | 31.61 | 0.670 |
| Both | 0.738 | 0.818 | 64.83 | 0.649 |

**The most important insight of this phase:** covariate drift barely changed the
credit model's F1, but nearly doubled the energy model's error. Why?
- The credit model (logistic) learned the *true* rule, so it still applies to
  poorer applicants.
- The energy model (random forest) **cannot extrapolate**: it never saw 29 °C heat
  waves, so it predicts using the hottest days it did see.

So **data drift does not automatically mean worse performance**. That is exactly
why DriftGuard recommends *Investigate* (not *Retrain*) when it sees drift without
labels, and only recommends retraining when labelled evidence confirms degradation.

## 8. Reproducibility

- Every random step uses a seed. Seeds are listed in `data/sample/manifest.json`
  with a fingerprint (hash) of each file.
- Random forests run with `n_jobs=1`. While building this phase I found that the
  parallel version gave results differing by about 1×10⁻¹³ between two identical
  calls, because the computer adds the 300 trees' outputs in a varying order.
  Single-threaded execution makes results **bit-for-bit identical**.
- Verified: deleting and regenerating all data, then retraining, gives byte-identical
  CSVs and identical metrics.
- After saving, the script **reloads the `.joblib` file** and confirms it predicts
  exactly what the in-memory model predicted.

## 9. Files created

| File | Purpose |
|------|---------|
| `backend/app/ml/synthetic_data.py` | Generators, drift scenarios, time streams |
| `backend/app/ml/baseline_training.py` | Split, model selection, refit, metadata, saving |
| `backend/app/ml/performance_evaluation.py` | Classification + regression metrics (extended in Phase 5) |
| `scripts/generate_sample_data.py` | Writes all sample + stream CSVs and the manifest |
| `scripts/train_baseline.py` | Trains, saves, reloads-and-verifies, sanity-checks |
| `backend/tests/test_synthetic_data.py` | 23 tests |
| `backend/tests/test_baseline_training.py` | 16 tests |
| `data/sample/README.md` | Data dictionary |

## 10. Likely viva questions

1. **What is the difference between data drift and concept drift?** Data (covariate)
   drift: the inputs change, P(X). Concept drift: the input→output relationship
   changes, P(y|X). Concept drift cannot be seen without labels.
2. **Why not evaluate on the training data?** The model has memorised it, so the
   score would be over-optimistic. Only unseen data gives an honest estimate.
3. **What is data leakage?** When information from the evaluation data influences
   training or model choice. We prevent it with a separate test set used once.
4. **Why macro-averaged F1?** It averages the score of each class equally, so a model
   can't look good just by predicting the majority class. It also works for
   multiclass problems.
5. **Why is R² reported for regression instead of accuracy?** Accuracy means "exactly
   right", which makes no sense for continuous numbers. MAE/RMSE measure error size;
   R² measures the share of variation explained.
6. **Is your data realistic?** It is plausible but simplified. That is a deliberate
   choice for controlled testing. Real-world validation comes in Phase 10.
