# Phase 5 — Prediction and Performance Analysis (explained for the viva)

## 1. Three different questions

| Question | Needs labels? | Module | Can it prove the model got worse? |
|---|---|---|---|
| Did the **inputs** change? | No | Phase 4 — drift detection | No |
| Did the **predictions** change? | No | `prediction_analysis.py` | No |
| Did the model get **less accurate**? | **Yes** | `performance_evaluation.py` | **Yes** |

Only the third question measures what users actually care about. The first two are
early-warning signals, useful because labels often arrive late (you learn whether a
loan defaulted months after approving it).

## 2. Prediction analysis (no labels)

DriftGuard runs the model on the reference data and on the new data, then compares
the outputs with the same tests used for input drift (Phase 4):

| Task | Signal | Test |
|---|---|---|
| Classification | Share of each predicted class | Chi-square + PSI |
| Classification | **Confidence** = highest class probability (only if the model has `predict_proba`) | KS + PSI |
| Regression | Predicted values | KS + PSI |

Both signals are corrected together with Holm. DriftGuard also looks for **anomalies**:
- *more low-confidence predictions* (below 60 % confidence, 5+ points more than reference)
- *new predicted class*: a class the model never predicted on the reference data
- *extreme predictions* (regression): new predictions beyond the reference predictions'
  1st–99th percentile range; about 2 % is normal by construction
- *non-finite predictions* (NaN / infinity)

The model only receives the **feature columns**, never the label. A test shuffles and
deletes the label column and confirms the predictions are identical.

The downloadable **prediction CSV** contains the original rows plus `prediction`, the
class probabilities and `confidence`. When labels exist it adds `correct` (classification)
or `error` (regression).

## 3. Performance evaluation (labels required)

| Classification | Regression |
|---|---|
| Accuracy, balanced accuracy | MAE (average absolute error) |
| Precision, recall, F1 — **macro**-averaged | RMSE (punishes big errors more) |
| ROC-AUC (only with probabilities and ≥ 2 classes) | R² (share of variation explained) |
| Confusion matrix, per-class report | Mean error = **bias** (+ over-, − under-predicting) |

Regression results never contain classification metrics, and vice versa (tested).
Multiclass is supported (macro averaging, one-vs-rest ROC-AUC).

**Without labels, nothing is calculated**: status *Not Evaluated*, with the message
"Actual performance degradation cannot be confirmed or ruled out." This is a scientific
limitation, not a missing feature. Inventing an accuracy figure would be worse than none.

## 4. How "degradation" is decided

Like drift, a verdict needs **statistical evidence and practical size**. It is judged on
**one primary metric chosen in advance** (macro F1, or RMSE), so we cannot go fishing
for whichever metric happens to look worst.

**Bootstrap confidence interval.** We don't know how much the metric would wobble by chance.
So we resample each labelled dataset with replacement 1,000 times, recompute
(new metric − reference metric) each time, and take the middle 95 % of results. If that
whole interval lies on the "worse" side, the decline is statistically clear.

|  | Change ≥ tolerance (5 % F1 / 10 % RMSE) | Change < tolerance |
|---|---|---|
| **95 % CI entirely worse** | **Degradation Confirmed** | Minor Degradation |
| **CI includes no change** | Possible Degradation | No Significant Degradation |
| **CI entirely better** | — | Improved |

Other statuses: *Not Evaluated* (no labels), *Insufficient Labels* (fewer than 30),
*Baseline Unavailable* (no reference labels to compare against).

For speed, the bootstrap uses its own vectorised macro-F1 and RMSE functions. Tests check
that they give the same answer as scikit-learn.

## 5. The central result of the project so far

All four controlled scenarios, both tasks (synthetic data):

**Credit (classification), primary metric macro F1**

| Scenario | Input drift | Prediction shift | Performance | F1 change [95 % CI] |
|---|---|---|---|---|
| Stable | No | No | No Significant Degradation | +0.006 [−0.026, +0.039] |
| Covariate drift | **Partial Drift** | **Drift Detected** | **No Significant Degradation** | +0.001 [−0.029, +0.032] |
| Concept drift | **No** | **No** | **Degradation Confirmed** | −0.044 [−0.074, −0.009] |
| Both | Partial Drift | Drift Detected | Degradation Confirmed | −0.045 [−0.075, −0.011] |

**Energy (regression), primary metric RMSE (kWh)**

| Scenario | Input drift | Prediction shift | Performance | RMSE change [95 % CI] |
|---|---|---|---|---|
| Stable | No | No | No Significant Degradation | +0.46 [−0.44, +1.36] |
| Covariate (heat wave) | Dataset Drift | Drift Detected + extreme predictions | Degradation Confirmed | +13.7 [+10.5, +17.3] (+97 %) |
| Concept drift | **No** | **No** | **Degradation Confirmed** | +17.6 [+16.1, +19.1] (+125 %) |
| Both | Dataset Drift | Drift Detected | Degradation Confirmed | +50.8 [+44.3, +57.6] |

What this proves:
1. **Drift without degradation.** Credit covariate drift changed the inputs and doubled the
   share of predicted defaults (28 % → 51 %), yet F1 did not change. The model correctly
   predicts more defaults for riskier applicants. Retraining would have been wasted effort.
2. **Degradation without drift.** Concept drift left inputs and predictions looking normal,
   while real accuracy fell. Only labels revealed it.
3. **The same drift can matter for one model and not another.** The heat wave doubled the
   energy model's error, because a random forest cannot predict beyond what it saw in
   training. The predicted-vs-actual chart shows predictions flattening at ~380 kWh while
   actual usage reaches 530 kWh.

So DriftGuard **never treats drift as proof of degradation**, and never treats "no drift"
as proof of safety. Phase 6 turns this evidence into Monitor / Investigate / Retrain.

**Be honest about thresholds:** credit concept drift worsened F1 by 5.6 %, just over the 5 %
tolerance. With a 6 % tolerance it would be *Minor Degradation* instead. The tolerance is a
documented, configurable policy choice, not a fact about the data.

## 6. Context notes DriftGuard adds automatically

- **Class balance changed** (credit covariate drift: actual default rate shifted 18 points).
  Accuracy fell 0.817 → 0.784 even though F1 was unchanged. The note explains that accuracy
  is sensitive to class balance and macro F1 / balanced accuracy are more reliable.
- **Systematic bias** (regression): flagged when the average error has grown and is at
  least a quarter of the RMSE. During the heat wave the energy model under-predicts by
  8.8 kWh on average (16.6 kWh on days above 32 °C).
- **Reference independence:** the reference metrics are an honest baseline only if the
  reference rows were not used for training. That is why Phase 2 made `reference.csv`
  from the held-out test set.
- **Partially labelled data:** unlabelled rows are excluded from metrics (and counted),
  but still used for drift and prediction analysis.

## 7. Problems found and fixed while building

| Problem | Fix |
|---|---|
| RMSE explanation said "a drop of 97.5 %" when error *rose* | Wording now says "worse/better by", with "lower is better" stated |
| Bias check missed the heat-wave under-prediction (threshold was 5 % of mean usage) | Bias now judged relative to the error size (≥ 25 % of RMSE) |
| Infinite regression predictions produced nonsense summary statistics | Non-finite values are reported as an anomaly and excluded from the statistics |
| Labels with blanks are read as `1.0`, which didn't match class `1` | `align_labels` converts whole-number floats to the model's integer classes |

## 8. Files

| File | Purpose |
|---|---|
| `backend/app/ml/prediction_analysis.py` | Predictions, probabilities, prediction shift, anomalies, prediction table |
| `backend/app/ml/performance_evaluation.py` | Metrics, confusion matrix, bootstrap, degradation statuses |
| `backend/app/services/analysis_service.py` | Full pipeline: validation → drift → predictions → performance |
| `scripts/analyze_model.py` | Command-line analysis; writes `analysis.json` + `predictions.csv` |
| `frontend/src/components/performance/*` | Confusion matrix, metric comparison, predicted-vs-actual charts |
| Tests: `test_prediction_analysis.py` (14), `test_performance_evaluation.py` (26), `test_analysis_service.py` (5) | |

Demo:
```powershell
backend\.venv\Scripts\python.exe scripts\analyze_model.py ^
  --model data\sample\classification\baseline_model.joblib ^
  --reference data\sample\classification\reference.csv ^
  --new data\sample\classification\new_concept_drift.csv --target default
```

## 9. Likely viva questions

1. **Why not just measure accuracy?** Labels often arrive late or never. Drift and
   prediction checks give early warning, but only labels confirm degradation.
2. **Why macro F1 as the primary metric?** It weighs every class equally, so it isn't
   fooled when the class balance changes (accuracy was, in our covariate scenario).
3. **What is a bootstrap?** Resampling the data with replacement many times to see how
   much a metric varies by chance; this produces a confidence interval with no formula assumptions.
4. **Why choose one primary metric in advance?** With six metrics, one will often look worse
   by chance. Fixing the decision metric beforehand avoids cherry-picking.
5. **Prediction distribution changed. Is the model broken?** Not necessarily. Predictions
   *should* change when the inputs change legitimately (more risky applicants → more
   predicted defaults). Only labels can tell.
6. **Why does the energy model fail in the heat wave?** Tree models can't predict outside
   the range of target values they were trained on. They "flatten" at the highest values
   they have seen.
