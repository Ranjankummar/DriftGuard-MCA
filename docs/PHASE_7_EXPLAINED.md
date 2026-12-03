# Phase 7 — Retraining and Model Comparison (explained for the viva)

## 1. The goal

When labels confirm the model has degraded (Phase 6: *Retraining Recommended*), DriftGuard
can train a **candidate** model and compare it **fairly** with the existing one. Then it
**recommends** whether to replace it. A person decides; nothing is replaced automatically,
and the old model is kept.

## 2. Leak-free by construction

**Data leakage** = information from the test data influencing training or model choice.
It makes a model look better than it really is. DriftGuard prevents it through the **order
of steps**:

```mermaid
flowchart TD
    A[(New labelled data)] --> S{SPLIT FIRST}
    S --> TE[Test 30%<br/>locked away]
    S --> VA[Validation 20%<br/>choose candidate]
    S --> TR[Train 50%]
    R[(Reference labelled data)] --> RC[Old-data check 20%<br/>locked away]
    R --> RT[Reference train 80%]
    TR --> SEL[Try each data strategy x algorithm<br/>fit on train, score on validation]
    RT -. combined strategy .-> SEL
    VA --> SEL
    SEL --> BEST[Best candidate]
    BEST --> RF[Refit on train + validation]
    RF --> CMP{{Compare on the SAME test rows}}
    EX[Existing model<br/>unchanged] --> CMP
    TE --> CMP
    RC --> BC[Old-data check]
    CMP --> D[Decision + approval required]
```

Leakage protections, each checked by a test:
- The test rows are split off **before** anything is fitted or chosen.
- A "spy" test records every row passed to every `fit()` call and confirms **no test row
  is ever used for fitting**.
- Preprocessing (scaling, encoding, imputation) lives *inside* each pipeline, so it is
  fitted on training rows only.
- Automatic checks in every result: splits are disjoint; the target is not an input; no test
  row is an exact copy of a training row; for chronological splits, all training rows are
  older than all test rows.
- The **existing model is never refitted or modified** (tested by comparing its predictions
  before and after).

**Chronological splitting** (`--split chronological`, optionally `--time-column`): the oldest
rows train, then validation, and the **newest** rows are the test set. For time-dependent data
this is essential; a random split would let the model "see the future". The Electricity
dataset in Phase 10 will use it.

## 3. Choosing the candidate

Two decisions are made on the validation set (from the *new* data, because that is the
situation the model must handle now):

| Choice | Options |
|---|---|
| **Data strategy** | `new_only`: learn only the current situation · `combined`: reference + new (more data, but mixes old and new behaviour) |
| **Algorithm** | the **current model's architecture** (`sklearn.clone`: same algorithm and settings, refitted) + standard candidates (logistic/ridge regression, decision tree, random forest) |

A standard candidate identical to the current architecture is skipped, so it is not trained twice.

## 4. Fair comparison

Both models are scored on the **same** independent test rows. The decision uses one primary
metric (macro F1 / RMSE) and a **paired bootstrap**: each of the 1,000 resamples draws the
same rows for both models, so it measures the difference between the *models*, not between
two samples.

**Acceptance criteria** (`ComparisonConfig`, configurable):

| | Criterion | Default |
|---|---|---|
| C1 | Primary metric improves by at least | 2 % |
| C2 | 95 % paired-bootstrap interval of the improvement is entirely above 0 | — |
| C3 | No secondary metric worsens by more than | 5 % |

**Recommend Replacement** = all three pass. **Do Not Replace** = the candidate is worse,
or there is no meaningful improvement. **Inconclusive** = mixed (e.g. improvement too
uncertain or too small).

**Old-data (backward-compatibility) check.** 20 % of the reference labels are held out. If
the candidate is ≥ 10 % worse there, a warning says so: if the old situation returns
(*recurring drift*), the candidate may struggle, so keep the previous model available.

## 5. Results (synthetic scenarios, seed 42)

Primary metric on 600 independent test rows from the new data. "Old data" = change on the
held-out reference rows.

| Model | Scenario | Chosen candidate | Data | Existing → candidate | 95 % CI of improvement | Decision | Old data |
|---|---|---|---|---|---|---|---|
| Credit | stable | current arch. (LogReg) | new only | F1 0.791 → 0.790 (−0.2 %) | [−0.021, +0.021] | **Do Not Replace** | −3.0 % |
| Credit | covariate drift | current arch. (LogReg) | new only | F1 0.768 → 0.772 (+0.4 %) | [−0.008, +0.015] | **Do Not Replace** | −1.0 % |
| Credit | concept drift | random forest | new only | F1 0.717 → 0.765 (+6.6 %) | [+0.003, +0.089] | **Recommend** | −12.6 % ⚠ |
| Credit | both | current arch. (LogReg) | combined | F1 0.713 → 0.770 (+8.1 %) | [+0.031, +0.086] | **Recommend** | −4.2 % |
| Energy | stable | current arch. (RF) | combined | RMSE 14.36 → 15.36 (**worse**) | [−1.77, −0.33] | **Do Not Replace** | −4.7 % |
| Energy | heat wave | current arch. (RF) | combined | RMSE 30.39 → 19.76 (+35 %) | [+5.25, +15.32] | **Recommend** | −7.6 % |
| Energy | concept drift | current arch. (RF) | new only | RMSE 29.82 → 16.33 (+45 %) | [+11.3, +16.0] | **Recommend** | −134 % ⚠ |
| Energy | both | current arch. (RF) | new only | RMSE 71.69 → 20.91 (+71 %) | [+40.2, +62.0] | **Recommend** | −136 % ⚠ |

What these show:
1. **Retraining when nothing changed can make things worse.** Energy stable: the candidate is
   statistically *worse* (it had fewer training rows than the original). The comparison gate
   catches this. "Always retrain on new data" is not a safe policy.
2. **Covariate drift without degradation → no benefit from retraining** (credit: +0.4 %, not
   significant). This agrees with Phase 5 and 6.
3. **Concept drift → the candidate learns only from the new data** (`new_only` chosen), because
   the old relationship no longer applies. Its old-data warning (−134 % for energy) is
   *expected*: the old rules are obsolete, so a model good at the new rules is bad at the old ones.
4. **Heat wave → `combined` was chosen**: the input→output rules didn't change, so more data
   (including the old) helps.
5. **Be honest about margins:** credit concept drift passed C2 only narrowly (interval starts at
   +0.003). A different random seed could make it *Inconclusive*. Phase 10 repeats experiments
   over several seeds for this reason.

## 6. Approval workflow (`model_lifecycle.py`)

```mermaid
stateDiagram-v2
    [*] --> active: first upload
    [*] --> candidate: retraining
    candidate --> active: approve (confirm + approver name<br/>+ reason if against advice)
    candidate --> rejected: reject
    active --> archived: replaced by approved candidate
    archived --> active: rollback (reason required)
```

- Exactly **one active** version per model at any time (tested over many steps).
- **Approve** requires `confirm=True` and the approver's name. If the comparison did **not**
  recommend replacement, a written **override reason** is also required and recorded.
- The previous active model is **archived, never deleted**; **rollback** re-activates it.
- Every action goes into an **audit log** (who, when, what, why).
- In the UI the *Approve* button stays disabled until the box is ticked and a name is
  entered, and also a reason when overriding. This was tested in a real browser.

## 7. Files

| File | Purpose |
|---|---|
| `backend/app/ml/retraining.py` | Splits, leakage checks, candidate search, refit, result + metadata |
| `backend/app/ml/model_comparison.py` | Same-test-set comparison, paired bootstrap, criteria, decision |
| `backend/app/ml/model_lifecycle.py` | Version states, approval, rejection, rollback, audit log |
| `scripts/retrain_model.py` | Command-line retraining; saves the candidate + comparison (replaces nothing) |
| `frontend/src/components/retraining/ModelComparisonCard.jsx` | Comparison table, criteria, approval panel |
| Tests: `test_retraining.py` (21), `test_model_lifecycle.py` (10) | |

Demo:
```powershell
backend\.venv\Scripts\python.exe scripts\retrain_model.py ^
  --model data\sample\regression\baseline_model.joblib ^
  --reference data\sample\regression\reference.csv ^
  --new data\sample\regression\new_covariate_drift.csv --target energy_kwh
```

## 8. Likely viva questions

1. **How do you prevent data leakage?** The test set is split off first and never used for
   fitting or selection (proven by the spy test); preprocessing is inside the pipeline;
   chronological splits for time data; automatic leakage checks in every result.
2. **Why test on the new data and not the reference data?** We want to know which model is better
   *now*. The reference check is reported separately, as a backward-compatibility warning.
3. **Why a paired bootstrap?** Both models are scored on the same rows, so pairing removes the
   noise from "which rows happened to be sampled" and isolates the difference between models.
4. **Why not always retrain with the newest data?** Our energy-stable result shows a retrained model
   can be *worse*. Every candidate must beat the existing model on independent data.
5. **Why keep the old model?** Drift can recur (e.g. seasons). The old-data check warns when a
   candidate has forgotten the old situation, and rollback makes recovery instant.
6. **Why require human approval?** Replacing a production model has consequences that the metrics
   don't capture. The system supplies the evidence; a person takes responsibility for the decision.
