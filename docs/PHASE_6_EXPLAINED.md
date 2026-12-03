# Phase 6 — Recommendation Engine (explained for the viva)

## 1. What it does

Phases 3–5 produce a lot of evidence: validation warnings, per-feature drift, prediction
shifts, anomalies, metrics and confidence intervals. A busy user needs **one clear
answer**. The recommendation engine turns all the evidence into **exactly one** of:

| Recommendation | Meaning |
|---|---|
| **Monitor** | Nothing meaningful has changed. Keep watching. |
| **Investigate** | Warning signs exist, but retraining is not (yet) justified. |
| **Retraining Recommended** | Labels **confirm** the model got worse, **and** there is enough labelled data to build and fairly test a replacement. |

It is **rule-based and transparent**. A machine-learning model deciding about machine-learning
models would itself need to be explained and trusted. Fixed rules can be read, audited and
argued about. Every recommendation lists the 11 rules it checked, with the answer and the
reason for each.

## 2. The decision procedure

```mermaid
flowchart TD
    S([Evidence from validation, drift,<br/>predictions, performance]) --> R1{R1 Labels<br/>available?}
    R1 -- yes --> R2{R2 Degradation<br/>confirmed?}
    R1 -- no --> I
    R2 -- yes --> R3{R3 Enough labelled data<br/>≥500 total, ≥200 new?}
    R2 -- no --> I
    R3 -- yes --> RT[[Retraining Recommended]]
    R3 -- no --> I6[I6 blocked by data] --> INV
    I{Any warning sign?<br/>I1 input drift · I2 multivariate<br/>I3 prediction shift · I4 anomalies<br/>I5 uncertain performance<br/>I7 data quality · I8 policy} -- yes --> INV[[Investigate]]
    I -- no --> MON[[Monitor]]
```

First match wins: **Retrain → Investigate → Monitor.**

## 3. The guarantees (tested on every combination)

A test runs the engine on **504 combinations** (4 drift statuses × 3 prediction statuses ×
8 performance statuses × 2 data sizes × with/without anomalies) and checks each one:

1. The result is always exactly one of the three recommendations.
2. **Retraining only happens when degradation is confirmed by labels** and there is enough
   data. Drift alone never triggers it, whether one feature drifted or all of them.
3. **Without labels, Retraining is impossible.** The strongest outcome is Investigate.
4. Monitor only appears when there is no drift, no prediction shift and no anomaly.
5. `automatic_replacement` is always `False`. The engine never replaces a model;
   Phase 7 requires explicit approval.

Every result also has reasons, next actions and risks.

## 4. Priority

Within **Investigate**, the priority tells the user how urgent it is (first match wins):

| Priority | When |
|---|---|
| **High** | Degradation confirmed but too few labels to retrain; or *Possible Degradation* |
| **Low** | Labels show performance is fine (data changed, model still OK) |
| **High** | Whole-dataset drift, or drift persisted for 3+ consecutive analyses, with performance unknown |
| **Medium** | Partial drift, prediction shift, anomalies, or minor degradation |
| **Low** | Only inconclusive or data-quality signals |

Retraining Recommended is always high; Monitor is always low.

**Drift persistence.** If earlier analyses of the same model are supplied (Phase 8 stores
them), the engine counts how many in a row flagged drift. Persistent drift raises the priority
of Investigate, but **never on its own triggers retraining**. When retraining is recommended
but the drift is not persistent, the engine adds the risk that the change may be temporary.

## 5. Results on all scenarios

| Scenario | With labels | Without labels |
|---|---|---|
| **Credit** stable | Monitor (low) | Monitor (low) |
| **Credit** covariate drift | Investigate (low): data changed, F1 unchanged | Investigate (medium) |
| **Credit** concept drift | **Retraining Recommended** (high) | Monitor (low) ⚠ |
| **Credit** both | **Retraining Recommended** (high) | Investigate (medium) |
| **Energy** stable | Monitor (low) | Monitor (low) |
| **Energy** heat wave | **Retraining Recommended** (high) | Investigate (high): dataset drift + extreme predictions |
| **Energy** concept drift | **Retraining Recommended** (high) | Monitor (low) ⚠ |
| **Energy** both | **Retraining Recommended** (high) | Investigate (high) |

⚠ **The honest limitation.** Concept drift without labels leaves the inputs and the predictions
looking normal. No method can detect it without labels, so the engine says *Monitor*,
and **always attaches the risk**: *"Without labels, concept drift cannot be detected; the model
could be wrong even though the inputs look normal,"* plus the action *"Periodically collect labels."*
For high-stakes models, the policy switch `investigate_when_unlabelled=True` makes every
unlabelled analysis an Investigate. The default is off, to avoid an alert on every batch
(alert fatigue makes people ignore real alerts).

## 6. The policy (all configurable — `RecommendationPolicy`)

| Setting | Default | Why |
|---|---|---|
| `retrain_on_performance` | Degradation Confirmed only | Retraining costs effort and carries risk; act only on confirmed loss |
| `min_labelled_rows_for_retraining` | 500 | Phase 7 splits data into train/validation/test; each part needs enough rows |
| `min_new_labelled_rows_for_retraining` | 200 | The candidate must see enough of the *new* situation to learn it |
| `investigate_on_drift` | Dataset / Partial / Inconclusive | Any real or possible input change deserves a look |
| `investigate_on_validation_warnings` | unseen categories, version mismatch, missing values, … | Data problems can create fake drift or hide real drift |
| `investigate_when_unlabelled` | False | See §5 |
| `persistence_windows` | 3 | One alarm can be chance; three in a row is a pattern |

These are documented policy choices, not scientific constants.

## 7. Bug found by the combination test

The 504-combination test found that when the **only** warning was a prediction anomaly,
the engine said "Investigate" but gave no next action. I added specific actions (inspect the
anomalous rows in the predictions CSV; re-run inconclusive results on more data; compare the
features the multivariate check found most informative) and a fallback, so no recommendation
can come without at least one action.

## 8. Files

| File | Purpose |
|---|---|
| `backend/app/ml/recommendation_engine.py` | Policy, rules, evidence, priority, risks, next actions |
| `backend/app/services/analysis_service.py` | Pipeline now ends with the recommendation |
| `scripts/analyze_model.py` | Prints recommendation, reasons, actions, risks and the rule trace |
| `frontend/src/components/recommendation/RecommendationCard.jsx` | Card with expandable rule table |
| `tests/test_recommendation_engine.py` (30) + pipeline test | |

## 9. Likely viva questions

1. **Why not recommend retraining whenever drift is detected?** Phase 5 showed drift without
   degradation (credit covariate drift: F1 unchanged). Retraining then wastes effort and risks
   fitting a temporary pattern. Only confirmed degradation justifies it.
2. **Why rule-based and not ML-based?** Transparency and auditability: every decision can be
   traced to a rule and a number. There is also no labelled history of "correct
   recommendations" to train such a model on.
3. **What happens with concept drift and no labels?** It cannot be detected by any method. The
   system says so explicitly and recommends collecting labels.
4. **Why does retraining also need enough data?** A candidate trained on too little data, or
   tested on too little, could look better by chance. Phase 7 needs separate training and
   test data for a fair comparison.
5. **Why not replace the model automatically?** A wrong automatic replacement can do more harm
   than drift. A human must review the comparison and approve, and the old model stays available.
