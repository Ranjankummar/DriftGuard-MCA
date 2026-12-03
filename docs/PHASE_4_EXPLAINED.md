# Phase 4 — Drift Detection (explained for the viva)

## 1. What Phase 4 does

Given a **reference** dataset (what the model was built on) and a **new** dataset
(what it sees now), DriftGuard answers, for every input feature:

> *Has this feature's distribution changed? Is the change real, and is it big enough to matter?*

It then gives a verdict for the whole dataset. Every result carries the test used,
the numbers, a status and a plain-English explanation.

```mermaid
flowchart LR
    R[(Reference)] --> T
    N[(New)] --> T
    T{Feature type?} -- numeric --> KS[KS test<br/>+ PSI quantile bins]
    T -- categorical --> CH[Chi-square test<br/>+ PSI per category]
    KS --> H[Holm-Bonferroni<br/>correction across all features]
    CH --> H
    H --> D{Decision matrix<br/>significance x size}
    D --> F[Per-feature status<br/>+ explanation + chart data]
    F --> A[Dataset verdict<br/>share of drifted features]
    R --> MV[Multivariate check<br/>domain classifier AUC]
    N --> MV
    MV --> A
```

## 2. The tests, in simple words

### Kolmogorov–Smirnov (KS) test — numeric features
Draw the **cumulative distribution** of each dataset: a curve rising from 0 to 1 that
shows "what share of values is below x". The KS statistic **D** is the **largest
vertical gap** between the two curves.
- D = 0: identical; D = 1: completely separated. So D also measures *how big* the change is.
- The p-value says how surprising a gap that big would be if nothing had changed.
- **Why KS?** It makes no assumption about the shape of the data (non-parametric) and
  detects *any* kind of change: mean, spread or shape.
- Limitation: with many repeated values (integers like `age` or `hour`) it becomes
  *conservative* (under-reports drift). DriftGuard notes this on such features.

### Chi-square test — categorical features
Build a table: categories × {reference, new} with counts. If nothing changed, each
category's share should be about the same in both. Chi-square measures how far the
observed counts are from what "no change" predicts.
- Effect size: **Cramér's V** (0 = same proportions, 1 = completely different).
- **Reliability rule (Cochran):** the test is only trustworthy when expected counts are
  not too small (none below 1, at most 20 % below 5). DriftGuard **merges rare
  categories** into `__other__` to satisfy this. If that's still impossible, it marks
  the feature **Inconclusive** rather than reporting an unreliable p-value.

### Population Stability Index (PSI) — both types
```
PSI = Σ (new% − reference%) × ln(new% / reference%)
```
- Numeric: split the reference into 10 **quantile** bins (about 10 % of reference data
  each), then see what share of new data falls into each bin. The outer bins are
  open-ended, so values beyond the reference range are counted, not lost.
- Categorical: one "bin" per category; brand-new categories are included.
- Empty bins are floored at 0.0001 (otherwise ln(0) is undefined).
- **Rule-of-thumb bands** (from credit-risk practice — *conventions, not statistical laws*):
  < 0.10 stable · 0.10–0.25 moderate · > 0.25 major.
- **Why PSI as well as a test?** PSI measures *how much* changed, independent of sample
  size. A p-value mostly measures *how sure* we are, and that grows with sample size.

## 3. Why statistical significance is not enough

With 40,000 rows, a test will call a 0.06-standard-deviation shift "significant"
(p < 0.05), although no model would notice it. With 40 rows, a big change can fail to
reach significance. So DriftGuard requires **both** kinds of evidence:

|                      | **PSI < 0.10** (small) | **PSI ≥ 0.10** (sizeable) |
|----------------------|------------------------|---------------------------|
| **adjusted p < 0.05** | Inconclusive — real but tiny | **Drift Detected** |
| **adjusted p ≥ 0.05** | **No Significant Drift** | Inconclusive — big but unconfirmed |

Plus **Insufficient Data** (fewer than 30 non-missing values on either side) and
**Inconclusive** when a test's assumptions fail. Each of these cases is covered by a test.

## 4. Holm–Bonferroni correction (why and how)

Testing 7 features at α = 0.05 is like buying 7 lottery tickets for a false alarm:

    P(at least one false alarm) = 1 − 0.95⁷ ≈ 30 %

**Holm's method** keeps the chance of *any* false alarm across the whole family at ≤ 5 %:
1. Sort the m p-values from smallest to largest.
2. Multiply the smallest by m, the next by m − 1, …, the largest by 1.
3. Make the results non-decreasing and cap them at 1. These are the **adjusted p-values**.

Textbook check (in the tests): raw [0.01, 0.04, 0.03, 0.005] → adjusted [0.03, 0.06, 0.06, 0.02].

Holm is **never less powerful** than plain Bonferroni (which multiplies every p by m),
and it needs no assumption about how the tests relate. Features with insufficient
data are left out of the family.

**A live example from our sample data:** on the *stable* credit file, `debt_to_income`
had raw p = 0.010, which would have been a false alarm. Holm-adjusted p = 0.067: correctly
not significant.

## 5. Experiment: false alarms with and without Holm

`scripts/simulate_false_alarms.py`: 300 repetitions per row; reference and new drawn
from the **same** distribution (so every alarm is false). Synthetic controlled simulation.

| Task | Rows per dataset | Any alarm, **no correction** | Any alarm, **Holm** | Any "Drift Detected" |
|------|-----|-----------------|----------------|------|
| Credit (7 features) | 200 | 23.3 % [18.9–28.4] | 2.7 % [1.4–5.2] | 2.7 % |
| Credit | 1,000 | 23.7 % [19.2–28.8] | 3.0 % [1.6–5.6] | 0.0 % |
| Credit | 5,000 | 24.0 % [19.5–29.1] | 5.7 % [3.6–8.9] | 0.0 % |
| Energy (6 features) | 200 | 13.7 % [10.2–18.0] | 4.3 % [2.6–7.3] | 2.3 % |
| Energy | 1,000 | 23.3 % [18.9–28.4] | 4.0 % [2.3–6.9] | 0.0 % |
| Energy | 5,000 | 19.3 % [15.3–24.2] | 4.3 % [2.6–7.3] | 0.0 % |

*[95 % Wilson confidence intervals.]*

How to read it:
- Without correction, roughly **1 in 4** "nothing changed" comparisons raises a false alarm.
- Holm keeps it **around the promised 5 %** (every interval contains or sits below 5 %).
- Requiring a meaningful PSI as well brings final false "Drift Detected" decisions to
  **≈ 0 %** for 1,000+ rows. At 200 rows, a few slip through because PSI is noisier.
- The uncorrected rate is below the theoretical 30 % because KS is conservative on
  integer features (per-test rate 2.6–4.6 % instead of 5 %).

Full output: `research/results/false_alarm_simulation.json`.

## 6. Results on the sample scenarios

`-` = No Significant Drift. Features marked † were **never changed** by the generator.

**Credit (classification)**

| Scenario | age† | income | credit score | debt/income | loan† | employment | region† | Dataset | AUC |
|---|---|---|---|---|---|---|---|---|---|
| Stable | - | - | - | - | - | - | - | No Significant Drift | 0.53 |
| Covariate drift | - | **DRIFT** | **DRIFT** | inconclusive | - | inconclusive | - | Partial Drift | 0.69 |
| Concept drift | - | - | - | - | - | - | - | No Significant Drift | 0.51 |

**Energy (regression)**

| Scenario | temperature | humidity† | hour† | occupancy | building | day type† | Dataset | AUC |
|---|---|---|---|---|---|---|---|---|
| Stable | - | - | - | - | - | - | No Significant Drift | 0.50 |
| Covariate drift | **DRIFT** | - | - | **DRIFT** | inconclusive | - | Dataset Drift | 0.94 |
| Concept drift | - | - | - | - | - | - | No Significant Drift | 0.50 |

- Every injected shift is caught: as *Drift Detected* when large, as *Inconclusive*
  when real but below the 0.10 PSI threshold.
- **No feature marked † was flagged in any scenario.**
- **Concept drift is invisible** to every input-based method, including the multivariate
  check. This is expected, because the inputs genuinely did not change. Only labels reveal
  it (Phase 5). This is the strongest argument for why DriftGuard never claims drift
  equals degradation, or no drift equals safety.

## 7. Dataset-level verdict

| Status | Rule (configurable) |
|--------|------|
| **Dataset Drift** | ≥ 30 % of tested features have Drift Detected |
| **Partial Drift** | at least one, but fewer than 30 % |
| **Inconclusive** | none drifted, but some are inconclusive or the multivariate check separates the datasets |
| **No Significant Drift** | none of the above |
| **Insufficient Data** | no feature could be tested |

**Multivariate check (domain classifier).** DriftGuard trains a small random forest to
guess "is this row from the new data?". If it can't beat a coin flip (AUC ≈ 0.5), the
datasets look alike as a whole. This catches changes in **combinations** of features that
per-feature tests miss. A test proves it: two features keep identical individual
distributions but flip their correlation; per-feature tests see nothing, the classifier
gets AUC ≫ 0.5.
- It uses **3 × 5-fold repeated cross-validation**. While building this phase, a single
  5-fold run gave AUC 0.542 on stable data, close to the 0.55 threshold. Repeating
  steadied it (under no drift: average 0.504, maximum 0.521 over 12 simulations).
- It is a *supplementary* signal: not part of the Holm family, and blind to concept drift.

## 8. Configurable thresholds (`DriftConfig`)

| Setting | Default | Purpose | Limitation |
|---|---|---|---|
| `alpha` | 0.05 | accepted family-wise false-alarm rate | convention |
| `correction` | holm | `none` only for comparison experiments | none inflates false alarms |
| `psi_moderate` / `psi_major` | 0.10 / 0.25 | practical-size bands | industry rule of thumb |
| `min_samples` | 30 | below → Insufficient Data | rule of thumb; low power near it |
| `psi_max_bins` | 10 (fewer for small n) | ~25 values per bin | PSI is biased upward in small samples |
| `chi2_min_expected` | 5 | Cochran's reliability rule | |
| `dataset_drift_share` | 0.30 | dataset-level threshold | a policy choice, not a statistical one |
| `multivariate_auc_threshold` | 0.55 | "distinguishable" | heuristic margin over 0.5 |
| `persistence_windows` | 3 | consecutive drifting windows before acting | used by Phase 10 |

**PSI small-sample fix.** With no real drift, 100 rows per side and 10 bins, PSI averaged
**0.198**, which looks like "moderate drift" from noise alone. Expected noise is about
(bins − 1) × (1/n₁ + 1/n₂), so DriftGuard uses fewer bins for small samples.
Measured null averages: 0.074 (n=30), 0.064 (n=100), 0.018 (n=1000), all below 0.10.

## 9. Visualisations

Chart-ready data is produced for every feature, and reusable React (Recharts) components
are built and verified with real results:
- `FeatureDriftChart`: PSI per feature, coloured by status, with threshold lines.
- `DistributionChart`: reference vs new histogram (numeric) or category shares (categorical).

Colours: reference = blue, new = orange (checked for colour-blind separation and contrast
on the dark theme). Status colours always come with a text label, never colour alone.
They are placed on the Analysis Results page in Phase 9. A preview is in
`Phase4_drift_charts_preview.png`.

## 10. Files

| File | Purpose |
|------|---------|
| `backend/app/ml/drift_statistics.py` | KS, Chi-square (with rare-category merging), PSI, adaptive bins, Holm, persistence helper |
| `backend/app/ml/drift_detection.py` | Config, decision matrix, explanations, chart data, multivariate check, dataset verdict |
| `scripts/detect_drift.py` | Command-line drift report (`--json` for full output) |
| `scripts/simulate_false_alarms.py` | False-alarm experiment → `research/results/` |
| `frontend/src/components/drift/*`, `utils/chartTheme.js` | Chart components |
| `tests/test_drift_statistics.py` (25), `tests/test_drift_detection.py` (30) | Tests |

## 11. Likely viva questions

1. **Why both KS and PSI?** KS answers "is the change real?" (significance). PSI answers
   "is it big?" (magnitude). Either alone misleads: KS flags trivia in large samples;
   PSI is noisy in small ones.
2. **What does a p-value mean?** The probability of seeing a difference at least this
   large *if there were really no change*. It is **not** the probability that drift exists.
3. **Why Holm and not Bonferroni?** Both control the family-wise error rate; Holm rejects
   at least as often as Bonferroni, so it misses less real drift.
4. **Can drift exist without your system detecting it?** Yes: concept drift (labels needed),
   very small shifts, or too little data. DriftGuard reports these limits instead of
   hiding them.
5. **Does detected drift mean the model is worse?** No. Phase 2 showed covariate drift
   barely affected the credit model. Only labelled evaluation (Phase 5) can confirm degradation.
6. **Where do the PSI thresholds come from?** Industry convention from credit scoring.
   They are documented as configurable rules of thumb, not universal truths.
