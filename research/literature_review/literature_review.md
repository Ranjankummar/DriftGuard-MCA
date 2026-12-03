# Literature review and research positioning

*Prepared in Phase 10 before interpreting any experiment results. Sources were located by web
search on 3 December 2026; all are listed at the end with links. Summaries are in my own words.*

## 1. Drift, its detection and its adaptation

- **Two bodies of work.** The literature separates *drift detection* (has the distribution changed?)
  from *drift adaptation* (how should the model change?). Classic detectors include DDM (Gama et al.
  2004), ADWIN (Bifet & Gavaldà 2007) and Page–Hinkley; adaptation ranges from simple retraining to
  adaptive ensembles. [Lu et al., *Learning under Concept Drift: A Review*; *Retrain, Alert, or Rollback?*]
- **Retraining needs a trigger.** In the "simple retraining" family, a new model is trained on recent data
  to replace the obsolete one, and an explicit detector decides *when*. [Lu et al.]
- **Statistical two-sample testing for shift.** Rabanser, Günnemann & Lipton (NeurIPS 2019, *Failing Loudly*)
  studied dataset-shift detection as two-sample hypothesis testing, including univariate tests aggregated with
  a Bonferroni correction, and found domain-discriminating (classifier) approaches useful for characterising
  shifts. DriftGuard follows the same pattern: per-feature KS/χ² tests with Holm correction (a uniformly more
  powerful relative of Bonferroni) plus a domain-classifier check.

## 2. When to retrain: periodic vs drift-triggered

| Study | Setting | Finding relevant to DriftGuard |
|---|---|---|
| *When to Retrain* (arXiv 2608.19488, 2026) | Synthetic + real streams; periodic, error-threshold, ADWIN-triggered and no-retrain policies; thousands of runs | Without incremental updates, **simple periodic retraining significantly beat both reactive policies under abrupt and gradual drift**; the ranking **reversed under recurring drift**. Reactive thresholds were calibrated to allow at most one pre-drift false alarm. |
| *Prepared for the Unknown* (arXiv 2510.10320) | Industrial capacity-forecasting models | Drift-based retraining reached accuracy **comparable** to periodic retraining in most cases, while retraining 50–67 % less often. |
| *Sustainable ML Retraining* (arXiv 2506.13838) | Failure-prediction models | Drift-informed retraining usually used **less energy** than periodic retraining when the detector was well chosen. |
| *Cost-Effective Retraining* (Mahadevan & Mathioudakis, arXiv 2310.04216) | Retrain-or-keep decisions with costs | Most detectors retrain whenever drift is detected and ignore retraining cost; a cost-aware policy made fewer retraining decisions and lower total cost. |
| Malware drift study (arXiv 2502.14135) | Malware classifiers | Drift-aware retraining gave results comparable to periodic retraining. |
| Industrial delays study (Simonetto et al., Univ. Luxembourg) | Financial transaction systems | Formalised retraining under realistic label/processing **delays**; periodic retraining is the usual industry practice. |

**Takeaway for the research question:** the evidence is mixed. Periodic retraining is a strong baseline for
accuracy; drift-triggered retraining tends to win on **cost** (fewer updates) and under **recurring** drift.
So DriftGuard's hypothesis must be tested against a periodic baseline, and a loss on accuracy in some regimes
is a plausible, publishable outcome, not a failure.

## 3. Persistence, false alarms and combining signals

- **Threshold trade-off.** A lenient detection threshold delays detection; a strict one causes frequent false
  alarms and excessive adaptation. Recent work argues that no single fixed threshold is optimal and adapts the
  threshold or verifies alarms after the fact. [*Autonomous Concept Drift Threshold Determination*, arXiv 2511.09953;
  AAAI paper on drift thresholds]
- **Alarm semantics.** Benchmarks classify alarms as true detections (within a window after onset), repeated
  alarms or false alarms. [*Yet Another Concept Drift Benchmark?*, arXiv 2611.33424] DriftGuard reports one
  alarm per persistent run, a detection delay from the known onset, and false alarms before onset.
- **Error-based detectors can trigger "retrain" on pure covariate drift.** A 2026 diagnostic study found that
  calibrated error-stream detectors still alarmed on a pure covariate stream with an (incorrect) retrain action.
  [*What Changed?*, arXiv 2609.27865] This supports separating *drift* evidence from *performance* evidence, as
  DriftGuard does.
- **Multiple signals.** Combining detection signals reduces reliance on one indicator and its false alarms
  [CDCSDE, arXiv 2012.04759]; a granted patent describes retraining when data-drift, concept-drift and
  model-drift flags are combined with an overall score [US patent 12462192]. A recent framework argues the
  right response to suspected drift is sometimes to **alert a human** rather than retrain, especially when labels
  are scarce or delayed [*Retrain, Alert, or Rollback?*, arXiv 2611.02251]: close in spirit to DriftGuard's
  *Investigate* recommendation.
- **How much post-drift data is enough?** Detectors say *that* drift happened, not how much new data a reliable
  retrain needs [*When to Retrain after Drift*, arXiv 2603.09024]. DriftGuard's persistence requirement has a side
  effect here: waiting k windows gives the candidate k windows of post-drift data.

## 4. The Electricity benchmark

- OpenML 151 (ELEC2): 45,312 half-hourly records from 7 May 1996 to 5 December 1998, nine attributes,
  target UP/DOWN = price change relative to a 24-hour moving average, no missing values. [OpenML data page]
- **Caveat (Žliobaitė 2013):** labels are strongly autocorrelated. A naive rule that repeats the previous label
  reaches about 85 % accuracy, versus about 51 % if records were independent, so accuracy gains on this dataset can
  come from exploiting autocorrelation rather than from good adaptation. DriftGuard therefore reports the naive
  baseline next to its results and compares strategies **with each other**, not against published accuracies.
- Real data has **no drift ground truth**, so detection delay and false-alarm rate cannot be measured there
  (also noted by recent Electricity studies that avoid assigning recovery times to unannotated drifts).

## 5. Positioning and the novelty question

The individual ingredients of DriftGuard's strategy C are **not new**:
- statistical two-sample tests with multiple-testing correction (Rabanser et al. 2019 and earlier);
- requiring evidence before acting, and handling false alarms (threshold/alarm-verification literature);
- combining data-drift and performance signals (CDCSDE; the patent above);
- preferring human review over automatic retraining (*Retrain, Alert, or Rollback?*).

**No claim of novelty is made for the strategy itself.** What this project contributes is:
1. an **integrated, explainable** framework that keeps input drift, prediction shift and labelled performance
   evidence separate, with every decision traceable to documented rules and statistics;
2. a **controlled, reproducible evaluation** of a persistence-based trigger against static and periodic baselines,
   with ablations isolating the contribution of persistence (k = 1) and of the evidence rule (C-strict), using
   known ground truth on synthetic streams and a real benchmark with its caveats;
3. **honest reporting** of where the approach does and does not help, including cases where periodic retraining is
   better.

A proper claim of novelty would need a systematic review (e.g. following PRISMA) beyond the scope of this project.

## Sources

- When to Retrain: An Empirical Study of Retraining Policies for Streaming ML Under Concept Drift, Budget, and Latency Constraints — https://arxiv.org/pdf/2608.19488
- Prepared for the Unknown: Adapting AIOps Capacity Forecasting Models to Data Changes — https://arxiv.org/pdf/2510.10320
- Sustainable Machine Learning Retraining: Optimizing Energy Efficiency Without Compromising Accuracy — https://arxiv.org/pdf/2506.13838
- Cost-Effective Retraining of Machine Learning Models (Mahadevan, Mathioudakis) — https://arxiv.org/html/2310.04216
- Cluster Analysis and Concept Drift Detection in Malware — https://arxiv.org/pdf/2502.14135
- On the impact of industrial delays when mitigating distribution drifts (Simonetto et al.) — https://orbilu.uni.lu/bitstream/10993/62929/1/on_the_impact_of_industrial_delays_when_mitigating_distribution_drifts_an_empirical_study_on_real_world_financial_systems.pdf
- Learning under Concept Drift: A Review (Lu et al.) — https://arxiv.org/pdf/2004.05785
- Retrain, Alert, or Rollback? A Three-Response Decision Framework for Production ML Under Concept Drift — https://arxiv.org/pdf/2611.02251
- When to Retrain after Drift: A Data-Only Test of Post-Drift Data Size Sufficiency — https://arxiv.org/pdf/2603.09024
- Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift (Rabanser, Günnemann, Lipton, NeurIPS 2019) — https://arxiv.org/pdf/1810.11953
- Autonomous Concept Drift Threshold Determination — https://arxiv.org/html/2511.09953v1
- What Changed? Drift Detection with Real, Virtual, and Incomparable Diagnosis — https://arxiv.org/pdf/2609.27865
- Yet Another Concept Drift Benchmark? A Principled Framework for Evaluating Drift Detectors — https://arxiv.org/pdf/2611.33424
- Concept Drift and Covariate Shift Detection Ensemble (CDCSDE) — https://arxiv.org/pdf/2012.04759
- US patent 12462192: Adaptive retraining of an AI model by detecting a data drift, a concept drift, and a model drift — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12462192
- How good is the Electricity benchmark for evaluating concept drift adaptation (Žliobaitė 2013) — https://arxiv.org/pdf/1301.3524
- OpenML dataset 151 "electricity" — https://api.openml.org/d/151
