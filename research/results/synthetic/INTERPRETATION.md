# What the synthetic experiments show (and what they do not)

This note interprets `report.md` in the same folder. All numbers come from one execution of
`python scripts/run_experiments.py --suite synthetic` (seeds 11–15, about 400 s, scikit-learn 1.9.1).
Nothing here was adjusted after the run. The design choices for strategy C (evidence pooled since
deployment, evidence ∈ {Confirmed, Possible}, k = 3, 1 % acceptance gate) were fixed on **pilot seeds 1–2**
before seeds 11–15 were run.

**Type of evidence:** *synthetic controlled experiment*. The drift is generated, so its type and start
window are known. The results show how the strategies behave under these particular generators, model
types and thresholds. They do **not** show how the strategies behave on real production data.

## Research question

> Does persistence-based drift-triggered retraining (C) keep predictive performance while avoiding
> unnecessary model updates, compared with no retraining (A) and periodic retraining (B)?

**Short answer: partly.** In 8 of the 10 streams, C matched or beat periodic retraining while making
far fewer updates. It clearly lost on one stream, a small concept drift in classification. Persistence
(k = 3) did **not** consistently beat the k = 1 ablation (C1).

## Findings

### 1. Benign covariate drift (classification): C alarmed but correctly did not retrain

The classification streams with covariate drift change P(X) but keep P(y|X) fixed. On these streams
the logistic-regression model loses almost nothing.

- C detected the drift in 100 % of seeds, with a delay of 2–6 windows. It made **0 updates**.
- B made 5 updates per run. On these three streams, and on the stable classification stream, the
  confidence interval of the performance difference between C and B includes zero.

So C saved 5 updates per run with no measurable performance cost. This is the behaviour the framework
is designed for: drift is reported and explained, but because performance did not degrade, the model
was not replaced. It also illustrates in practice the rule "drift does not prove degradation".

### 2. Harmful drift in regression: C matched or beat B with fewer updates

On the regression streams, drift raised the error of a static model a lot: RMSE rose from about 18 to
30–44. Against A (no retraining), C's improvement is significant on all four drifting regression streams
(for example, RMSE was 14.9 lower on the sudden-drift stream). Against periodic retraining B:

| Stream | C − B performance (RMSE gain, 95 % CI) | C − B updates |
|---|---|---|
| covariate sudden | +0.61 [−0.67, +1.90] — no clear difference | −3.6 |
| covariate gradual | +0.51 [−0.68, +1.70] — no clear difference | −2.4 |
| covariate repeated | **+3.54 [+1.22, +5.85] — C better** | −2.6 |
| concept sudden | **+0.71 [+0.26, +1.15] — C better** | −3.4 |

C made 0 updates before the drift began on every drifting stream, compared with 1 for B.

### 3. The clear failure: small concept drift in classification

On `classification/concept_sudden`, C was **significantly worse than B**: F1 was 0.025 lower
(CI [−0.045, −0.005]).

- C detected the drift in only 40 % of seeds. C-strict detected it in 0 %.
- The concept change lowers F1 by about 5 %. That is the same size as the 5 % degradation tolerance,
  so the evidence rarely reaches "Possible" or "Confirmed".
- The input distribution does not change in this scenario, so input drift tests cannot help.

This is the main weakness of a strategy that waits for statistical evidence. A schedule (B) retrains
regardless of evidence, so it catches small concept changes that a cautious trigger misses. A lower
tolerance would catch this drift but cause more false alarms elsewhere. That trade-off was **not**
tuned on the test seeds.

### 4. Persistence (k = 3) versus no persistence (k = 1): mixed

- On the classification streams, the k = 1 ablation made 0.2–0.6 updates per run before any drift
  existed, and C made 0. C1's false-alarm rate there was 0.04–0.06 per pre-drift window; C's was 0.
  On the drifting regression streams C's false-alarm rate was also lower (0.09 vs 0.17), but on the
  stable regression stream it was not (0.10 for C vs 0.07 for C1).
- On `regression/covariate_repeated`, C1 was **significantly better** than C: RMSE was 2.80 lower,
  CI [0.78, 4.83] in C1's favour. When drift keeps recurring, waiting for three windows costs accuracy.
- On `regression/covariate_stable`, C1 was also significantly better: RMSE was 0.47 lower. This is
  explained in point 5.
- On the other streams the confidence intervals include zero.

So persistence reduces unnecessary updates on classification, but it is not a free improvement. Under
recurring drift, reacting quickly paid off.

### 5. "Unnecessary" updates are not always useless (regression, stable stream)

The regression baseline is a random forest trained on 3 windows. With more data, it keeps improving
even when nothing drifts. Because of this:

- C made 1.0 ± 0.7 updates per run on the stable regression stream, and its false-alarm rate was 0.10.
  The evidence came from the performance check, which found the old model worse than the new ones it
  was compared against. The acceptance gate allowed these updates because each candidate really was
  better.
- C1 retrained more often and reached the lowest RMSE.

The metric "unnecessary update" in this study means *an update made before any drift existed*. It does
not mean *an update that did not help*. When reading the update counts, keep that definition in mind.

## How this relates to the literature

The literature review summarises *When to Retrain* (arXiv 2608.19488). It reports that simple periodic
retraining beat reactive policies under abrupt and gradual drift, and that the order reversed under
recurring drift. The results here partly agree and partly differ:

- **Recurring drift:** consistent with that study. Drift-triggered policies beat periodic retraining,
  and the fastest reactive variant (C1) did best.
- **Abrupt and gradual drift (regression):** C was **not worse** than periodic retraining, and C was
  better on the sudden concept-drift stream. One possible reason is that C pools evidence and has an
  acceptance gate, which the policies in that study did not have. The setups also differ in many other
  ways (generators, models, window sizes, number of seeds), so this is an observation, not a
  contradiction.
- **Small concept drift (classification):** consistent with the general finding that periodic
  retraining is a strong baseline.

## Limits of this evidence

1. **Synthetic data only.** The real-world suite (OpenML Electricity) has **not** been run here, because
   this build environment could not reach openml.org. No Electricity numbers are reported anywhere in
   the project. To produce them, run `python scripts/run_experiments.py --suite electricity` on a
   machine with internet access, or place the CSV at `data/real/electricity.csv`.
2. **Five seeds.** The confidence intervals are wide. Several "no clear difference" results could turn
   out either way with more seeds.
3. **Multiple comparisons.** Forty paired comparisons were made, and the 95 % confidence intervals are
   not corrected for that. About two of the nine significant results could be chance. The regression
   results against A are far beyond that threshold.
4. **One configuration.** The windows, the tolerance (5 % F1 / 10 % RMSE), k = 3 and the period of 5
   were fixed in advance. Other values could change the rankings, especially in finding 3.
5. **No label delay.** Labels arrive immediately (`label_delay = 0`). With delayed labels, every
   strategy that needs performance evidence would react later.
6. **No novelty claim.** Persistence rules, periodic baselines and acceptance gates all already exist
   in the literature. The contribution is the integrated, explainable framework and this honest
   controlled comparison.

## One-sentence summary for the viva

> On synthetic streams, persistence-based retraining kept performance equal to or better than periodic
> retraining in most scenarios while making 2–5 fewer model updates per run, and it never retrained
> during benign covariate drift. It missed a small concept drift that only changed P(y|X), where
> periodic retraining did better. Reacting without persistence was better under recurring drift.
