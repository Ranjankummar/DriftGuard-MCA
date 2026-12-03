# Synthetic controlled drift experiments

*synthetic controlled experiment* — generated 2026-12-03T12:50:52+00:00 by `scripts/run_experiments.py`. 
Seeds: [11, 12, 13, 14, 15] · runtime 402.9 s · scikit-learn 1.9.1

## Results by stream

Mean ± standard deviation over seeds. Primary metric: macro F1 (classification, higher is better) or RMSE (regression, lower is better). *Delay* = windows from drift onset to the first persistent alarm. *FA rate* = alarms per pre-drift window. *Unnecessary* = model updates before any drift existed.

### classification/covariate_stable

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 0.7763 ± 0.0103 | — | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.02 ± 0.01 | 0.0264 ± 0.0028 | — | — | — |
| B: Periodic (every 5 windows) | 0.7740 ± 0.0057 | — | 5.0 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 | 0.08 ± 0.03 | 0.0262 ± 0.0015 | — | — | — |
| C: Persistence drift-triggered (k=3) | 0.7763 ± 0.0103 | — | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0264 ± 0.0028 | — | — | 0.000 ± 0.000 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 0.7749 ± 0.0090 | — | 0.6 ± 0.9 | 0.8 ± 1.3 | 0.6 ± 0.9 | 0.03 ± 0.02 | 0.0266 ± 0.0025 | — | — | 0.044 ± 0.061 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 0.7763 ± 0.0103 | — | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0264 ± 0.0028 | — | — | 0.000 ± 0.000 |

### classification/covariate_sudden

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 0.7889 ± 0.0046 | 0.7841 ± 0.0061 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0252 ± 0.0040 | — | — | — |
| B: Periodic (every 5 windows) | 0.7891 ± 0.0031 | 0.7839 ± 0.0070 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.08 ± 0.01 | 0.0263 ± 0.0005 | — | — | — |
| C: Persistence drift-triggered (k=3) | 0.7889 ± 0.0046 | 0.7841 ± 0.0061 | 0.0 ± 0.0 | 0.2 ± 0.4 | 0.0 ± 0.0 | 0.02 ± 0.01 | 0.0252 ± 0.0040 | 2.0 ± 0.0 | 100% | 0.000 ± 0.000 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 0.7887 ± 0.0046 | 0.7841 ± 0.0061 | 0.2 ± 0.4 | 0.2 ± 0.4 | 0.2 ± 0.4 | 0.02 ± 0.01 | 0.0244 ± 0.0043 | 0.0 ± 0.0 | 100% | 0.057 ± 0.078 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 0.7889 ± 0.0046 | 0.7841 ± 0.0061 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.02 ± 0.00 | 0.0252 ± 0.0040 | 2.0 ± 0.0 | 100% | 0.000 ± 0.000 |

### classification/covariate_gradual

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 0.7919 ± 0.0086 | 0.7910 ± 0.0098 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0275 ± 0.0015 | — | — | — |
| B: Periodic (every 5 windows) | 0.7944 ± 0.0050 | 0.7940 ± 0.0049 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.07 ± 0.01 | 0.0264 ± 0.0027 | — | — | — |
| C: Persistence drift-triggered (k=3) | 0.7919 ± 0.0086 | 0.7910 ± 0.0098 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0275 ± 0.0015 | 6.0 ± 1.4 | 100% | 0.000 ± 0.000 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 0.7913 ± 0.0090 | 0.7907 ± 0.0098 | 0.4 ± 0.5 | 0.4 ± 0.5 | 0.2 ± 0.4 | 0.02 ± 0.01 | 0.0269 ± 0.0026 | 2.8 ± 1.8 | 100% | 0.057 ± 0.078 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 0.7919 ± 0.0086 | 0.7910 ± 0.0098 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0275 ± 0.0015 | 6.0 ± 1.4 | 100% | 0.000 ± 0.000 |

### classification/covariate_repeated

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 0.7889 ± 0.0037 | 0.7910 ± 0.0036 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0241 ± 0.0014 | — | — | — |
| B: Periodic (every 5 windows) | 0.7872 ± 0.0024 | 0.7883 ± 0.0053 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.09 ± 0.02 | 0.0249 ± 0.0033 | — | — | — |
| C: Persistence drift-triggered (k=3) | 0.7889 ± 0.0037 | 0.7910 ± 0.0036 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0241 ± 0.0014 | 2.0 ± 0.0 | 100% | 0.000 ± 0.000 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 0.7883 ± 0.0024 | 0.7906 ± 0.0027 | 0.4 ± 0.5 | 0.4 ± 0.5 | 0.2 ± 0.4 | 0.02 ± 0.01 | 0.0243 ± 0.0012 | 0.0 ± 0.0 | 100% | 0.057 ± 0.078 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 0.7889 ± 0.0037 | 0.7910 ± 0.0036 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0241 ± 0.0014 | 2.0 ± 0.0 | 100% | 0.000 ± 0.000 |

### classification/concept_sudden

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 0.7524 ± 0.0107 | 0.7452 ± 0.0145 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0299 ± 0.0059 | — | — | — |
| B: Periodic (every 5 windows) | 0.7945 ± 0.0033 | 0.8002 ± 0.0059 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.08 ± 0.01 | 0.0356 ± 0.0048 | — | — | — |
| C: Persistence drift-triggered (k=3) | 0.7695 ± 0.0171 | 0.7679 ± 0.0222 | 0.4 ± 0.5 | 0.4 ± 0.5 | 0.0 ± 0.0 | 0.02 ± 0.01 | 0.0347 ± 0.0115 | 4.5 ± 2.1 | 40% | 0.000 ± 0.000 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 0.7834 ± 0.0090 | 0.7865 ± 0.0116 | 1.6 ± 0.5 | 2.2 ± 0.8 | 0.2 ± 0.4 | 0.04 ± 0.01 | 0.0362 ± 0.0037 | 5.0 ± 4.5 | 100% | 0.057 ± 0.078 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 0.7524 ± 0.0107 | 0.7452 ± 0.0145 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 | 0.0299 ± 0.0059 | — | 0% | 0.000 ± 0.000 |

### regression/covariate_stable

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 18.3044 ± 0.7200 | — | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.15 ± 0.02 | 1.4854 ± 0.2623 | — | — | — |
| B: Periodic (every 5 windows) | 18.5627 ± 0.2511 | — | 5.0 ± 0.0 | 5.0 ± 0.0 | 5.0 ± 0.0 | 0.87 ± 0.11 | 1.4804 ± 0.2209 | — | — | — |
| C: Persistence drift-triggered (k=3) | 18.2204 ± 0.6079 | — | 1.0 ± 0.7 | 2.8 ± 1.9 | 1.0 ± 0.7 | 0.68 ± 0.32 | 1.4422 ± 0.2594 | — | — | 0.104 ± 0.071 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 17.7471 ± 0.5342 | — | 1.8 ± 0.8 | 2.0 ± 0.7 | 1.8 ± 0.8 | 0.52 ± 0.22 | 1.5614 ± 0.2655 | — | — | 0.074 ± 0.026 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 18.2871 ± 0.7244 | — | 0.2 ± 0.4 | 0.8 ± 1.8 | 0.2 ± 0.4 | 0.27 ± 0.22 | 1.4813 ± 0.2560 | — | — | 0.030 ± 0.066 |

### regression/covariate_sudden

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 38.7893 ± 3.7313 | 43.7382 ± 4.3774 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.15 ± 0.03 | 11.7842 ± 1.5015 | — | — | — |
| B: Periodic (every 5 windows) | 24.5278 ± 1.3317 | 26.3273 ± 1.5727 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.95 ± 0.15 | 7.6039 ± 1.2970 | — | — | — |
| C: Persistence drift-triggered (k=3) | 23.9130 ± 1.6467 | 25.5740 ± 1.9265 | 1.4 ± 0.5 | 2.2 ± 1.1 | 0.0 ± 0.0 | 0.51 ± 0.17 | 7.2159 ± 1.7441 | 1.8 ± 0.4 | 100% | 0.086 ± 0.128 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 23.2750 ± 1.5190 | 24.8305 ± 1.9983 | 3.2 ± 0.4 | 3.2 ± 0.4 | 1.2 ± 0.4 | 0.76 ± 0.11 | 5.1269 ± 0.2407 | 0.0 ± 0.0 | 100% | 0.171 ± 0.064 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 23.9796 ± 1.5554 | 25.6585 ± 1.8152 | 1.2 ± 0.4 | 1.8 ± 0.8 | 0.0 ± 0.0 | 0.47 ± 0.18 | 7.2146 ± 1.7462 | 1.8 ± 0.4 | 100% | 0.057 ± 0.128 |

### regression/covariate_gradual

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 35.7374 ± 3.7177 | 40.0725 ± 4.3865 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.15 ± 0.04 | 11.3621 ± 1.7367 | — | — | — |
| B: Periodic (every 5 windows) | 22.1821 ± 0.4369 | 23.3509 ± 0.5231 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.75 ± 0.05 | 3.7782 ± 0.3744 | — | — | — |
| C: Persistence drift-triggered (k=3) | 21.6750 ± 0.8075 | 22.7247 ± 0.8862 | 2.6 ± 0.5 | 3.6 ± 1.5 | 0.0 ± 0.0 | 0.68 ± 0.24 | 3.7618 ± 0.7835 | 1.8 ± 0.4 | 100% | 0.086 ± 0.128 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 22.0408 ± 1.1499 | 23.2742 ± 1.3690 | 4.4 ± 1.5 | 5.4 ± 2.3 | 1.2 ± 0.4 | 1.00 ± 0.38 | 3.3631 ± 0.5642 | 0.2 ± 0.4 | 100% | 0.171 ± 0.064 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 22.2100 ± 0.9843 | 23.4076 ± 1.2083 | 1.8 ± 0.4 | 2.4 ± 1.5 | 0.0 ± 0.0 | 0.51 ± 0.28 | 3.8346 ± 0.7459 | 1.8 ± 0.4 | 100% | 0.057 ± 0.128 |

### regression/covariate_repeated

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 30.0662 ± 2.5935 | 33.2004 ± 3.0550 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.13 ± 0.03 | 12.3319 ± 1.7341 | — | — | — |
| B: Periodic (every 5 windows) | 28.8368 ± 1.0840 | 31.6796 ± 1.2706 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.90 ± 0.10 | 11.4958 ± 0.8871 | — | — | — |
| C: Persistence drift-triggered (k=3) | 25.3002 ± 1.4490 | 27.3126 ± 1.7762 | 2.4 ± 1.3 | 3.0 ± 1.4 | 0.0 ± 0.0 | 0.58 ± 0.22 | 8.8421 ± 1.3906 | 1.8 ± 0.4 | 100% | 0.086 ± 0.128 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 22.4982 ± 1.1101 | 23.8553 ± 1.3755 | 4.4 ± 1.7 | 4.8 ± 1.6 | 1.2 ± 0.4 | 0.86 ± 0.37 | 5.7188 ± 0.5295 | 0.0 ± 0.0 | 100% | 0.171 ± 0.064 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 25.0092 ± 1.6231 | 26.9429 ± 2.0615 | 2.0 ± 1.4 | 2.6 ± 1.7 | 0.0 ± 0.0 | 0.59 ± 0.26 | 8.2031 ± 1.2859 | 1.8 ± 0.4 | 100% | 0.057 ± 0.128 |

### regression/concept_sudden

| Strategy | Overall | Post-drift | Updates | Attempts | Unnecessary | Train s | Stability (std) | Delay | Detected | FA rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A: No retraining | 31.7565 ± 0.7851 | 35.2628 ± 0.9660 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.13 ± 0.01 | 7.8871 ± 0.4116 | — | — | — |
| B: Periodic (every 5 windows) | 22.3273 ± 0.5704 | 23.5363 ± 0.7021 | 5.0 ± 0.0 | 5.0 ± 0.0 | 1.0 ± 0.0 | 0.88 ± 0.12 | 5.4456 ± 0.6139 | — | — | — |
| C: Persistence drift-triggered (k=3) | 21.6218 ± 0.3890 | 22.6539 ± 0.4927 | 1.6 ± 0.5 | 3.0 ± 1.6 | 0.0 ± 0.0 | 0.65 ± 0.29 | 5.5450 ± 0.2250 | 1.8 ± 0.4 | 100% | 0.086 ± 0.128 |
| C1: Drift-triggered, no persistence (k=1) [ablation] | 24.6433 ± 2.5088 | 26.5476 ± 3.1223 | 3.6 ± 1.7 | 4.0 ± 2.4 | 1.2 ± 0.4 | 0.79 ± 0.44 | 5.4864 ± 0.7130 | 0.0 ± 0.0 | 100% | 0.171 ± 0.064 |
| C-strict: persistence k=3, confirmed degradation only [ablation] | 21.7596 ± 0.4257 | 22.8321 ± 0.4887 | 1.0 ± 0.0 | 1.4 ± 0.9 | 0.0 ± 0.0 | 0.41 ± 0.14 | 5.4946 ± 0.2356 | 1.8 ± 0.4 | 100% | 0.057 ± 0.128 |

## Paired comparison: strategy C against each baseline

Differences are C minus baseline, paired by seed, with a t-based 95 % confidence interval. Performance gain > 0 means C was better (for RMSE: lower error). Update difference < 0 means C retrained less.

| Stream | vs | Performance gain [95 % CI] | Update difference [95 % CI] |
|---|---|---|---|
| classification/covariate_stable | A | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_stable | B | +0.0023 [-0.0052, +0.0098] | -5.0 [-5.0, -5.0] |
| classification/covariate_stable | C1 | +0.0014 [-0.0030, +0.0058] | -0.6 [-1.7, +0.5] |
| classification/covariate_stable | Cs | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_sudden | A | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_sudden | B | -0.0002 [-0.0071, +0.0067] | -5.0 [-5.0, -5.0] |
| classification/covariate_sudden | C1 | +0.0002 [-0.0003, +0.0006] | -0.2 [-0.8, +0.4] |
| classification/covariate_sudden | Cs | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_gradual | A | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_gradual | B | -0.0026 [-0.0079, +0.0028] | -5.0 [-5.0, -5.0] |
| classification/covariate_gradual | C1 | +0.0006 [-0.0007, +0.0019] | -0.4 [-1.1, +0.3] |
| classification/covariate_gradual | Cs | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_repeated | A | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/covariate_repeated | B | +0.0017 [-0.0047, +0.0080] | -5.0 [-5.0, -5.0] |
| classification/covariate_repeated | C1 | +0.0005 [-0.0020, +0.0031] | -0.4 [-1.1, +0.3] |
| classification/covariate_repeated | Cs | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| classification/concept_sudden | A | +0.0171 [-0.0120, +0.0462] | +0.4 [-0.3, +1.1] |
| classification/concept_sudden | B | -0.0250 [-0.0449, -0.0050] | -4.6 [-5.3, -3.9] |
| classification/concept_sudden | C1 | -0.0139 [-0.0299, +0.0021] | -1.2 [-2.2, -0.2] |
| classification/concept_sudden | Cs | +0.0171 [-0.0120, +0.0462] | +0.4 [-0.3, +1.1] |
| regression/covariate_stable | A | +0.0841 [-0.0847, +0.2528] | +1.0 [+0.1, +1.9] |
| regression/covariate_stable | B | +0.3424 [-0.1972, +0.8819] | -4.0 [-4.9, -3.1] |
| regression/covariate_stable | C1 | -0.4733 [-0.8612, -0.0854] | -0.8 [-1.8, +0.2] |
| regression/covariate_stable | Cs | +0.0668 [-0.1082, +0.2417] | +0.8 [-0.2, +1.8] |
| regression/covariate_sudden | A | +14.8763 [+12.2007, +17.5520] | +1.4 [+0.7, +2.1] |
| regression/covariate_sudden | B | +0.6148 [-0.6749, +1.9046] | -3.6 [-4.3, -2.9] |
| regression/covariate_sudden | C1 | -0.6380 [-3.9915, +2.7155] | -1.8 [-2.8, -0.8] |
| regression/covariate_sudden | Cs | +0.0666 [-0.1184, +0.2516] | +0.2 [-0.4, +0.8] |
| regression/covariate_gradual | A | +14.0625 [+9.9626, +18.1623] | +2.6 [+1.9, +3.3] |
| regression/covariate_gradual | B | +0.5072 [-0.6822, +1.6965] | -2.4 [-3.1, -1.7] |
| regression/covariate_gradual | C1 | +0.3659 [-1.2719, +2.0037] | -1.8 [-3.8, +0.2] |
| regression/covariate_gradual | Cs | +0.5351 [-0.3292, +1.3994] | +0.8 [+0.2, +1.4] |
| regression/covariate_repeated | A | +4.7660 [+2.2150, +7.3171] | +2.4 [+0.7, +4.1] |
| regression/covariate_repeated | B | +3.5366 [+1.2231, +5.8500] | -2.6 [-4.3, -0.9] |
| regression/covariate_repeated | C1 | -2.8020 [-4.8256, -0.7784] | -2.0 [-5.2, +1.2] |
| regression/covariate_repeated | Cs | -0.2910 [-2.2631, +1.6811] | +0.4 [-0.7, +1.5] |
| regression/concept_sudden | A | +10.1347 [+9.3493, +10.9200] | +1.6 [+0.9, +2.3] |
| regression/concept_sudden | B | +0.7054 [+0.2637, +1.1471] | -3.4 [-4.1, -2.7] |
| regression/concept_sudden | C1 | +3.0214 [-0.3765, +6.4194] | -2.0 [-4.3, +0.3] |
| regression/concept_sudden | Cs | +0.1378 [-0.1907, +0.4662] | +0.6 [-0.1, +1.3] |

## Configuration

```json
{
  "simulation": {
    "initial_windows": 3,
    "train_windows": 3,
    "label_delay": 0,
    "baseline_fraction": 0.3,
    "validation_fraction": 0.3,
    "min_relative_improvement": 0.01,
    "max_reference_rows": 2000,
    "algorithm": "default",
    "drift": {
      "alpha": 0.05,
      "correction": "holm",
      "psi_moderate": 0.1,
      "psi_major": 0.25,
      "psi_max_bins": 10,
      "psi_epsilon": 0.0001,
      "min_samples": 30,
      "chi2_min_expected": 5.0,
      "dataset_drift_share": 0.3,
      "missing_rate_change": 0.05,
      "persistence_windows": 3,
      "multivariate_check": false,
      "multivariate_auc_threshold": 0.55,
      "multivariate_max_rows": 5000,
      "random_seed": 42,
      "chart_bins": 20,
      "chart_max_categories": 15
    },
    "performance": {
      "min_labelled_rows": 30,
      "bootstrap_iterations": 300,
      "confidence_level": 0.95,
      "classification_tolerance": 0.05,
      "regression_tolerance": 0.1,
      "secondary_flag": 0.05,
      "random_seed": 42
    }
  },
  "strategies": [
    {
      "key": "A",
      "name": "A: No retraining",
      "kind": "static",
      "period": 5,
      "persistence": 3,
      "require_performance": true,
      "acceptance_gate": true,
      "evidence": [
        "Degradation Confirmed",
        "Possible Degradation"
      ]
    },
    {
      "key": "B",
      "name": "B: Periodic (every 5 windows)",
      "kind": "periodic",
      "period": 5,
      "persistence": 3,
      "require_performance": true,
      "acceptance_gate": true,
      "evidence": [
        "Degradation Confirmed",
        "Possible Degradation"
      ]
    },
    {
      "key": "C",
      "name": "C: Persistence drift-triggered (k=3)",
      "kind": "persistence",
      "period": 5,
      "persistence": 3,
      "require_performance": true,
      "acceptance_gate": true,
      "evidence": [
        "Degradation Confirmed",
        "Possible Degradation"
      ]
    },
    {
      "key": "C1",
      "name": "C1: Drift-triggered, no persistence (k=1) [ablation]",
      "kind": "persistence",
      "period": 5,
      "persistence": 1,
      "require_performance": true,
      "acceptance_gate": true,
      "evidence": [
        "Degradation Confirmed",
        "Possible Degradation"
      ]
    },
    {
      "key": "Cs",
      "name": "C-strict: persistence k=3, confirmed degradation only [ablation]",
      "kind": "persistence",
      "period": 5,
      "persistence": 3,
      "require_performance": true,
      "acceptance_gate": true,
      "evidence": [
        "Degradation Confirmed"
      ]
    }
  ],
  "seeds": [
    11,
    12,
    13,
    14,
    15
  ],
  "streams": [
    {
      "task": "classification",
      "kind": "covariate",
      "pattern": "stable",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "classification",
      "kind": "covariate",
      "pattern": "sudden",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "classification",
      "kind": "covariate",
      "pattern": "gradual",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "classification",
      "kind": "covariate",
      "pattern": "repeated",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "classification",
      "kind": "concept",
      "pattern": "sudden",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "regression",
      "kind": "covariate",
      "pattern": "stable",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "regression",
      "kind": "covariate",
      "pattern": "sudden",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "regression",
      "kind": "covariate",
      "pattern": "gradual",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "regression",
      "kind": "covariate",
      "pattern": "repeated",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    },
    {
      "task": "regression",
      "kind": "concept",
      "pattern": "sudden",
      "windows": 30,
      "window_size": 300,
      "drift_start": 10
    }
  ]
}
```
