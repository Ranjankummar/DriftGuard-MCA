# Research experiments — where things are

| What | Where |
|---|---|
| Simulation engine (strategies A, B, C, C1, Cs; prequential evaluation; metrics; statistics) | `backend/app/ml/experiments.py` |
| Real dataset loader and checks (OpenML Electricity) | `backend/app/ml/real_data.py` |
| Command-line runner (writes `research/results/<suite>/`) | `scripts/run_experiments.py` |
| Earlier false-alarm simulation (Holm vs no correction) | `scripts/simulate_false_alarms.py` → `research/results/false_alarm_simulation.json` |
| Results and their interpretation | `research/results/synthetic/report.md`, `INTERPRETATION.md` |
| Literature review | `research/literature_review/literature_review.md` |
| Explanation for the viva | `docs/PHASE_10_EXPLAINED.md` |

Reproduce the published synthetic results exactly:

```powershell
backend\.venv\Scripts\python.exe scripts\run_experiments.py --suite synthetic --seeds 11 12 13 14 15
```
