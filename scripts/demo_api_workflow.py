"""
Demonstrate the full DriftGuard workflow against a RUNNING backend, over HTTP.

1. Start the backend (start-backend.bat, or: uvicorn app.main:app --port 8000)
2. Run:  python scripts/demo_api_workflow.py [--task regression|classification] [--scenario covariate_drift]

It uploads the sample model and datasets, runs an analysis with labels, prints the
recommendation, trains a candidate if retraining is recommended, and prints the comparison.
It does NOT approve the candidate — do that yourself (API docs or the web app).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
TARGET = {"classification": "default", "regression": "energy_kwh"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--task", choices=list(TARGET), default="regression")
    p.add_argument("--scenario", default="covariate_drift",
                   choices=["stable", "covariate_drift", "concept_drift", "covariate_and_concept_drift"])
    a = p.parse_args()
    folder = ROOT / "data" / "sample" / a.task
    c = httpx.Client(base_url=a.api, timeout=300)

    try:
        h = c.get("/api/health").json()
    except httpx.ConnectError:
        print(f"Backend not reachable at {a.api}. Start it first (start-backend.bat).")
        return 1
    print(f"Backend: {h['status']} (v{h['version']})")

    def post_file(url, path, **data):
        with open(path, "rb") as fh:
            r = c.post(url, files={"file": (path.name, fh)}, data=data)
        r.raise_for_status()
        return r.json()

    m = post_file("/api/models/upload", folder / "baseline_model.joblib", name=f"{a.task} demo model")
    model_id = m["model"]["id"]
    print(f"1. Model uploaded: {m['model']['name']} — {m['version']['estimator']} (version {m['version']['version_number']})")
    ref = post_file("/api/datasets/reference", folder / "reference.csv", model_id=model_id)
    new = post_file("/api/datasets/new", folder / f"new_{a.scenario}.csv", name=f"new ({a.scenario})")
    print(f"2. Datasets uploaded: reference {ref['n_rows']} rows, new {new['n_rows']} rows")

    r = c.post("/api/analyses", json={"model_id": model_id, "reference_dataset_id": ref["id"],
                                      "new_dataset_id": new["id"], "target": TARGET[a.task]})
    an = r.json() if r.status_code == 201 else r.json().get("analysis", {})
    if r.status_code != 201:
        print("Analysis did not complete:", r.json().get("detail"))
        return 1
    res = an["result"]
    print(f"3. Analysis {an['id'][:8]} completed in {an['duration_seconds']}s")
    print(f"   Input drift : {an['drift_status']} {res['drift']['drifted_features']}")
    print(f"   Predictions : {an['prediction_status']}")
    print(f"   Performance : {an['performance_status']}")
    rec = res["recommendation"]
    print(f"   RECOMMENDATION: {rec['status']} (priority {rec['priority']}) — {rec['headline']}")

    if rec["status"] == "Retraining Recommended":
        rt = c.post(f"/api/analyses/{an['id']}/retrain", json={}).json()
        print(f"4. Candidate trained: {rt['chosen_algorithm']} on {rt['data_strategy']} data "
              f"({rt['training_seconds']}s)")
        print(f"   {rt['primary_metric']}: existing {rt['existing_value']:.4f} -> candidate {rt['candidate_value']:.4f}")
        print(f"   DECISION: {rt['decision']} — candidate version {rt['candidate_version_id'][:8]} awaits approval")
    print(f"\nReport:      {a.api}/api/analyses/{an['id']}/report")
    print(f"Predictions: {a.api}/api/analyses/{an['id']}/predictions")
    print(f"API docs:    {a.api}/docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
