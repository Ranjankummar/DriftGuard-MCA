"""
Export an analysis report (PDF + JSON) and its predictions (CSV) from a RUNNING backend.

    python scripts/export_report.py                 # the most recent analysis
    python scripts/export_report.py <analysis_id>   # a specific one
    python scripts/export_report.py --all           # every analysis

Files are written to reports/exports/ as driftguard_report_<id>.pdf / .json and
driftguard_predictions_<id>.csv (predictions only exist for completed analyses).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def export(client: httpx.Client, analysis_id: str, out: Path) -> list[Path]:
    short = analysis_id[:8]
    written = []
    for params, name in (({"format": "pdf"}, f"driftguard_report_{short}.pdf"),
                         ({"download": "true"}, f"driftguard_report_{short}.json")):
        r = client.get(f"/api/analyses/{analysis_id}/report", params=params)
        r.raise_for_status()
        (out / name).write_bytes(r.content)
        written.append(out / name)
    r = client.get(f"/api/analyses/{analysis_id}/predictions")
    if r.status_code == 200:
        (out / f"driftguard_predictions_{short}.csv").write_bytes(r.content)
        written.append(out / f"driftguard_predictions_{short}.csv")
    return written


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis_id", nargs="?")
    p.add_argument("--all", action="store_true", help="export every analysis")
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--out", type=Path, default=ROOT / "reports" / "exports")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=a.api, timeout=120) as c:
        try:
            c.get("/api/health").raise_for_status()
        except httpx.HTTPError:
            print(f"Backend not reachable at {a.api}. Start it first (start-backend.bat).")
            return 1
        if a.analysis_id:
            ids = [a.analysis_id]
        else:
            items = c.get("/api/analyses", params={"limit": 200}).json()["items"]
            ids = [i["id"] for i in items] if a.all else [i["id"] for i in items[:1]]
        if not ids:
            print("No analyses yet. Run one first (web app or scripts/demo_api_workflow.py).")
            return 1
        for aid in ids:
            try:
                files = export(c, aid, a.out)
            except httpx.HTTPStatusError as e:
                print(f"{aid[:8]}: failed ({e.response.status_code}) {e.response.text[:200]}")
                continue
            print(f"{aid[:8]}: " + ", ".join(f.name for f in files))
    print(f"Saved in {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
