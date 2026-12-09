#!/usr/bin/env python3
"""
Offline ACR RADPEER Clinical Benchmark — OpenRad Shadow Eval
------------------------------------------------------------
Zero external dependencies (stdlib only). Queries OpenRad Shadow Eval
(http://localhost:8500/api/studies) and joins with data/er_cohort/cohort_manifest.json
to generate a full-circle shadow validation report:
  - Per-model latency & end-to-end turnaround time (TAT)
  - ACR RADPEER 1 / 2 / 3 distribution & Concur Rate (%)
  - Per-study Agreements, Missed by AI, and Overcalled by AI vs. Official Report

Exports a timestamped Markdown scorecard to ./data/benchmarks/.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "er_cohort" / "cohort_manifest.json"
BENCH_OUT_DIR = ROOT / "data" / "benchmarks"
RIS_API = "http://localhost:8500/api/studies"


def load_cohort_index() -> dict[str, dict]:
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        studies = json.load(f).get("studies", [])
    return {s["accession_number"]: s for s in studies if s.get("accession_number")}


def fetch_ris_studies() -> list[dict]:
    try:
        with urllib.request.urlopen(RIS_API, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8")).get("studies", [])
    except Exception as exc:
        sys.exit(f"ERROR: Could not reach OpenRad Shadow Eval at {RIS_API}: {exc}")


def main() -> None:
    cohort_idx = load_cohort_index()
    all_rows = fetch_ris_studies()
    ai_rows = [r for r in all_rows if r.get("report_status") != "HISTORICAL_PRIOR"]

    if not ai_rows:
        print("No shadow AI studies found yet. Acquire a few cohort exams first!")
        return

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in ai_rows:
        by_model[r.get("model_version") or "unknown"].append(r)

    lines: list[str] = []
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"# OpenRad Shadow Eval — ACR RADPEER Validation Report ({now_str})\n")
    lines.append("> Automated ACR RADPEER grading is an unvalidated research/educational proxy.\n")

    for model_ver, rows in by_model.items():
        tats = [float(r["turnaround_sec"]) for r in rows if r.get("turnaround_sec") is not None]
        infs = [int(r["inference_ms"]) for r in rows if r.get("inference_ms") is not None]
        scored = [r for r in rows if r.get("radpeer_score") in (1, 2, 3)]
        rp_counts = Counter(r["radpeer_score"] for r in scored)

        lines.append(f"## Model: `{model_ver}` ({len(rows)} shadow studies · {len(scored)} RADPEER-graded)\n")
        if scored:
            concur = (rp_counts[1] / len(scored)) * 100.0
            lines.append(
                f"- **ACR RADPEER Scorecard:** `Score 1 (Concur)={rp_counts[1]} ({concur:.1f}%)` | "
                f"`Score 2 (Minor)={rp_counts[2]}` | `Score 3 (Major)={rp_counts[3]}`"
            )
        if infs:
            lines.append(f"- **Inference Latency:** mean `{statistics.mean(infs):.0f} ms` | median `{statistics.median(infs):.0f} ms` | max `{max(infs)} ms`")
        if tats:
            lines.append(f"- **End-to-End Turnaround (TAT):** mean `{statistics.mean(tats):.2f}s` | max `{max(tats):.2f}s`")
        lines.append("")
        lines.append("| Accession | Role | Prior? | RADPEER | Boxes | Missed by AI | Overcalled by AI | Shadow AI Impression |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |")

        for r in rows:
            acc = r.get("accession_number") or ""
            role = cohort_idx.get(acc, {}).get("role", "—")
            has_prior = "Yes" if r.get("prior_accession") else "No"
            rp = f"**{r['radpeer_score']}**" if r.get("radpeer_score") else "Pending"
            missed = ", ".join(r.get("radpeer_missed") or []) or "—"
            over = ", ".join(r.get("radpeer_overcalled") or []) or "—"
            ai_imp = (r.get("impression") or "—").replace("\n", " ").replace("|", "/")
            n_boxes = len(r.get("detections") or [])
            lines.append(
                f"| `{acc}` | {role} | {has_prior} | {rp} | {n_boxes} | {missed} | {over} | {ai_imp[:95]} |"
            )
        lines.append("")

    report_md = "\n".join(lines)
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = BENCH_OUT_DIR / f"radpeer_benchmark_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    out_file.write_text(report_md, encoding="utf-8")

    print(report_md)
    print(f"Saved Markdown report to: {out_file}")


if __name__ == "__main__":
    main()
