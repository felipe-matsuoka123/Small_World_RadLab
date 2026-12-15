"""
Small World Rad Lab — Centralized Live Pipeline & ACR RADPEER Evaluation Server (Port 8500)
----------------------------------------------------------------------------------
Routes:
  - `/`         : Live animated ER pipeline visualizer (X-Ray Rooms -> PACS -> Human Radiologist
                  & Apache Airflow Shadow AI DAG -> ACR RADPEER)
  - `/reports`  : Side-by-side Human Radiologist vs. MedGemma Shadow Report & RADPEER scorecard
  - `/api/*`    : Study audit records, live telemetry, batch acquisition, Orthanc image proxy, reset
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import threading
import time
from pathlib import Path

import psycopg2
import psycopg2.extras
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel

from dicom_sender import (
    get_active_cohort_cases,
    render_cohort_thumbnail_png,
    send_cohort_case_cstore,
)

AUDIT_DB_DSN = os.getenv(
    "AUDIT_DB_DSN",
    "dbname=openrad_audit user=openrad password=openrad_local_dev host=postgres port=5432",
)
ORTHANC_URL = os.getenv("ORTHANC_URL", "http://orthanc:8042")
INFERENCE_URL = os.getenv("INFERENCE_URL", "http://inference:8000")
PUBLIC_ORTHANC_URL = os.getenv("PUBLIC_ORTHANC_URL", "http://localhost:8042")
PUBLIC_AIRFLOW_URL = os.getenv("PUBLIC_AIRFLOW_URL", "http://localhost:8081")
UI_DIR = Path(__file__).resolve().parent
PIPELINE_HTML_PATH = UI_DIR / "pipeline_ui.html"
REPORTS_HTML_PATH = UI_DIR / "reports_ui.html"

app = FastAPI(title="Small World Rad Lab", version="1.0.0")


class PipelineEventIn(BaseModel):
    study_key: str
    accession_number: str = ""
    patient_name: str = ""
    source_aet: str = "XRAY_ROOM_01"
    stage: str
    status: str = "ok"
    detail: dict = {}


class AcquireRequest(BaseModel):
    case_id: str | None = None
    source_aet: str = "XRAY_ROOM_01"


class BatchRequest(BaseModel):
    count: int = 1
    rooms: list[str] = ["XRAY_ROOM_01", "XRAY_ROOM_02", "XRAY_ROOM_03"]


class InferenceConfigIn(BaseModel):
    enable_thinking: bool


class PromptConfigIn(BaseModel):
    report_system_prompt: str | None = None
    radpeer_system_prompt: str | None = None
    reset: bool = False


def _insert_pipeline_event(
    study_key: str,
    stage: str,
    accession: str = "",
    patient_name: str = "",
    source_aet: str = "XRAY_ROOM_01",
    status: str = "ok",
    detail: dict | None = None,
) -> None:
    with psycopg2.connect(AUDIT_DB_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO pipeline_events (study_key, accession_number, patient_name, source_aet, stage, status, detail)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                (study_key, accession, patient_name, source_aet, stage, status, json.dumps(detail or {})),
            )
        conn.commit()


def _dispatch_acquire_thread(case_id: str, source_aet: str) -> None:
    try:
        info = send_cohort_case_cstore(case_id=case_id, source_aet=source_aet)
        _insert_pipeline_event(
            study_key=info["study_key"],
            stage="ACQUIRED",
            accession=info["accession_number"],
            patient_name=info["patient_name"],
            source_aet=source_aet,
            detail={
                "case_id": case_id,
                "views": info["views"],
                "indication": info["indication"],
                "study_instance_uid": info["study_instance_uid"],
            },
        )
    except Exception as exc:
        _insert_pipeline_event(
            study_key=f"err_{case_id}",
            stage="ACQUIRED",
            source_aet=source_aet,
            status="error",
            detail={"error": str(exc)},
        )


@app.get("/api/studies")
def list_studies() -> dict:
    with psycopg2.connect(AUDIT_DB_DSN) as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    id, created_at, orthanc_study_id, study_instance_uid, accession_number,
                    study_date, patient_id, patient_name, patient_sex, patient_age,
                    study_description, indication, views_analyzed,
                    source_instance_id, overlay_instance_id,
                    model_version, detections, findings, impression,
                    prior_accession, prior_study_date, prior_findings, prior_impression,
                    report_status, final_findings, final_impression,
                    signed_by, signed_at, ai_edit_ratio,
                    radpeer_score, radpeer_label, radpeer_agreements,
                    radpeer_missed, radpeer_overcalled, radpeer_rationale, radpeer_grader,
                    inference_ms, turnaround_sec, status
                FROM ai_audit_log
                ORDER BY created_at DESC
                LIMIT 150
                """
            )
            rows = cur.fetchall()

    acc_to_uid = {
        r["accession_number"]: r["study_instance_uid"]
        for r in rows
        if r.get("accession_number") and r.get("study_instance_uid")
    }
    for r in rows:
        if r.get("created_at"):
            r["created_at"] = r["created_at"].isoformat()
        if r.get("signed_at"):
            r["signed_at"] = r["signed_at"].isoformat()
        r["prior_study_instance_uid"] = acc_to_uid.get(r.get("prior_accession"))

    validated = [r for r in rows if r["report_status"] in ("VALIDATED", "FINALIZED")]
    priors = [r for r in rows if r["report_status"] == "HISTORICAL_PRIOR"]

    scored = [r for r in validated if r.get("radpeer_score") in (1, 2, 3)]
    rp1 = sum(1 for r in scored if r["radpeer_score"] == 1)
    rp2 = sum(1 for r in scored if r["radpeer_score"] == 2)
    rp3 = sum(1 for r in scored if r["radpeer_score"] == 3)
    tats = [r["turnaround_sec"] for r in rows if r["report_status"] != "HISTORICAL_PRIOR" and r.get("turnaround_sec")]

    kpis = {
        "validated": len(validated),
        "priors": len(priors),
        "radpeer_1": rp1,
        "radpeer_2": rp2,
        "radpeer_3": rp3,
        "concur_pct": round((rp1 / len(scored)) * 100.0, 1) if scored else None,
        "avg_tat_sec": round(sum(tats) / len(tats), 1) if tats else None,
    }
    return {"public_orthanc_url": PUBLIC_ORTHANC_URL, "kpis": kpis, "studies": rows}


@app.get("/api/image/{instance_id}")
def proxy_orthanc_preview(instance_id: str) -> Response:
    resp = requests.get(f"{ORTHANC_URL}/instances/{instance_id}/preview", timeout=20)
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="Instance preview unavailable")
    return Response(content=resp.content, media_type="image/png")


@app.post("/api/events")
def ingest_pipeline_event(ev: PipelineEventIn) -> dict:
    _insert_pipeline_event(
        study_key=ev.study_key,
        stage=ev.stage,
        accession=ev.accession_number,
        patient_name=ev.patient_name,
        source_aet=ev.source_aet,
        status=ev.status,
        detail=ev.detail,
    )
    return {"ok": True}


@app.get("/api/cohort")
def list_cohort_cases() -> dict:
    return {"cases": get_active_cohort_cases()}


@app.get("/api/cohort-thumb/{case_id}")
def get_cohort_thumb(case_id: str) -> Response:
    png = render_cohort_thumbnail_png(case_id)
    if not png:
        raise HTTPException(status_code=404, detail="Cohort thumbnail not found")
    return Response(content=png, media_type="image/png")


@app.post("/api/simulate/acquire")
def simulate_acquire(req: AcquireRequest) -> dict:
    cases = get_active_cohort_cases()
    if not cases:
        raise HTTPException(
            status_code=500,
            detail="No cohort studies found in /data/er_cohort. Run scripts/generate_demo_cohort.py or import your dataset.",
        )
    case_id = req.case_id or random.choice(cases)["case_id"]
    threading.Thread(target=_dispatch_acquire_thread, args=(case_id, req.source_aet), daemon=True).start()
    return {"queued": True, "case_id": case_id, "source_aet": req.source_aet}


@app.post("/api/simulate/batch")
def simulate_batch(req: BatchRequest) -> dict:
    cases = get_active_cohort_cases()
    if not cases:
        raise HTTPException(
            status_code=500,
            detail="No cohort studies found in /data/er_cohort. Run scripts/generate_demo_cohort.py or import your dataset.",
        )

    count = max(1, min(10, int(req.count or 1)))
    rooms = req.rooms or ["XRAY_ROOM_01", "XRAY_ROOM_02", "XRAY_ROOM_03"]

    pool = list(cases)
    random.shuffle(pool)
    selected = [pool[i % len(pool)]["case_id"] for i in range(count)]
    dispatched = [
        {"case_id": cid, "source_aet": rooms[idx % len(rooms)]}
        for idx, cid in enumerate(selected)
    ]

    def _run_staggered() -> None:
        for idx, item in enumerate(dispatched):
            threading.Thread(
                target=_dispatch_acquire_thread,
                args=(item["case_id"], item["source_aet"]),
                daemon=True,
            ).start()
            if idx < len(dispatched) - 1:
                time.sleep(0.45)

    threading.Thread(target=_run_staggered, daemon=True).start()
    return {"count": count, "dispatched": dispatched}


@app.get("/api/pipeline/state")
def get_pipeline_state() -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    with psycopg2.connect(AUDIT_DB_DSN) as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, created_at, study_key, accession_number, patient_name, source_aet, stage, status, detail
                FROM pipeline_events
                WHERE created_at >= NOW() - INTERVAL '30 minutes'
                ORDER BY id DESC
                LIMIT 600
                """
            )
            events = cur.fetchall()

    studies_map: dict[str, dict] = {}
    pacs_keys, prep_keys, analyzed_keys, signed_keys, shadow_keys, graded_keys = (
        set(), set(), set(), set(), set(), set()
    )

    for ev in reversed(events):
        skey = ev["study_key"]
        stage = ev["stage"]
        detail = ev.get("detail") or {}
        st = studies_map.setdefault(
            skey,
            {
                "study_key": skey,
                "accession_number": ev.get("accession_number") or "",
                "patient_name": ev.get("patient_name") or "",
                "source_aet": ev.get("source_aet") or "XRAY_ROOM_01",
                "stage": stage,
                "rad_stage": None,
                "case_id": None,
                "source_instance_id": None,
                "overlay_instance_id": None,
                "study_instance_uid": None,
                "has_prior": False,
                "detections_count": 0,
                "inference_ms": None,
                "turnaround_sec": None,
                "radpeer_score": None,
                "signed_by": None,
                "updated_at": ev["created_at"],
            },
        )
        if ev.get("accession_number"):
            st["accession_number"] = ev["accession_number"]
        if ev.get("patient_name"):
            st["patient_name"] = ev["patient_name"]
        if ev.get("source_aet") and ev["source_aet"] != "RIS_VALIDATOR":
            st["source_aet"] = ev["source_aet"]

        if stage == "RADIOLOGIST_READING":
            st["rad_stage"] = "READING"
        elif stage == "RADIOLOGIST_SIGNED":
            st["rad_stage"] = "SIGNED"
            signed_keys.add(skey)
        else:
            if not (st["stage"] == "RADPEER_GRADED" and stage == "LOOP_GUARD"):
                st["stage"] = stage
        st["updated_at"] = ev["created_at"]

        if stage in ("PACS_STABLE", "VALIDATING", "SHADOW_READY", "RADPEER_GRADED"):
            pacs_keys.add(skey)
        if stage in ("DEIDENTIFYING", "GPU_QUEUED", "GPU_RUNNING", "GPU_DONE", "SHADOW_READY", "RADPEER_GRADED"):
            prep_keys.add(skey)
        if stage in ("GPU_DONE", "RENDERING_BOXES", "SHADOW_READY", "RADPEER_GRADED"):
            analyzed_keys.add(skey)
        if stage in ("SHADOW_READY", "RADPEER_GRADING", "RADPEER_GRADED"):
            shadow_keys.add(skey)
        if stage == "RADPEER_GRADED":
            graded_keys.add(skey)

        for field in (
            "case_id", "source_instance_id", "overlay_instance_id", "study_instance_uid",
            "detections_count", "inference_ms", "turnaround_sec", "radpeer_score", "signed_by",
        ):
            if detail.get(field) is not None:
                st[field] = detail[field]
        if detail.get("has_prior"):
            st["has_prior"] = True

    with psycopg2.connect(AUDIT_DB_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM ai_audit_log WHERE report_status IN ('VALIDATED', 'FINALIZED')")
            db_done = cur.fetchone()[0] or 0

    counts = {
        "pacs": max(len(pacs_keys), db_done),
        "prepared": max(len(prep_keys), db_done),
        "analyzed": max(len(analyzed_keys), db_done),
        "signed": max(len(signed_keys), db_done),
        "shadow_ready": max(len(shadow_keys), db_done),
        "graded": max(len(graded_keys), db_done),
    }

    studies_list = sorted(studies_map.values(), key=lambda x: x["updated_at"], reverse=True)
    for s in studies_list:
        s["age_sec"] = round((now - s["updated_at"]).total_seconds(), 1)
        s["updated_at"] = s["updated_at"].isoformat()

    for ev in events:
        if ev.get("created_at"):
            ev["created_at"] = ev["created_at"].isoformat()

    gpu_health = {}
    try:
        r = requests.get(f"{INFERENCE_URL}/health", timeout=2)
        if r.status_code == 200:
            gpu_health = r.json()
    except Exception:
        pass

    return {"studies": studies_list, "events": events, "counts": counts, "gpu_health": gpu_health}


@app.post("/api/inference/config")
def proxy_inference_config(req: InferenceConfigIn) -> dict:
    try:
        r = requests.post(
            f"{INFERENCE_URL}/config",
            json={"enable_thinking": req.enable_thinking},
            timeout=5,
        )
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed updating inference config: {exc}")


@app.get("/api/inference/prompts")
def proxy_get_prompts() -> dict:
    try:
        r = requests.get(f"{INFERENCE_URL}/prompts", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed fetching prompts: {exc}")


@app.post("/api/inference/prompts")
def proxy_update_prompts(req: PromptConfigIn) -> dict:
    try:
        r = requests.post(
            f"{INFERENCE_URL}/prompts",
            json=req.model_dump(exclude_none=True),
            timeout=5,
        )
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed updating prompts: {exc}")


@app.post("/api/reset")
def reset_experiment_artifacts() -> dict:
    """
    Clear all experiment studies from Orthanc PACS / OHIF, clear non-historical
    rows from ai_audit_log, and truncate pipeline_events while preserving baseline priors.
    """
    with psycopg2.connect(AUDIT_DB_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT orthanc_study_id FROM ai_audit_log WHERE report_status = 'HISTORICAL_PRIOR'"
            )
            keep_ids = {row[0] for row in cur.fetchall() if row[0]}
            cur.execute("DELETE FROM ai_audit_log WHERE report_status != 'HISTORICAL_PRIOR'")
            deleted_reports = cur.rowcount
            cur.execute("TRUNCATE TABLE pipeline_events RESTART IDENTITY")
        conn.commit()

    deleted_pacs = 0
    try:
        resp = requests.get(f"{ORTHANC_URL}/studies", timeout=15)
        if resp.status_code == 200:
            for sid in resp.json():
                if sid in keep_ids:
                    continue
                del_r = requests.delete(f"{ORTHANC_URL}/studies/{sid}", timeout=15)
                if del_r.status_code in (200, 204):
                    deleted_pacs += 1
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed clearing Orthanc PACS: {exc}")

    return {
        "reset": True,
        "deleted_pacs_studies": deleted_pacs,
        "deleted_reports": deleted_reports,
        "kept_priors": len(keep_ids),
    }


@app.get("/lab.css")
def lab_styles() -> Response:
    return Response((UI_DIR / "lab.css").read_bytes(), media_type="text/css")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=PIPELINE_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/pipeline")
def pipeline_redirect() -> RedirectResponse:
    return RedirectResponse(url="/", status_code=302)


@app.get("/reports", response_class=HTMLResponse)
def reports_page() -> HTMLResponse:
    return HTMLResponse(content=REPORTS_HTML_PATH.read_text(encoding="utf-8"))


def _embed_wrapper_html(title: str, iframe_url: str, hint: str = "") -> str:
    hint_html = f'<span class="hint">{hint}</span>' if hint else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Small World Rad Lab — {title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: #000; color: #f8fafc;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 11px 20px; background: #0a0a0a; border-bottom: 1px solid #262626; gap: 14px;
  }}
  .left {{ display: flex; align-items: center; gap: 12px; }}
  .right {{ display: flex; align-items: center; gap: 10px; }}
  h1 {{ font-size: 15.5px; font-weight: 700; letter-spacing: -0.2px; }}
  .sep {{ color: #3f3f46; }}
  .sub {{ font-size: 13.5px; font-weight: 600; color: #8e95a2; }}
  .hint {{ font-size: 12px; color: #71717a; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .btn {{
    border-radius: 8px; padding: 6px 13px; font-size: 12.5px; font-weight: 600;
    border: 1px solid #262626; background: #121212; color: #f8fafc;
    text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
    transition: border-color .15s;
  }}
  .btn:hover {{ border-color: #38bdf8; }}
  iframe {{ flex: 1; width: 100%; border: none; background: #000; }}
</style>
</head>
<body>
<header>
  <div class="left">
    <a class="btn" href="/">← Pipeline</a>
    <h1>Small World Rad Lab</h1>
    <span class="sep">/</span>
    <span class="sub">{title}</span>
  </div>
  <div class="right">
    {hint_html}
  </div>
</header>
<iframe src="{iframe_url}" title="{title}" allow="fullscreen"></iframe>
</body>
</html>"""


@app.get("/orthanc", response_class=HTMLResponse)
def orthanc_page() -> HTMLResponse:
    return HTMLResponse(
        content=_embed_wrapper_html("Orthanc PACS", f"{PUBLIC_ORTHANC_URL.rstrip('/')}/ui/app/")
    )


@app.get("/airflow", response_class=HTMLResponse)
def airflow_page() -> HTMLResponse:
    return HTMLResponse(
        content=_embed_wrapper_html(
            "Apache Airflow",
            f"{PUBLIC_AIRFLOW_URL.rstrip('/')}/dags/er_cxr_triage/grid",
            hint="login: admin / admin",
        )
    )
