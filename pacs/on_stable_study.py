"""
Orthanc Python Plugin: OnStableStudy -> Apache Airflow Trigger + Live Telemetry
-------------------------------------------------------------------------------
When all instances of a new ER chest X-ray study have arrived (after StableAge
seconds of inactivity), Orthanc invokes OnChange(STABLE_STUDY).

Emits live telemetry events to the dashboard (`PACS_STABLE` and `LOOP_GUARD`)
so the animated pipeline visualizer reflects exact real-time PACS state.
"""

import base64
import json
import os
import threading
import urllib.error
import urllib.request

import orthanc

AIRFLOW_URL = os.getenv("AIRFLOW_API_URL", "http://airflow:8080/api/v1")
AIRFLOW_USER = os.getenv("AIRFLOW_API_USER", "admin")
AIRFLOW_PASS = os.getenv("AIRFLOW_API_PASS", "admin")
DAG_ID = os.getenv("AIRFLOW_DAG_ID", "er_cxr_triage")
DASHBOARD_EVENT_URL = os.getenv("DASHBOARD_EVENT_URL", "http://dashboard:8500/api/events")
AI_MANUFACTURER = "OpenRad-AI"
HISTORICAL_MANUFACTURER = "OpenRad-Historical"


def _emit_dashboard_event_async(payload: dict) -> None:
    def _send():
        try:
            req = urllib.request.Request(
                DASHBOARD_EVENT_URL,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=3):
                pass
        except Exception:
            pass

    threading.Thread(target=_send, daemon=True).start()


def _trigger_airflow_async(study_id: str, study_uid: str, accession: str) -> None:
    url = f"{AIRFLOW_URL}/dags/{DAG_ID}/dagRuns"
    payload = json.dumps(
        {
            "conf": {
                "orthanc_study_id": study_id,
                "study_instance_uid": study_uid,
                "accession_number": accession,
            }
        }
    ).encode("utf-8")

    token = base64.b64encode(f"{AIRFLOW_USER}:{AIRFLOW_PASS}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Basic {token}",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            _ = resp.read()
            orthanc.LogWarning(
                f"[OpenRad Hook] Triggered Airflow DAG '{DAG_ID}' for study {study_id} "
                f"(Accession={accession}) -> HTTP {resp.status}"
            )
    except urllib.error.URLError as exc:
        orthanc.LogError(
            f"[OpenRad Hook] Failed to trigger Airflow for study {study_id}: {exc}"
        )


def on_change(change_type, level, resource_id):
    if change_type != orthanc.ChangeType.STABLE_STUDY:
        return

    try:
        study = json.loads(orthanc.RestApiGet(f"/studies/{resource_id}"))
    except Exception as exc:
        orthanc.LogError(f"[OpenRad Hook] Could not inspect study {resource_id}: {exc}")
        return

    main_tags = study.get("MainDicomTags", {})
    patient_tags = study.get("PatientMainDicomTags", {})
    study_uid = main_tags.get("StudyInstanceUID", "")
    accession = main_tags.get("AccessionNumber", "") or resource_id[:12]
    patient_name = patient_tags.get("PatientName", "")

    has_cxr = False
    already_processed = False
    is_historical_prior = False
    station_name = "XRAY_ROOM_01"

    for series_id in study.get("Series", []):
        series = json.loads(orthanc.RestApiGet(f"/series/{series_id}"))
        tags = series.get("MainDicomTags", {})
        modality = (tags.get("Modality") or "").upper()
        manufacturer = (tags.get("Manufacturer") or "").strip()
        series_desc = (tags.get("SeriesDescription") or "").upper()
        if tags.get("StationName"):
            station_name = tags["StationName"]

        if manufacturer == AI_MANUFACTURER or series_desc.startswith("SHADOW AI") or series_desc.startswith("AI TRIAGE"):
            already_processed = True
        if manufacturer == HISTORICAL_MANUFACTURER:
            is_historical_prior = True
        if modality in ("CR", "DX"):
            has_cxr = True

    if is_historical_prior:
        orthanc.LogWarning(
            f"[OpenRad Hook] Skipping study {resource_id}: historical prior archive exam."
        )
        return

    if already_processed:
        orthanc.LogWarning(
            f"[OpenRad Hook] Skipping study {resource_id}: AI report series already present (loop guard)."
        )
        _emit_dashboard_event_async(
            {
                "study_key": study_uid or accession,
                "accession_number": accession,
                "patient_name": patient_name,
                "source_aet": station_name,
                "stage": "LOOP_GUARD",
                "status": "skipped",
                "detail": {
                    "orthanc_study_id": resource_id,
                    "reason": "AI series (Manufacturer=OpenRad-AI) detected — prevented infinite re-trigger loop",
                },
            }
        )
        return

    if not has_cxr:
        orthanc.LogWarning(
            f"[OpenRad Hook] Skipping study {resource_id}: no CR/DX chest X-ray series found."
        )
        return

    _emit_dashboard_event_async(
        {
            "study_key": study_uid or accession,
            "accession_number": accession,
            "patient_name": patient_name,
            "source_aet": station_name,
            "stage": "PACS_STABLE",
            "status": "ok",
            "detail": {
                "orthanc_study_id": resource_id,
                "study_instance_uid": study_uid,
                "series_count": len(study.get("Series", [])),
                "message": "5s StableAge complete — triggering Airflow DAG er_cxr_triage",
            },
        }
    )

    threading.Thread(
        target=_trigger_airflow_async,
        args=(resource_id, study_uid, accession),
        daemon=True,
    ).start()


orthanc.RegisterOnChangeCallback(on_change)
orthanc.LogWarning("[OpenRad Hook] Registered OnStableStudy -> Airflow trigger + live telemetry.")
