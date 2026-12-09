"""
OpenRad ER — Full-Circle Automated Silent Deployment & ACR RADPEER DAG
----------------------------------------------------------------------
Triggered automatically by Orthanc's OnStableStudy plugin whenever X-Ray Room 1,
2, or 3 finishes transmitting a chest X-ray study.

Runs both parallel branches automatically and converges into ACR RADPEER grading:
  1. validate_and_guard        - Inspect study, fetch Prior Signed Report, start Human Radiologist branch
  2. preprocess_and_deidentify - Handle MONOCHROME1 & W/L, strip PHI, queue for GPU
  3. simulate_human_radiologist - Simulated Human Radiologist reads & signs official ReXGradient report
  4. run_shadow_ai_inference   - Call MedGemma /analyze_cxr (guarded by gpu_pool=1)
  5. build_dicom_bbox_overlay  - Draw Shadow AI bounding boxes onto frontal CXR -> DICOM SC
  6. grade_and_finalize        - Push overlay via STOW-RS, grade via MedGemma /grade_radpeer (gpu_pool=1),
                                 and save complete VALIDATED record to Postgres
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import psycopg2
import pydicom
import requests
from airflow.decorators import dag, task
from airflow.exceptions import AirflowSkipException
from PIL import Image, ImageDraw, ImageFont
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    PYDICOM_IMPLEMENTATION_UID,
    SecondaryCaptureImageStorage,
    generate_uid,
)

ORTHANC_URL = os.getenv("ORTHANC_URL", "http://orthanc:8042")
INFERENCE_URL = os.getenv("INFERENCE_URL", "http://inference:8000")
ER_COHORT_DIR = Path(os.getenv("ER_COHORT_DIR", "/data/er_cohort"))
AUDIT_DB_DSN = os.getenv(
    "AUDIT_DB_DSN",
    "dbname=openrad_audit user=openrad password=openrad_local_dev host=postgres port=5432",
)
AI_MANUFACTURER = "OpenRad-AI"
HISTORICAL_MANUFACTURER = "OpenRad-Historical"
TMP_ROOT = Path("/tmp/openrad_runs")

RADIOLOGIST_NAMES = [
    "Dr. Ana Silva (Thoracic)",
    "Dr. Carlos Pereira (ER)",
    "Dr. Beatriz Costa (Nighthawk)",
]


def _emit_pipeline_event(
    study_key: str,
    stage: str,
    accession: str = "",
    patient_name: str = "",
    source_aet: str = "XRAY_ROOM_01",
    status: str = "ok",
    detail: dict | None = None,
) -> None:
    try:
        with psycopg2.connect(AUDIT_DB_DSN) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO pipeline_events (study_key, accession_number, patient_name, source_aet, stage, status, detail)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (study_key, accession, patient_name, source_aet, stage, status, json.dumps(detail or {})),
                )
    except Exception:
        pass


def _lookup_cohort_ground_truth(accession_number: str) -> dict:
    manifest = ER_COHORT_DIR / "cohort_manifest.json"
    if manifest.exists() and accession_number:
        try:
            with manifest.open("r", encoding="utf-8") as f:
                for item in json.load(f).get("studies", []):
                    if (item.get("accession_number") or "").strip() == accession_number.strip():
                        gt = item.get("ground_truth") or {}
                        return {
                            "findings": gt.get("findings") or "",
                            "impression": gt.get("impression") or "",
                        }
        except Exception:
            pass
    return {
        "findings": "Official radiologist report unavailable in local cohort manifest.",
        "impression": "Clinical correlation recommended.",
    }


def _lookup_prior_signed_report(patient_id: str, current_accession: str) -> dict | None:
    if not patient_id:
        return None
    with psycopg2.connect(AUDIT_DB_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT accession_number, study_date,
                       COALESCE(NULLIF(final_findings, ''), findings) AS fnd,
                       COALESCE(NULLIF(final_impression, ''), impression) AS imp
                FROM ai_audit_log
                WHERE patient_id = %s
                  AND report_status IN ('VALIDATED', 'FINALIZED', 'HISTORICAL_PRIOR')
                  AND COALESCE(accession_number, '') != %s
                ORDER BY COALESCE(signed_at, created_at) DESC
                LIMIT 1
                """,
                (patient_id, current_accession or ""),
            )
            row = cur.fetchone()
    if not row:
        return None
    return {
        "accession_number": row[0] or "",
        "study_date": row[1] or "",
        "findings": row[2] or "",
        "impression": row[3] or "",
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _view_priority(view_pos: str) -> int:
    vp = (view_pos or "").upper()
    if vp in ("PA", "AP"):
        return 0
    if vp in ("LATERAL", "LL", "RL", "LAT"):
        return 2
    return 1


def _dicom_to_clean_png_bytes(raw_dcm: bytes, max_dim: int = 1024) -> bytes:
    ds = pydicom.dcmread(io.BytesIO(raw_dcm))
    arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
    if photo == "MONOCHROME1":
        arr = arr.max() - arr

    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if wc is not None and ww is not None:
        wc = float(wc[0]) if isinstance(wc, pydicom.multival.MultiValue) else float(wc)
        ww = float(ww[0]) if isinstance(ww, pydicom.multival.MultiValue) else float(ww)
        low, high = wc - ww / 2.0, wc + ww / 2.0
    else:
        low, high = np.percentile(arr, [1.0, 99.5])

    if high <= low:
        low, high = float(arr.min()), float(arr.max())
    if high > low:
        arr = np.clip((arr - low) / (high - low), 0.0, 1.0) * 255.0
    else:
        arr = np.zeros_like(arr)

    img = Image.fromarray(arr.astype(np.uint8), mode="L")
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_shadow_bbox_overlay_rgb(cxr_png_path: str, ai_result: dict) -> np.ndarray:
    base_cxr = Image.open(cxr_png_path).convert("RGBA")
    img_w, img_h = base_cxr.size

    if max(img_w, img_h) < 768:
        scale = 768.0 / max(img_w, img_h)
        img_w, img_h = int(round(img_w * scale)), int(round(img_h * scale))
        base_cxr = base_cxr.resize((img_w, img_h), Image.Resampling.LANCZOS)

    top_bar = 44
    bottom_bar = 30
    canvas = Image.new("RGBA", (img_w, img_h + top_bar + bottom_bar), (15, 23, 42, 255))
    canvas.paste(base_cxr, (0, top_bar))

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(canvas)

    f_banner = _load_font(17, bold=True)
    f_label = _load_font(15, bold=True)
    f_footer = _load_font(13, bold=False)

    detections = ai_result.get("detections") or []
    draw.rectangle([(0, 0), (img_w, top_bar)], fill=(14, 116, 144, 255))
    draw.text(
        (12, 11),
        f"SHADOW AI OVERLAY  |  {len(detections)} detection(s)  |  {ai_result.get('model_version', '')}",
        fill=(255, 255, 255, 255),
        font=f_banner,
    )

    box_palette = [(56, 189, 248), (192, 132, 252), (251, 191, 36), (52, 211, 153)]
    for idx, det in enumerate(detections):
        box = det.get("box_2d") or []
        if len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = box
        x0 = max(2, min(img_w - 2, int(round((xmin / 1000.0) * img_w))))
        x1 = max(2, min(img_w - 2, int(round((xmax / 1000.0) * img_w))))
        y0 = top_bar + max(2, min(img_h - 2, int(round((ymin / 1000.0) * img_h))))
        y1 = top_bar + max(2, min(img_h - 2, int(round((ymax / 1000.0) * img_h))))
        if x1 <= x0 or y1 <= y0:
            continue

        rgb = box_palette[idx % len(box_palette)]
        draw_ov.rectangle([(x0, y0), (x1, y1)], fill=(*rgb, 34), outline=(*rgb, 240), width=3)

        label_txt = f"{det.get('label', 'Finding')}"
        bbox = draw_ov.textbbox((0, 0), label_txt, font=f_label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pill_x0 = min(x0, max(4, img_w - tw - 16))
        pill_y0 = y0 - th - 10 if (y0 - th - 10) > top_bar + 2 else y0 + 4
        draw_ov.rounded_rectangle(
            [(pill_x0, pill_y0), (pill_x0 + tw + 12, pill_y0 + th + 8)],
            radius=4,
            fill=(*rgb, 230),
        )
        draw_ov.text((pill_x0 + 6, pill_y0 + 3), label_txt, fill=(10, 15, 28, 255), font=f_label)

    composed = Image.alpha_composite(canvas, overlay).convert("RGB")
    draw_final = ImageDraw.Draw(composed)
    draw_final.rectangle([(0, img_h + top_bar), (img_w, img_h + top_bar + bottom_bar)], fill=(2, 6, 23))
    draw_final.text(
        (12, img_h + top_bar + 7),
        "SILENT SHADOW AI OVERLAY — EDUCATIONAL / RESEARCH EVALUATION ONLY",
        fill=(148, 163, 184),
        font=f_footer,
    )
    return np.asarray(composed, dtype=np.uint8)


def _wrap_rgb_as_dicom_sc(rgb_arr: np.ndarray, study_meta: dict) -> tuple[bytes, str]:
    now = dt.datetime.now()
    sop_uid = generate_uid()
    series_uid = generate_uid()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset("shadow_ai_overlay.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = study_meta.get("patient_name") or "ANONYMOUS"
    ds.PatientID = study_meta.get("patient_id") or "UNKNOWN"
    ds.PatientSex = study_meta.get("patient_sex") or "O"
    if study_meta.get("patient_birth_date"):
        ds.PatientBirthDate = study_meta["patient_birth_date"]
    if study_meta.get("patient_age"):
        ds.PatientAge = study_meta["patient_age"]

    ds.StudyInstanceUID = study_meta["study_instance_uid"]
    ds.StudyDate = study_meta.get("study_date") or now.strftime("%Y%m%d")
    ds.StudyTime = study_meta.get("study_time") or now.strftime("%H%M%S")
    ds.AccessionNumber = study_meta.get("accession_number") or ""
    ds.StudyID = study_meta.get("study_id") or "1"
    ds.StudyDescription = study_meta.get("study_description") or "XR CHEST"
    ds.ReferringPhysicianName = study_meta.get("referring_physician") or ""

    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = 900
    ds.SeriesDescription = "SHADOW AI OVERLAY"
    ds.Modality = "OT"
    ds.Manufacturer = AI_MANUFACTURER
    ds.ConversionType = "SYN"
    ds.InstanceCreationDate = now.strftime("%Y%m%d")
    ds.InstanceCreationTime = now.strftime("%H%M%S")

    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.InstanceNumber = 1
    ds.ImageType = ["DERIVED", "SECONDARY"]

    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = "RGB"
    ds.PlanarConfiguration = 0
    ds.Rows, ds.Columns = rgb_arr.shape[:2]
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = rgb_arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue(), str(sop_uid)


def _stow_rs_upload(dcm_bytes: bytes) -> int:
    boundary = f"openrad_{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f"Content-Type: application/dicom\r\n\r\n"
    ).encode("utf-8") + dcm_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    resp = requests.post(
        f"{ORTHANC_URL}/dicom-web/studies",
        data=body,
        headers={
            "Content-Type": f'multipart/related; type="application/dicom"; boundary={boundary}',
            "Accept": "application/dicom+json",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.status_code


def _lookup_orthanc_instance_id(sop_instance_uid: str) -> str:
    resp = requests.post(f"{ORTHANC_URL}/tools/lookup", data=sop_instance_uid.encode("utf-8"), timeout=15)
    resp.raise_for_status()
    for h in resp.json():
        if h.get("Type") == "Instance":
            return str(h.get("ID") or "")
    return ""


@dag(
    dag_id="er_cxr_triage",
    description="Automated Full-Circle Silent ER Shadow Deployment + Human Radiologist + ACR RADPEER",
    schedule=None,
    start_date=dt.datetime(2026, 1, 1),
    catchup=False,
    tags=["openrad", "pacs", "cxr", "shadow-mode", "radpeer"],
)
def er_cxr_shadow_dag():
    @task()
    def validate_and_guard(**context) -> dict:
        dag_run = context["dag_run"]
        conf = (dag_run.conf or {}) if dag_run else {}
        study_id = conf.get("orthanc_study_id")
        if not study_id:
            raise ValueError("Missing 'orthanc_study_id' in dag_run.conf")

        started_at = time.time()
        study = requests.get(f"{ORTHANC_URL}/studies/{study_id}", timeout=15).json()
        main_tags = study.get("MainDicomTags", {})
        patient_tags = study.get("PatientMainDicomTags", {})

        cxr_candidates: list[dict] = []
        station_name = "XRAY_ROOM_01"

        for series_id in study.get("Series", []):
            series = requests.get(f"{ORTHANC_URL}/series/{series_id}", timeout=15).json()
            s_tags = series.get("MainDicomTags", {})
            manufacturer = (s_tags.get("Manufacturer") or "").strip()
            s_desc = (s_tags.get("SeriesDescription") or "").upper()
            modality = (s_tags.get("Modality") or "").upper()
            if s_tags.get("StationName"):
                station_name = s_tags["StationName"]

            if manufacturer == HISTORICAL_MANUFACTURER:
                raise AirflowSkipException(f"Study {study_id} is a historical prior archive exam; skipping.")
            if manufacturer == AI_MANUFACTURER or s_desc.startswith("SHADOW AI") or s_desc.startswith("AI TRIAGE"):
                raise AirflowSkipException(f"Study {study_id} already has a shadow AI overlay; skipping (loop guard).")

            if modality in ("CR", "DX") and series.get("Instances"):
                inst_id = series["Instances"][0]
                inst_tags = requests.get(f"{ORTHANC_URL}/instances/{inst_id}/simplified-tags", timeout=15).json()
                view_pos = str(inst_tags.get("ViewPosition") or "UNKNOWN").upper()
                cxr_candidates.append(
                    {
                        "instance_id": inst_id,
                        "view_position": view_pos,
                        "indication": str(inst_tags.get("AdmittingDiagnosesDescription") or ""),
                        "patient_age": str(inst_tags.get("PatientAge") or ""),
                        "priority": _view_priority(view_pos),
                    }
                )

        if not cxr_candidates:
            raise AirflowSkipException(f"No CR/DX instances found in study {study_id}.")

        cxr_candidates.sort(key=lambda x: x["priority"])
        selected = cxr_candidates[:2]

        indication = next((c["indication"] for c in selected if c["indication"]), "")
        patient_age = next((c["patient_age"] for c in selected if c["patient_age"]), "")
        patient_id = patient_tags.get("PatientID", "")
        accession_number = main_tags.get("AccessionNumber", "")
        study_uid = main_tags.get("StudyInstanceUID", "")
        patient_name = patient_tags.get("PatientName", "")

        prior_report = _lookup_prior_signed_report(patient_id, accession_number)

        _emit_pipeline_event(
            study_key=study_uid or accession_number,
            stage="VALIDATING",
            accession=accession_number,
            patient_name=patient_name,
            source_aet=station_name,
            detail={
                "views": [c["view_position"] for c in selected],
                "indication": indication,
                "source_instance_id": selected[0]["instance_id"],
                "has_prior": bool(prior_report),
                "prior_accession": (prior_report or {}).get("accession_number"),
            },
        )

        return {
            "started_at": started_at,
            "run_dir": str(TMP_ROOT / f"{study_id}_{uuid.uuid4().hex[:8]}"),
            "orthanc_study_id": study_id,
            "study_instance_uid": study_uid,
            "accession_number": accession_number,
            "study_date": main_tags.get("StudyDate", ""),
            "study_time": main_tags.get("StudyTime", ""),
            "study_id": main_tags.get("StudyID", ""),
            "study_description": main_tags.get("StudyDescription", ""),
            "referring_physician": main_tags.get("ReferringPhysicianName", ""),
            "patient_name": patient_name,
            "patient_id": patient_id,
            "patient_sex": patient_tags.get("PatientSex", ""),
            "patient_birth_date": patient_tags.get("PatientBirthDate", ""),
            "patient_age": patient_age,
            "indication": indication,
            "station_name": station_name,
            "prior_report": prior_report,
            "source_instance_id": selected[0]["instance_id"],
            "selected_instances": selected,
            "views_analyzed": [c["view_position"] for c in selected],
        }

    @task()
    def simulate_human_radiologist(study_meta: dict) -> dict:
        """
        Parallel Top Branch: Simulates the on-call Human Radiologist reading the
        16-bit study in OHIF and signing the official ReXGradient clinical report.
        """
        skey = study_meta["study_instance_uid"] or study_meta["accession_number"]
        signer = random.choice(RADIOLOGIST_NAMES)

        _emit_pipeline_event(
            study_key=skey,
            stage="RADIOLOGIST_READING",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            status="active",
            detail={"signed_by": signer, "source_instance_id": study_meta["source_instance_id"]},
        )

        # Realistic brief reading window so the top 'Human Radiologist' animation is clearly visible
        time.sleep(random.uniform(2.5, 4.5))
        gt = _lookup_cohort_ground_truth(study_meta["accession_number"])

        _emit_pipeline_event(
            study_key=skey,
            stage="RADIOLOGIST_SIGNED",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            detail={"signed_by": signer, "source_instance_id": study_meta["source_instance_id"]},
        )
        return {
            "signed_by": signer,
            "findings": gt["findings"],
            "impression": gt["impression"],
        }

    @task()
    def preprocess_and_deidentify(study_meta: dict) -> dict:
        run_dir = Path(study_meta["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        skey = study_meta["study_instance_uid"] or study_meta["accession_number"]

        _emit_pipeline_event(
            study_key=skey,
            stage="DEIDENTIFYING",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            detail={"source_instance_id": study_meta["source_instance_id"]},
        )

        png_paths: list[str] = []
        for idx, item in enumerate(study_meta["selected_instances"]):
            resp = requests.get(f"{ORTHANC_URL}/instances/{item['instance_id']}/file", timeout=30)
            resp.raise_for_status()
            out_path = run_dir / f"view_{idx}_{item['view_position']}.png"
            out_path.write_bytes(_dicom_to_clean_png_bytes(resp.content))
            png_paths.append(str(out_path))

        _emit_pipeline_event(
            study_key=skey,
            stage="GPU_QUEUED",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            detail={"pool": "gpu_pool (1)", "source_instance_id": study_meta["source_instance_id"]},
        )

        return {
            "study_key": skey,
            "accession_number": study_meta["accession_number"],
            "patient_name": study_meta["patient_name"],
            "station_name": study_meta.get("station_name", "XRAY_ROOM_01"),
            "source_instance_id": study_meta["source_instance_id"],
            "png_paths": png_paths,
            "view_positions": study_meta["views_analyzed"],
            "indication": study_meta["indication"],
            "patient_age": study_meta["patient_age"],
            "patient_sex": study_meta["patient_sex"],
            "study_description": study_meta["study_description"],
            "prior_report": study_meta.get("prior_report"),
        }

    @task(pool="gpu_pool")
    def run_shadow_ai_inference(deid_payload: dict) -> dict:
        _emit_pipeline_event(
            study_key=deid_payload["study_key"],
            stage="GPU_RUNNING",
            accession=deid_payload["accession_number"],
            patient_name=deid_payload["patient_name"],
            source_aet=deid_payload.get("station_name", "XRAY_ROOM_01"),
            status="active",
            detail={"source_instance_id": deid_payload["source_instance_id"]},
        )

        images_b64 = [
            base64.b64encode(Path(p).read_bytes()).decode("ascii")
            for p in deid_payload["png_paths"]
        ]
        req_body = {
            "images_b64": images_b64,
            "view_positions": deid_payload["view_positions"],
            "indication": deid_payload["indication"],
            "patient_age": deid_payload["patient_age"],
            "patient_sex": deid_payload["patient_sex"],
            "study_description": deid_payload["study_description"],
            "prior_report": deid_payload.get("prior_report"),
        }
        resp = requests.post(f"{INFERENCE_URL}/analyze_cxr", json=req_body, timeout=600)
        resp.raise_for_status()
        ai_res = resp.json()

        _emit_pipeline_event(
            study_key=deid_payload["study_key"],
            stage="GPU_DONE",
            accession=deid_payload["accession_number"],
            patient_name=deid_payload["patient_name"],
            source_aet=deid_payload.get("station_name", "XRAY_ROOM_01"),
            detail={
                "model_version": ai_res.get("model_version"),
                "inference_ms": ai_res.get("inference_ms"),
                "detections_count": len(ai_res.get("detections") or []),
                "source_instance_id": deid_payload["source_instance_id"],
            },
        )
        return ai_res

    @task()
    def build_and_push_overlay(study_meta: dict, deid_payload: dict, ai_result: dict) -> dict:
        skey = study_meta["study_instance_uid"] or study_meta["accession_number"]
        _emit_pipeline_event(
            study_key=skey,
            stage="RENDERING_BOXES",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            detail={
                "detections_count": len(ai_result.get("detections") or []),
                "source_instance_id": study_meta["source_instance_id"],
            },
        )
        rgb = _render_shadow_bbox_overlay_rgb(deid_payload["png_paths"][0], ai_result)
        dcm_bytes, sop_uid = _wrap_rgb_as_dicom_sc(rgb, study_meta)
        stow_status = _stow_rs_upload(dcm_bytes)
        overlay_instance_id = _lookup_orthanc_instance_id(sop_uid)

        requests.put(
            f"{ORTHANC_URL}/studies/{study_meta['orthanc_study_id']}/labels/SHADOW_AI_READY",
            timeout=15,
        )

        _emit_pipeline_event(
            study_key=skey,
            stage="SHADOW_READY",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            detail={
                "source_instance_id": study_meta["source_instance_id"],
                "overlay_instance_id": overlay_instance_id,
                "detections_count": len(ai_result.get("detections") or []),
            },
        )
        return {"stow_http_status": stow_status, "overlay_instance_id": overlay_instance_id}

    @task(pool="gpu_pool")
    def grade_and_finalize(
        study_meta: dict,
        rad_report: dict,
        ai_result: dict,
        overlay_info: dict,
    ) -> dict:
        skey = study_meta["study_instance_uid"] or study_meta["accession_number"]
        _emit_pipeline_event(
            study_key=skey,
            stage="RADPEER_GRADING",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            status="active",
            detail={
                "source_instance_id": study_meta["source_instance_id"],
                "overlay_instance_id": overlay_info.get("overlay_instance_id"),
            },
        )

        grade_resp = requests.post(
            f"{INFERENCE_URL}/grade_radpeer",
            json={
                "indication": study_meta.get("indication") or "",
                "ai_findings": ai_result.get("findings") or "",
                "ai_impression": ai_result.get("impression") or "",
                "radiologist_findings": rad_report.get("findings") or "",
                "radiologist_impression": rad_report.get("impression") or "",
            },
            timeout=300,
        )
        grade_resp.raise_for_status()
        grade = grade_resp.json()
        score = int(grade["radpeer_score"])

        try:
            requests.put(f"{ORTHANC_URL}/studies/{study_meta['orthanc_study_id']}/labels/RADPEER_{score}", timeout=10)
            requests.put(f"{ORTHANC_URL}/studies/{study_meta['orthanc_study_id']}/labels/VALIDATED", timeout=10)
        except Exception:
            pass

        turnaround_sec = round(time.time() - float(study_meta["started_at"]), 2)
        prior = study_meta.get("prior_report") or {}

        with psycopg2.connect(AUDIT_DB_DSN) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ai_audit_log (
                        orthanc_study_id, study_instance_uid, accession_number, study_date,
                        patient_id, patient_name, patient_sex, patient_age, study_description,
                        indication, views_analyzed, source_instance_id, overlay_instance_id,
                        model_version, triage_level, critical_flags, detections,
                        findings, impression,
                        prior_accession, prior_study_date, prior_findings, prior_impression,
                        report_status, final_findings, final_impression, signed_by, signed_at,
                        radpeer_score, radpeer_label, radpeer_agreements,
                        radpeer_missed, radpeer_overcalled, radpeer_rationale, radpeer_grader,
                        inference_ms, turnaround_sec, status
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s, %s,
                        %s, 'SHADOW', '[]'::jsonb, %s::jsonb,
                        %s, %s,
                        %s, %s, %s, %s,
                        'VALIDATED', %s, %s, %s, NOW(),
                        %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s,
                        %s, %s, %s
                    )
                    RETURNING id
                    """,
                    (
                        study_meta["orthanc_study_id"],
                        study_meta["study_instance_uid"],
                        study_meta["accession_number"],
                        study_meta["study_date"],
                        study_meta["patient_id"],
                        study_meta["patient_name"],
                        study_meta["patient_sex"],
                        study_meta["patient_age"],
                        study_meta["study_description"],
                        study_meta["indication"],
                        json.dumps(study_meta["views_analyzed"]),
                        study_meta["source_instance_id"],
                        overlay_info.get("overlay_instance_id"),
                        ai_result["model_version"],
                        json.dumps(ai_result.get("detections") or []),
                        ai_result.get("findings") or "",
                        ai_result.get("impression") or "",
                        prior.get("accession_number") or None,
                        prior.get("study_date") or None,
                        prior.get("findings") or None,
                        prior.get("impression") or None,
                        rad_report.get("findings") or "",
                        rad_report.get("impression") or "",
                        rad_report.get("signed_by") or "Radiologist",
                        score,
                        grade.get("radpeer_label") or f"RADPEER {score}",
                        json.dumps(grade.get("agreements") or []),
                        json.dumps(grade.get("missed_by_ai") or []),
                        json.dumps(grade.get("overcalled_by_ai") or []),
                        grade.get("rationale") or "",
                        grade.get("grader_version") or "",
                        int(ai_result.get("inference_ms") or 0),
                        turnaround_sec,
                        "COMPLETED",
                    ),
                )
                row_id = cur.fetchone()[0]

        shutil.rmtree(study_meta["run_dir"], ignore_errors=True)

        _emit_pipeline_event(
            study_key=skey,
            stage="RADPEER_GRADED",
            accession=study_meta["accession_number"],
            patient_name=study_meta["patient_name"],
            source_aet=study_meta.get("station_name", "XRAY_ROOM_01"),
            detail={
                "study_row_id": row_id,
                "radpeer_score": score,
                "radpeer_label": grade.get("radpeer_label"),
                "signed_by": rad_report.get("signed_by"),
                "turnaround_sec": turnaround_sec,
                "source_instance_id": study_meta["source_instance_id"],
                "overlay_instance_id": overlay_info.get("overlay_instance_id"),
                "study_instance_uid": study_meta["study_instance_uid"],
            },
        )
        return {"id": row_id, "radpeer_score": score, "turnaround_sec": turnaround_sec}

    meta = validate_and_guard()
    rad = simulate_human_radiologist(meta)
    deid = preprocess_and_deidentify(meta)
    ai_res = run_shadow_ai_inference(deid)
    overlay = build_and_push_overlay(meta, deid, ai_res)
    grade_and_finalize(meta, rad, ai_res, overlay)


er_cxr_shadow_dag()
