#!/usr/bin/env python3
"""
Virtual Chest X-Ray Machine (DICOM Modality Simulator)
------------------------------------------------------
Simulates a clinical digital X-ray room (AE Title: XRAY_ROOM_01) supporting:
  1. Curated diverse ER cohort (--cohort, default in /data/er_cohort):
     - `seed-priors`: loads historical prior exams into PACS + signed reports into RIS
     - `list-cohort`: lists all active ER cases (longitudinal follow-ups, acute, normal)
     - `send --cohort [--case pair03_followup]`: acquires a curated ER study via C-STORE
  2. Full ReXGradient archive (--rexgradient)
  3. Any local .dcm/.png/.jpg pool (./data/cxr_pool)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import psycopg2
import pydicom
import requests
from PIL import Image, ImageDraw
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import (
    ComputedRadiographyImageStorage,
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
    PYDICOM_IMPLEMENTATION_UID,
    generate_uid,
)
from pynetdicom import AE, VerificationPresentationContexts

SUPPORTED_EXTS = {".dcm", ".png", ".jpg", ".jpeg"}

SYNTHETIC_PATIENTS = [
    ("SILVA^MARIA", "F", "19780412"),
    ("SANTOS^JOAO", "M", "19651103"),
    ("OLIVEIRA^ANA", "F", "19910722"),
    ("PEREIRA^CARLOS", "M", "19540918"),
    ("COSTA^JULIANA", "F", "19830227"),
    ("ALMEIDA^PEDRO", "M", "19720605"),
    ("RODRIGUES^LUCAS", "M", "19891214"),
    ("FERREIRA^BEATRIZ", "F", "19600330"),
]


def get_config() -> dict:
    return {
        "pacs_host": os.getenv("PACS_HOST", "localhost"),
        "pacs_port": int(os.getenv("PACS_PORT", "4242")),
        "pacs_aet": os.getenv("PACS_AET", "ORTHANC_PACS"),
        "orthanc_url": os.getenv("ORTHANC_URL", "http://orthanc:8042"),
        "audit_db_dsn": os.getenv(
            "AUDIT_DB_DSN",
            "dbname=openrad_audit user=openrad password=openrad_local_dev host=postgres port=5432",
        ),
        "modality_aet": os.getenv("MODALITY_AET", "XRAY_ROOM_01"),
        "pool_dir": Path(os.getenv("CXR_POOL_DIR", "./data/cxr_pool")),
        "cohort_dir": Path(os.getenv("ER_COHORT_DIR", "/data/er_cohort")),
        "rexgradient_dir": Path(os.getenv("REXGRADIENT_DIR", "/data/rexgradient")),
    }


def list_pool_files(pool_dir: Path) -> list[Path]:
    if not pool_dir.exists():
        return []
    return sorted(
        p for p in pool_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


def load_grayscale_pixels(image_path: Path) -> tuple[np.ndarray, int]:
    """Preserve true 16-bit depth for mode 'I'/'I;16' PNGs, or 8-bit for standard PNG/JPG."""
    pil_img = Image.open(image_path)
    if pil_img.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N"):
        arr = np.asarray(pil_img)
        arr = np.clip(arr, 0, 65535).astype(np.uint16)
        return arr, 16
    arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    return arr, 8


def clean_dicom_str(value: object, max_len: int = 64, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip().replace("\r", " ").replace("\n", " ")
    if text.lower() in ("", "none", "nan"):
        return default
    return text[:max_len]


def generate_synthetic_cxr_phantom(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    size = 512
    y, x = np.mgrid[0:size, 0:size]
    img = np.full((size, size), 18, dtype=np.float32)

    torso = ((x - 256) / 185) ** 2 + ((y - 295) / 225) ** 2 <= 1.0
    img[torso] += 85
    right_lung = ((x - 182) / 68) ** 2 + ((y - 245) / 130) ** 2 <= 1.0
    left_lung = ((x - 332) / 66) ** 2 + ((y - 240) / 125) ** 2 <= 1.0
    img[right_lung] -= 52
    img[left_lung] -= 52
    heart = ((x - 292) / 56) ** 2 + ((y - 315) / 65) ** 2 <= 1.0
    img[heart] += 78
    spine = np.abs(x - 256) < 24
    img[torso & spine] += 55

    for rib_y in range(135, 360, 28):
        rib = np.abs((y - rib_y) - 0.0018 * (x - 256) ** 2) < 4.5
        img[torso & rib] += 22

    diaphragm = y > (365 + 0.002 * (x - 256) ** 2)
    img[torso & diaphragm] += 55
    rng = np.random.default_rng(42)
    img += rng.normal(0, 3.0, size=(size, size))
    img = np.clip(img, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(img, mode="L")
    draw = ImageDraw.Draw(pil_img)
    draw.text((20, 18), "R", fill=235)
    draw.text((160, 482), "SYNTHETIC CXR PHANTOM - PA", fill=210)
    pil_img.save(output_path)
    return output_path


def image_to_dicom(
    image_path: Path,
    patient_name: str,
    patient_id: str,
    patient_sex: str,
    patient_birth_date: str,
    accession: str,
    modality_aet: str,
    study_uid: str | None = None,
    series_uid: str | None = None,
    series_number: int = 1,
    instance_number: int = 1,
    modality: str = "DX",
    view_position: str = "PA",
    study_date: str | None = None,
    study_description: str = "XR CHEST 1 VIEW PA (SIMULATED)",
    series_description: str | None = None,
    patient_age: str | None = None,
    indication: str | None = None,
    manufacturer: str = "OpenRad Virtual X-Ray",
    institution: str = "OpenRad Overnight ER",
) -> FileDataset:
    arr, bits = load_grayscale_pixels(image_path)

    now = dt.datetime.now()
    sop_uid = generate_uid()
    study_uid = study_uid or generate_uid()
    series_uid = series_uid or generate_uid()

    mod_clean = modality.upper() if modality else "DX"
    if mod_clean == "CR":
        sop_class = ComputedRadiographyImageStorage
    else:
        mod_clean = "DX"
        sop_class = DigitalXRayImageStorageForPresentation

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(str(image_path), {}, file_meta=file_meta, preamble=b"\0" * 128)

    ds.PatientName = clean_dicom_str(patient_name, 64, "DOE^JANE")
    ds.PatientID = clean_dicom_str(patient_id, 64, "SIM-000000")
    if patient_birth_date:
        ds.PatientBirthDate = clean_dicom_str(patient_birth_date, 8)
    ds.PatientSex = clean_dicom_str(patient_sex, 1, "O")
    if patient_age:
        age_str = clean_dicom_str(patient_age, 4)
        if len(age_str) == 4 and age_str[-1] in ("D", "W", "M", "Y"):
            ds.PatientAge = age_str

    ds.StudyInstanceUID = study_uid
    ds.StudyDate = clean_dicom_str(study_date, 8) or now.strftime("%Y%m%d")
    ds.StudyTime = now.strftime("%H%M%S")
    ds.AccessionNumber = clean_dicom_str(accession, 16)
    ds.StudyID = clean_dicom_str(accession[-6:], 16)
    ds.StudyDescription = clean_dicom_str(study_description, 64, "XR CHEST")
    ds.ReferringPhysicianName = "ER^PHYSICIAN"
    if indication:
        ds.AdmittingDiagnosesDescription = clean_dicom_str(indication, 64)

    vp_clean = clean_dicom_str(view_position, 16, "PA")
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = series_number
    ds.SeriesDescription = clean_dicom_str(series_description or f"CHEST {vp_clean}", 64, "CHEST")
    ds.Modality = mod_clean
    ds.BodyPartExamined = "CHEST"
    ds.ViewPosition = vp_clean
    ds.PatientOrientation = ["L", "F"]
    ds.StationName = clean_dicom_str(modality_aet, 16, "XRAY_ROOM_01")
    ds.Manufacturer = clean_dicom_str(manufacturer, 64, "OpenRad Virtual X-Ray")
    ds.InstitutionName = clean_dicom_str(institution, 64, "OpenRad Overnight ER")

    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = sop_uid
    ds.InstanceNumber = instance_number
    ds.ImageType = ["ORIGINAL", "PRIMARY"]
    if mod_clean == "DX":
        ds.PresentationIntentType = "FOR PRESENTATION"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = arr.shape
    ds.BitsAllocated = bits
    ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = 0

    max_val = 65535 if bits == 16 else 255
    p_low, p_high = np.percentile(arr, [1, 99.5])
    if p_high - p_low < 10:
        p_low, p_high = 0.0, float(max_val)
    ds.WindowCenter = int(round((p_low + p_high) / 2.0))
    ds.WindowWidth = max(1, int(round(p_high - p_low)))

    ds.RescaleIntercept = 0
    ds.RescaleSlope = 1
    ds.RescaleType = "US"
    ds.PixelData = arr.tobytes()

    return ds


def load_cohort_manifest(cohort_dir: Path) -> list[dict]:
    manifest = cohort_dir / "cohort_manifest.json"
    if not manifest.exists():
        sys.exit(f"ERROR: ER cohort manifest not found at {manifest}")
    with manifest.open("r", encoding="utf-8") as f:
        return json.load(f).get("studies", [])


def build_cohort_study_dicoms(
    entry: dict,
    cohort_dir: Path,
    modality_aet: str,
    historical_prior: bool = False,
) -> tuple[list[FileDataset], str]:
    study_uid = generate_uid()
    today_str = dt.datetime.now().strftime("%Y%m%d")
    prior_date = (dt.datetime.now() - dt.timedelta(days=random.randint(3, 45))).strftime("%Y%m%d")
    study_date = clean_dicom_str(entry.get("study_date"), 8) if historical_prior else today_str
    if historical_prior and not study_date:
        study_date = prior_date

    mfr = "OpenRad-Historical" if historical_prior else (entry.get("manufacturer") or "OpenRad Virtual X-Ray")
    modalities = entry.get("modalities") or []
    views = entry.get("view_positions") or []

    datasets: list[FileDataset] = []
    for idx, rel_img in enumerate(entry["images"]):
        img_path = cohort_dir / rel_img
        mod = modalities[idx] if idx < len(modalities) else "CR"
        view = views[idx] if idx < len(views) else f"VIEW{idx + 1}"
        ds = image_to_dicom(
            image_path=img_path,
            patient_name=entry["patient_name"],
            patient_id=entry["patient_id"],
            patient_sex=entry.get("patient_sex") or "O",
            patient_birth_date="",
            accession=entry["accession_number"],
            modality_aet=modality_aet,
            study_uid=study_uid,
            series_uid=generate_uid(),
            series_number=idx + 1,
            instance_number=1,
            modality=mod,
            view_position=view,
            study_date=study_date,
            study_description=entry.get("study_description") or "XR CHEST",
            series_description=f"{'PRIOR ' if historical_prior else ''}CHEST - {view}",
            patient_age=entry.get("patient_age") or "",
            indication=entry.get("indication") or "",
            manufacturer=mfr,
            institution=entry.get("institution") or "OpenRad Overnight ER",
        )
        datasets.append(ds)
    return datasets, study_uid


def lookup_orthanc_id(orthanc_url: str, uid: str, expected_type: str) -> str:
    resp = requests.post(f"{orthanc_url}/tools/lookup", data=uid.encode("utf-8"), timeout=15)
    resp.raise_for_status()
    for hit in resp.json():
        if hit.get("Type") == expected_type:
            return str(hit.get("ID") or "")
    return ""


def seed_historical_priors(cfg: dict) -> None:
    """Load the 5 historical prior exams into PACS + signed prior reports into PostgreSQL RIS."""
    studies = load_cohort_manifest(cfg["cohort_dir"])
    priors = [s for s in studies if s.get("role") == "prior"]
    if not priors:
        sys.exit("No prior studies found in cohort_manifest.json")

    print(f"[{cfg['modality_aet']}] Seeding {len(priors)} historical prior studies into PACS & RIS...")
    with psycopg2.connect(cfg["audit_db_dsn"]) as conn:
        for entry in priors:
            # Skip if already seeded in RIS
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM ai_audit_log WHERE accession_number = %s AND report_status = 'HISTORICAL_PRIOR'",
                    (entry["accession_number"],),
                )
                if cur.fetchone():
                    print(f"  SKIP (already seeded): {entry['case_id']} | {entry['patient_name']} ({entry['accession_number']})")
                    continue

            datasets, study_uid = build_cohort_study_dicoms(
                entry, cfg["cohort_dir"], cfg["modality_aet"], historical_prior=True
            )
            if not send_c_store_batch(datasets, cfg):
                continue

            orthanc_study_id = lookup_orthanc_id(cfg["orthanc_url"], study_uid, "Study")
            source_instance_id = lookup_orthanc_id(
                cfg["orthanc_url"], str(datasets[0].SOPInstanceUID), "Instance"
            )
            if orthanc_study_id:
                requests.put(
                    f"{cfg['orthanc_url']}/studies/{orthanc_study_id}/labels/HISTORICAL_PRIOR",
                    timeout=10,
                )

            gt = entry.get("ground_truth") or {}
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ai_audit_log (
                        orthanc_study_id, study_instance_uid, accession_number, study_date,
                        patient_id, patient_name, patient_sex, patient_age, study_description,
                        indication, views_analyzed, source_instance_id, overlay_instance_id,
                        model_version, triage_level, critical_flags, detections,
                        findings, impression, report_status,
                        final_findings, final_impression, signed_by, signed_at,
                        inference_ms, turnaround_sec, status
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s, NULL,
                        'historical-archive', 'ROUTINE', '[]'::jsonb, '[]'::jsonb,
                        %s, %s, 'HISTORICAL_PRIOR',
                        %s, %s, 'Dr. Prior Radiologist', NOW() - INTERVAL '7 days',
                        0, 0.0, 'COMPLETED'
                    )
                    """,
                    (
                        orthanc_study_id,
                        study_uid,
                        entry["accession_number"],
                        str(datasets[0].StudyDate),
                        entry["patient_id"],
                        entry["patient_name"],
                        entry.get("patient_sex") or "O",
                        entry.get("patient_age") or "",
                        entry.get("study_description") or "XR CHEST",
                        entry.get("indication") or "",
                        json.dumps(entry.get("view_positions") or []),
                        source_instance_id,
                        gt.get("findings") or "",
                        gt.get("impression") or "",
                        gt.get("findings") or "",
                        gt.get("impression") or "",
                    ),
                )
            conn.commit()
            print(
                f"  SEEDED PRIOR | {entry['case_id']:14s} | {entry['patient_name']:16s} "
                f"({entry['patient_id']}) | Acc={entry['accession_number']} | Date={datasets[0].StudyDate}"
            )


def load_and_prepare_dicom(
    source_path: Path,
    modality_aet: str,
    keep_uids: bool = False,
    patient_name_override: str | None = None,
) -> Dataset:
    name, sex, dob = random.choice(SYNTHETIC_PATIENTS)
    if patient_name_override:
        name = patient_name_override
    patient_id = f"SIM-{random.randint(100000, 999999)}"
    accession = f"ACC{dt.datetime.now().strftime('%y%m%d%H%M%S')}{random.randint(0, 9)}"

    if source_path.suffix.lower() != ".dcm":
        return image_to_dicom(
            image_path=source_path,
            patient_name=name,
            patient_id=patient_id,
            patient_sex=sex,
            patient_birth_date=dob,
            accession=accession,
            modality_aet=modality_aet,
        )

    ds = pydicom.dcmread(source_path)
    if not hasattr(ds, "file_meta") or not ds.file_meta:
        ds.file_meta = FileMetaDataset()
    if "TransferSyntaxUID" not in ds.file_meta:
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    if "SOPClassUID" not in ds:
        ds.SOPClassUID = DigitalXRayImageStorageForPresentation
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID

    if not keep_uids:
        now = dt.datetime.now()
        new_sop = generate_uid()
        ds.StudyInstanceUID = generate_uid()
        ds.SeriesInstanceUID = generate_uid()
        ds.SOPInstanceUID = new_sop
        ds.file_meta.MediaStorageSOPInstanceUID = new_sop
        ds.StudyDate = now.strftime("%Y%m%d")
        ds.StudyTime = now.strftime("%H%M%S")
        ds.AccessionNumber = accession
        ds.PatientName = name
        ds.PatientID = patient_id
        ds.PatientSex = sex
        ds.PatientBirthDate = dob
        ds.StationName = modality_aet
    return ds


def load_rexgradient_metadata(rex_dir: Path, split: str) -> tuple[Path, list[tuple[str, dict]]]:
    meta_file = rex_dir / "metadata" / f"{split}_metadata_view_position.json"
    if not meta_file.exists():
        sys.exit(f"ERROR: ReXGradient metadata not found at {meta_file}")
    with meta_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return meta_file, list(data.items())


def sample_rexgradient_study(
    meta_file: Path,
    records: list[tuple[str, dict]],
    modality_aet: str,
    max_attempts: int = 200,
) -> tuple[list[FileDataset], dict]:
    for _ in range(max_attempts):
        _, rec = random.choice(records)
        rel_paths = rec.get("ImagePath") or []
        if not rel_paths:
            continue
        resolved = [(meta_file.parent / p).resolve() for p in rel_paths]
        if not all(p.exists() for p in resolved):
            continue

        study_uid = generate_uid()
        name, fallback_sex, _ = random.choice(SYNTHETIC_PATIENTS)
        sex = clean_dicom_str(rec.get("PatientSex"), 1, fallback_sex)
        age = clean_dicom_str(rec.get("PatientAge"), 4)
        accession = clean_dicom_str(rec.get("AccessionNumber"), 16) or f"REX{dt.datetime.now().strftime('%y%m%d%H%M%S')}"
        patient_id = clean_dicom_str(rec.get("PatientID"), 64, f"REX-{random.randint(10000,99999)}")
        study_desc = clean_dicom_str(rec.get("StudyDescription"), 64, "XR CHEST")
        indication = clean_dicom_str(rec.get("Indication"), 64)
        institution = clean_dicom_str(rec.get("InstitutionName"), 64, "ReXGradient Site")
        mfr = clean_dicom_str(str(rec.get("Manufacturer", "")).strip("[]'\" "), 64, "ReXGradient Modality")
        modalities = rec.get("ImageModality") or []
        views = rec.get("ImageViewPosition") or []

        datasets: list[FileDataset] = []
        for idx, img_path in enumerate(resolved):
            mod = modalities[idx] if idx < len(modalities) else "CR"
            view = views[idx] if idx < len(views) else f"VIEW{idx + 1}"
            datasets.append(
                image_to_dicom(
                    image_path=img_path,
                    patient_name=name,
                    patient_id=patient_id,
                    patient_sex=sex,
                    patient_birth_date="",
                    accession=accession,
                    modality_aet=modality_aet,
                    study_uid=study_uid,
                    series_uid=generate_uid(),
                    series_number=idx + 1,
                    instance_number=1,
                    modality=mod,
                    view_position=view,
                    study_description=study_desc,
                    series_description=f"CHEST - {view}",
                    patient_age=age,
                    indication=indication,
                    manufacturer=mfr,
                    institution=institution,
                )
            )
        return datasets, {
            "patient_name": name,
            "patient_id": patient_id,
            "accession": accession,
            "study_uid": study_uid,
            "study_desc": study_desc,
            "indication": indication or "N/A",
            "views": [str(ds.ViewPosition) for ds in datasets],
        }
    sys.exit("ERROR: Could not find an extracted ReXGradient study.")


def send_c_echo(cfg: dict) -> bool:
    ae = AE(ae_title=cfg["modality_aet"])
    ae.requested_contexts = VerificationPresentationContexts
    assoc = ae.associate(cfg["pacs_host"], cfg["pacs_port"], ae_title=cfg["pacs_aet"])
    if not assoc.is_established:
        print("ERROR: DICOM association rejected or PACS unreachable.", file=sys.stderr)
        return False
    status = assoc.send_c_echo()
    assoc.release()
    if status and status.Status == 0x0000:
        print("SUCCESS: PACS responded with C-ECHO 0x0000 (Ready).")
        return True
    return False


def send_c_store_batch(datasets: list[Dataset], cfg: dict) -> bool:
    ae = AE(ae_title=cfg["modality_aet"])
    seen: set[tuple[str, str]] = set()
    for ds in datasets:
        key = (str(ds.SOPClassUID), str(ds.file_meta.TransferSyntaxUID))
        if key not in seen:
            ae.add_requested_context(ds.SOPClassUID, [ds.file_meta.TransferSyntaxUID, ExplicitVRLittleEndian])
            seen.add(key)

    assoc = ae.associate(cfg["pacs_host"], cfg["pacs_port"], ae_title=cfg["pacs_aet"])
    if not assoc.is_established:
        print("ERROR: Could not establish DICOM association with PACS.", file=sys.stderr)
        return False

    all_ok = True
    for ds in datasets:
        status = assoc.send_c_store(ds)
        if not (status and status.Status == 0x0000):
            print(f"ERROR: C-STORE failed with status: {status}", file=sys.stderr)
            all_ok = False
    assoc.release()
    return all_ok


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Virtual Chest X-Ray Machine (DICOM C-STORE Simulator)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("echo", help="Test PACS connectivity with DICOM C-ECHO")
    sub.add_parser("seed-priors", help="Load the 5 historical prior exams into PACS + signed reports into RIS")
    sub.add_parser("list-cohort", help="List all curated Overnight ER cohort cases")

    p_sample = sub.add_parser("make-sample", help="Generate synthetic CXR phantom PNG")
    p_sample.add_argument("--name", default="sample_cxr_phantom.png")

    p_send = sub.add_parser("send", help="Acquire and send a single Chest X-Ray study to PACS")
    p_send.add_argument("--cohort", action="store_true", help="Sample from the curated local ER cohort")
    p_send.add_argument("--case", help="Specific cohort case_id (e.g., pair03_followup, acute02_pneumonia, normal05)")
    p_send.add_argument("--rexgradient", action="store_true", help="Sample from full ReXGradient archive")
    p_send.add_argument("--split", choices=["valid", "test"], default="valid")
    p_send.add_argument("--file", help="Specific .dcm/.png/.jpg file (pool mode)")
    p_send.add_argument("--keep-uids", action="store_true")
    p_send.add_argument("--patient-name")

    p_run = sub.add_parser("run", help="Continuously simulate overnight ER X-ray acquisitions")
    p_run.add_argument("--cohort", action="store_true", help="Cycle through curated ER cohort cases")
    p_run.add_argument("--rexgradient", action="store_true")
    p_run.add_argument("--split", choices=["valid", "test"], default="valid")
    p_run.add_argument("--interval", type=float, default=30.0)
    p_run.add_argument("--count", type=int, default=0)

    args = parser.parse_args()

    if args.command == "echo":
        sys.exit(0 if send_c_echo(cfg) else 1)

    if args.command == "seed-priors":
        seed_historical_priors(cfg)
        return

    if args.command == "list-cohort":
        studies = load_cohort_manifest(cfg["cohort_dir"])
        for s in studies:
            print(
                f"[{s['role']:8s}] {s['case_id']:24s} | {s['patient_name']:16s} | "
                f"Acc={s['accession_number']} | Views={s['view_positions']} | Ind='{s['indication'][:48]}'"
            )
        return

    if args.command == "make-sample":
        out = generate_synthetic_cxr_phantom(cfg["pool_dir"] / args.name)
        print(f"Created synthetic CXR phantom at: {out}")
        return

    if args.command == "send":
        if args.cohort or args.case:
            studies = load_cohort_manifest(cfg["cohort_dir"])
            active = [s for s in studies if s.get("role") != "prior"]
            if args.case:
                matches = [s for s in studies if s["case_id"] == args.case]
                if not matches:
                    sys.exit(f"ERROR: Unknown case_id '{args.case}'. Run `list-cohort` to view valid IDs.")
                entry = matches[0]
            else:
                entry = random.choice(active)
            datasets, _ = build_cohort_study_dicoms(entry, cfg["cohort_dir"], cfg["modality_aet"], historical_prior=False)
            ok = send_c_store_batch(datasets, cfg)
            if ok:
                print(
                    f"ACQUIRED & SENT (Cohort:{entry['case_id']}) | "
                    f"Patient={entry['patient_name']} ({entry['patient_id']}) | "
                    f"Accession={entry['accession_number']} | Views={entry['view_positions']} | "
                    f"Indication='{entry['indication']}'"
                )
            sys.exit(0 if ok else 1)

        if args.rexgradient:
            meta_file, records = load_rexgradient_metadata(cfg["rexgradient_dir"], args.split)
            datasets, info = sample_rexgradient_study(meta_file, records, cfg["modality_aet"])
            ok = send_c_store_batch(datasets, cfg)
            if ok:
                print(
                    f"ACQUIRED & SENT (ReXGradient/{args.split}) | Patient={info['patient_name']} "
                    f"({info['patient_id']}) | Accession={info['accession']} | Views={info['views']} | "
                    f"Indication='{info['indication']}'"
                )
            sys.exit(0 if ok else 1)

        files = list_pool_files(cfg["pool_dir"]) if not args.file else [Path(args.file)]
        if not files:
            sys.exit("ERROR: No files in pool. Use --cohort, --rexgradient, or run make-sample.")
        src = random.choice(files)
        ds = load_and_prepare_dicom(src, cfg["modality_aet"], args.keep_uids, args.patient_name)
        ok = send_c_store_batch([ds], cfg)
        if ok:
            print(f"ACQUIRED & SENT | Patient={ds.PatientName} ({ds.PatientID}) | Accession={ds.AccessionNumber}")
        sys.exit(0 if ok else 1)

    if args.command == "run":
        sent = 0
        active_cohort = [s for s in load_cohort_manifest(cfg["cohort_dir"]) if s.get("role") != "prior"] if args.cohort else []
        meta_file, records = (
            load_rexgradient_metadata(cfg["rexgradient_dir"], args.split) if args.rexgradient else (None, None)
        )
        print(f"[{cfg['modality_aet']}] Starting continuous ER acquisition (every {args.interval}s)...")
        try:
            while True:
                if args.cohort:
                    entry = active_cohort[sent % len(active_cohort)]
                    datasets, _ = build_cohort_study_dicoms(entry, cfg["cohort_dir"], cfg["modality_aet"])
                    if send_c_store_batch(datasets, cfg):
                        print(f"ACQUIRED & SENT (Cohort:{entry['case_id']}) | {entry['patient_name']} | Ind='{entry['indication']}'")
                elif args.rexgradient:
                    datasets, info = sample_rexgradient_study(meta_file, records, cfg["modality_aet"])
                    if send_c_store_batch(datasets, cfg):
                        print(f"ACQUIRED & SENT | {info['patient_name']} | Views={info['views']} | Ind='{info['indication']}'")
                else:
                    files = list_pool_files(cfg["pool_dir"])
                    ds = load_and_prepare_dicom(random.choice(files), cfg["modality_aet"])
                    send_c_store_batch([ds], cfg)
                sent += 1
                if args.count and sent >= args.count:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print(f"\nStopped after {sent} exam(s).")


if __name__ == "__main__":
    main()
