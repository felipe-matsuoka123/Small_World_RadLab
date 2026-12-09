"""
Lightweight DICOM C-STORE helper used by the Live Pipeline UI so clicking
'Acquire X-Ray' or 'Simulate ER Rush' sends REAL 16-bit DICOM studies from
multiple simulated hospital X-ray rooms (XRAY_ROOM_01, XRAY_ICU_PORT, XRAY_OUTPAT_02).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ComputedRadiographyImageStorage,
    DigitalXRayImageStorageForPresentation,
    ExplicitVRLittleEndian,
    PYDICOM_IMPLEMENTATION_UID,
    generate_uid,
)
from pynetdicom import AE

PACS_HOST = os.getenv("PACS_HOST", "orthanc")
PACS_PORT = int(os.getenv("PACS_PORT", "4242"))
PACS_AET = os.getenv("PACS_AET", "ORTHANC_PACS")
ER_COHORT_DIR = Path(os.getenv("ER_COHORT_DIR", "/data/er_cohort"))


@lru_cache(maxsize=1)
def load_cohort_entries() -> list[dict]:
    manifest = ER_COHORT_DIR / "cohort_manifest.json"
    if not manifest.exists():
        return []
    with manifest.open("r", encoding="utf-8") as f:
        return json.load(f).get("studies", [])


def get_active_cohort_cases() -> list[dict]:
    entries = load_cohort_entries()
    prior_patients = {e["patient_id"] for e in entries if e.get("role") == "prior"}
    out = []
    for e in entries:
        if e.get("role") == "prior":
            continue
        out.append(
            {
                "case_id": e["case_id"],
                "role": e["role"],
                "category": e["category"],
                "patient_name": e["patient_name"],
                "patient_id": e["patient_id"],
                "accession_number": e["accession_number"],
                "indication": e.get("indication") or "",
                "views": e.get("view_positions") or [],
                "has_prior": e["patient_id"] in prior_patients,
            }
        )
    return out


def render_cohort_thumbnail_png(case_id: str, max_dim: int = 256) -> bytes | None:
    """Convert the 16-bit cohort CXR PNG into a crisp 8-bit preview thumbnail."""
    matches = [e for e in load_cohort_entries() if e["case_id"] == case_id]
    if not matches or not matches[0].get("images"):
        return None
    img_path = ER_COHORT_DIR / matches[0]["images"][0]
    if not img_path.exists():
        return None

    pil_img = Image.open(img_path)
    arr = np.asarray(pil_img, dtype=np.float32)
    p_low, p_high = np.percentile(arr, [1.0, 99.5])
    if p_high > p_low:
        arr = np.clip((arr - p_low) / (p_high - p_low), 0.0, 1.0) * 255.0
    else:
        arr = np.clip(arr, 0, 255)
    out_im = Image.fromarray(arr.astype(np.uint8), mode="L")
    out_im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out_im.save(buf, format="PNG")
    return buf.getvalue()


def _clean_str(val: object, max_len: int = 64, default: str = "") -> str:
    if val is None:
        return default
    t = str(val).strip().replace("\r", " ").replace("\n", " ")
    return default if t.lower() in ("", "none", "nan") else t[:max_len]


def send_cohort_case_cstore(case_id: str, source_aet: str = "XRAY_ROOM_01") -> dict:
    matches = [e for e in load_cohort_entries() if e["case_id"] == case_id]
    if not matches:
        raise ValueError(f"Unknown cohort case_id: {case_id}")
    entry = matches[0]

    study_uid = generate_uid()
    now = dt.datetime.now()
    modalities = entry.get("modalities") or []
    views = entry.get("view_positions") or []

    datasets: list[FileDataset] = []
    for idx, rel_img in enumerate(entry["images"]):
        img_path = ER_COHORT_DIR / rel_img
        pil_img = Image.open(img_path)
        if pil_img.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N"):
            arr = np.clip(np.asarray(pil_img), 0, 65535).astype(np.uint16)
            bits = 16
        else:
            arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
            bits = 8

        mod = (modalities[idx] if idx < len(modalities) else "CR").upper()
        sop_class = ComputedRadiographyImageStorage if mod == "CR" else DigitalXRayImageStorageForPresentation
        if mod != "CR":
            mod = "DX"

        sop_uid = generate_uid()
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = sop_uid
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

        ds = FileDataset(str(img_path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.PatientName = _clean_str(entry["patient_name"], 64, "DOE^JANE")
        ds.PatientID = _clean_str(entry["patient_id"], 64, "SIM-000000")
        ds.PatientSex = _clean_str(entry.get("patient_sex"), 1, "O")
        age = _clean_str(entry.get("patient_age"), 4)
        if len(age) == 4 and age[-1] in ("D", "W", "M", "Y"):
            ds.PatientAge = age

        ds.StudyInstanceUID = study_uid
        ds.StudyDate = now.strftime("%Y%m%d")
        ds.StudyTime = now.strftime("%H%M%S")
        ds.AccessionNumber = _clean_str(entry["accession_number"], 16)
        ds.StudyID = _clean_str(entry["accession_number"][-6:], 16)
        ds.StudyDescription = _clean_str(entry.get("study_description"), 64, "XR CHEST")
        ds.ReferringPhysicianName = "ER^PHYSICIAN"
        if entry.get("indication"):
            ds.AdmittingDiagnosesDescription = _clean_str(entry["indication"], 64)

        vp = _clean_str(views[idx] if idx < len(views) else "PA", 16, "PA")
        ds.SeriesInstanceUID = generate_uid()
        ds.SeriesNumber = idx + 1
        ds.SeriesDescription = _clean_str(f"CHEST - {vp}", 64, "CHEST")
        ds.Modality = mod
        ds.BodyPartExamined = "CHEST"
        ds.ViewPosition = vp
        ds.PatientOrientation = ["L", "F"]
        ds.StationName = _clean_str(source_aet, 16, "XRAY_ROOM_01")
        ds.Manufacturer = _clean_str(entry.get("manufacturer"), 64, "OpenRad Virtual X-Ray")
        ds.InstitutionName = "OpenRad Overnight ER"

        ds.SOPClassUID = sop_class
        ds.SOPInstanceUID = sop_uid
        ds.InstanceNumber = 1
        ds.ImageType = ["ORIGINAL", "PRIMARY"]
        if mod == "DX":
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
        datasets.append(ds)

    ae = AE(ae_title=_clean_str(source_aet, 16, "XRAY_ROOM_01"))
    seen = set()
    for ds in datasets:
        k = (str(ds.SOPClassUID), str(ds.file_meta.TransferSyntaxUID))
        if k not in seen:
            ae.add_requested_context(ds.SOPClassUID, [ds.file_meta.TransferSyntaxUID, ExplicitVRLittleEndian])
            seen.add(k)

    assoc = ae.associate(PACS_HOST, PACS_PORT, ae_title=PACS_AET)
    if not assoc.is_established:
        raise RuntimeError(f"DICOM association failed to {PACS_AET}@{PACS_HOST}:{PACS_PORT}")

    for ds in datasets:
        status = assoc.send_c_store(ds)
        if not (status and status.Status == 0x0000):
            assoc.release()
            raise RuntimeError(f"C-STORE rejected with status {status}")
    assoc.release()

    return {
        "case_id": case_id,
        "study_key": study_uid,
        "study_instance_uid": study_uid,
        "accession_number": entry["accession_number"],
        "patient_name": entry["patient_name"],
        "patient_id": entry["patient_id"],
        "source_aet": source_aet,
        "views": views,
        "indication": entry.get("indication") or "",
    }
