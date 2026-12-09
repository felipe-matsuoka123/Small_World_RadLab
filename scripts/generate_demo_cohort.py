#!/usr/bin/env python3
"""
Zero-Dependency Synthetic CXR Phantom Generator for Out-of-the-Box Testing
--------------------------------------------------------------------------
Generates 6 lightweight synthetic chest-radiograph phantom PNGs (including 1
longitudinal prior + follow-up pair) into ./data/er_cohort/ using only the
Python standard library so anyone cloning the repo can test the full PACS,
Airflow, OHIF, and RADPEER pipeline immediately before plugging in their own
de-identified dataset (e.g., ReXGradient-160K, NIH ChestX-ray14, or local CXRs).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_grayscale_png(path: Path, width: int, height: int, pixels: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG filter type 0 (None)
        raw.extend(pixels[y * width : (y + 1) * width])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _render_cxr_phantom(mode: str, size: int = 384) -> bytes:
    """Render a stylized synthetic frontal chest radiograph phantom (8-bit grayscale)."""
    buf = bytearray(size * size)
    cx, cy = size * 0.5, size * 0.52

    for y in range(size):
        ny = (y - cy) / (size * 0.42)
        for x in range(size):
            nx = (x - cx) / (size * 0.42)
            # Soft thoracic silhouette
            torso = math.exp(-((nx / 0.92) ** 4 + (ny / 0.98) ** 4))
            val = 18.0 + 135.0 * torso

            # Spine & mediastinum (brighter central column)
            spine = math.exp(-((nx / 0.14) ** 2)) * (0.65 if ny < 0.72 else 0.35)
            heart = math.exp(-(((nx - 0.13) / 0.25) ** 2 + ((ny - 0.20) / 0.26) ** 2))
            val += 78.0 * spine + 62.0 * heart

            # Left & right radiolucent lung fields (darker air-filled ovals)
            r_lung = math.exp(-(((nx + 0.36) / 0.27) ** 2 + ((ny + 0.05) / 0.54) ** 2))
            l_lung = math.exp(-(((nx - 0.36) / 0.27) ** 2 + ((ny + 0.05) / 0.54) ** 2))
            val -= 95.0 * (r_lung + l_lung)

            # Subtle horizontal rib bands across the lungs
            if (r_lung + l_lung) > 0.2:
                val += 9.0 * math.sin(y * 0.22) * (r_lung + l_lung)

            # Synthetic focal pathology overlays for educational demonstration
            if mode == "pneumonia":
                opacity = math.exp(-(((nx + 0.35) / 0.18) ** 2 + ((ny - 0.26) / 0.18) ** 2))
                val += 78.0 * opacity
            elif mode == "effusion":
                eff = math.exp(-(((nx - 0.40) / 0.24) ** 2 + ((ny - 0.44) / 0.17) ** 2))
                val += 92.0 * eff
            elif mode == "pneumothorax":
                ptx = math.exp(-(((nx + 0.46) / 0.16) ** 2 + ((ny + 0.40) / 0.20) ** 2))
                val -= 55.0 * ptx
            elif mode == "edema":
                ed_r = math.exp(-(((nx + 0.24) / 0.20) ** 2 + ((ny - 0.05) / 0.26) ** 2))
                ed_l = math.exp(-(((nx - 0.24) / 0.20) ** 2 + ((ny - 0.05) / 0.26) ** 2))
                val += 58.0 * (ed_r + ed_l)

            buf[y * size + x] = max(0, min(255, int(val)))
    return bytes(buf)


DEMO_STUDIES = [
    {
        "case_id": "demo_pair01_prior",
        "role": "prior",
        "category": "longitudinal_prior",
        "phantom": "normal",
        "patient_id": "DEMO-1001",
        "patient_name": "DEMO^SILVA",
        "patient_sex": "F",
        "patient_age": "062Y",
        "accession_number": "DEMO-P1001",
        "study_date": "20251012",
        "indication": "Routine pre-operative chest radiograph.",
        "findings": "The lungs are clear without focal consolidation, pleural effusion, or pneumothorax. Cardiomediastinal silhouette is normal.",
        "impression": "1. No acute cardiopulmonary abnormality.",
    },
    {
        "case_id": "demo_pair01_followup",
        "role": "followup",
        "category": "pneumonia",
        "phantom": "pneumonia",
        "patient_id": "DEMO-1001",
        "patient_name": "DEMO^SILVA",
        "patient_sex": "F",
        "patient_age": "062Y",
        "accession_number": "DEMO-F1001",
        "study_date": "20260115",
        "indication": "Fever and productive cough; evaluate for pneumonia.",
        "findings": "Interval development of a patchy right lower lobe airspace opacity compared to prior clear chest radiograph. No pleural effusion or pneumothorax. Heart size is normal.",
        "impression": "1. New right lower lobe consolidation compatible with pneumonia.",
    },
    {
        "case_id": "demo_acute01_pneumothorax",
        "role": "acute",
        "category": "pneumothorax",
        "phantom": "pneumothorax",
        "patient_id": "DEMO-1002",
        "patient_name": "DEMO^SANTOS",
        "patient_sex": "M",
        "patient_age": "034Y",
        "accession_number": "DEMO-A1002",
        "study_date": "20260115",
        "indication": "Acute pleuritic chest pain after minor trauma; rule out pneumothorax.",
        "findings": "Small right apical lucency suspicious for right apical pneumothorax without mediastinal shift. Left lung is clear.",
        "impression": "1. Small right apical pneumothorax without tension physiology.",
    },
    {
        "case_id": "demo_acute02_edema",
        "role": "acute",
        "category": "pulmonary_edema",
        "phantom": "edema",
        "patient_id": "DEMO-1003",
        "patient_name": "DEMO^OLIVEIRA",
        "patient_sex": "M",
        "patient_age": "071Y",
        "accession_number": "DEMO-A1003",
        "study_date": "20260115",
        "indication": "Shortness of breath and orthopnea; evaluate for pulmonary edema.",
        "findings": "Mild cardiomegaly with bilateral perihilar vascular congestion and interstitial opacities. No pneumothorax.",
        "impression": "1. Mild cardiomegaly and bilateral pulmonary vascular congestion/edema.",
    },
    {
        "case_id": "demo_normal01",
        "role": "normal",
        "category": "normal_control",
        "phantom": "normal",
        "patient_id": "DEMO-1004",
        "patient_name": "DEMO^COSTA",
        "patient_sex": "F",
        "patient_age": "029Y",
        "accession_number": "DEMO-N1004",
        "study_date": "20260115",
        "indication": "Mild non-specific chest discomfort.",
        "findings": "Lungs are clear without focal consolidation, pleural effusion, or pneumothorax. Cardiomediastinal silhouette and osseous structures are normal.",
        "impression": "1. No acute cardiopulmonary abnormality.",
    },
    {
        "case_id": "demo_acute03_effusion",
        "role": "acute",
        "category": "pleural_effusion",
        "phantom": "effusion",
        "patient_id": "DEMO-1005",
        "patient_name": "DEMO^PEREIRA",
        "patient_sex": "M",
        "patient_age": "066Y",
        "accession_number": "DEMO-A1005",
        "study_date": "20260115",
        "indication": "Dyspnea and left-sided chest dullness.",
        "findings": "Moderate left basilar opacity with blunting of the left costophrenic angle consistent with pleural effusion. Right lung is clear.",
        "impression": "1. Moderate left pleural effusion.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CXR phantom demo cohort.")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "er_cohort"), help="Output directory")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing cohort_manifest.json")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    manifest_path = out_dir / "cohort_manifest.json"
    if manifest_path.exists() and not args.force:
        print(f"Cohort already exists at {manifest_path} (use --force to overwrite).")
        return

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    studies = []
    for item in DEMO_STUDIES:
        fname = f"{item['case_id']}_v0_PA.png"
        pixels = _render_cxr_phantom(item["phantom"])
        _write_grayscale_png(img_dir / fname, 384, 384, pixels)
        studies.append(
            {
                "case_id": item["case_id"],
                "role": item["role"],
                "category": item["category"],
                "patient_id": item["patient_id"],
                "patient_name": item["patient_name"],
                "patient_sex": item["patient_sex"],
                "patient_age": item["patient_age"],
                "accession_number": item["accession_number"],
                "study_date": item["study_date"],
                "study_description": "XR CHEST PA (SYNTHETIC DEMO)",
                "indication": item["indication"],
                "view_positions": ["PA"],
                "modalities": ["DX"],
                "manufacturer": "OpenRad-SyntheticDemo",
                "images": [f"images/{fname}"],
                "ground_truth": {
                    "findings": item["findings"],
                    "impression": item["impression"],
                },
            }
        )

    manifest = {
        "description": "Synthetic CXR phantom cohort for instant out-of-the-box OpenRad ER demos",
        "counts": {
            "prior": sum(1 for s in studies if s["role"] == "prior"),
            "followup": sum(1 for s in studies if s["role"] == "followup"),
            "acute": sum(1 for s in studies if s["role"] == "acute"),
            "normal": sum(1 for s in studies if s["role"] == "normal"),
            "total": len(studies),
        },
        "studies": studies,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated synthetic demo cohort ({len(studies)} studies) at {out_dir}")


if __name__ == "__main__":
    main()
