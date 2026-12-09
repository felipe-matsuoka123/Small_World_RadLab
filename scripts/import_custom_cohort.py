#!/usr/bin/env python3
"""
OpenRad ER — Bring Your Own Data (BYOD) Cohort Importer
-------------------------------------------------------
Convert any local folder of de-identified Chest X-Rays (.png, .jpg, .jpeg, .dcm)
plus an optional CSV of reference radiologist reports into ./data/er_cohort/.

Example usage:
  python3 scripts/import_custom_cohort.py --images ./my_cxrs
  python3 scripts/import_custom_cohort.py --images ./my_cxrs --csv ./my_reports.csv

Optional CSV columns (only 'filename' is required; others have sensible defaults):
  filename, patient_id, patient_name, study_date, view_position,
  indication, findings, impression, role (prior | followup | acute | normal)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".dcm"}

DEFAULT_NAMES = [
    "SILVA^MARIA", "SANTOS^JOAO", "OLIVEIRA^ANA", "PEREIRA^CARLOS",
    "COSTA^JULIANA", "ALMEIDA^PEDRO", "RODRIGUES^LUCAS", "FERREIRA^BEATRIZ",
    "CARVALHO^RAFAEL", "GOMES^CAMILA", "MARTINS^BRUNO", "LIMA^PATRICIA",
]


def _convert_to_png(src: Path, dst: Path) -> None:
    ext = src.suffix.lower()
    if ext == ".png":
        shutil.copy2(src, dst)
        return

    if ext == ".dcm":
        try:
            import numpy as np
            import pydicom
            from PIL import Image
        except ImportError:
            raise RuntimeError("Importing .dcm files requires pydicom, numpy, and Pillow (pip install pydicom numpy pillow).")
        ds = pydicom.dcmread(str(src))
        arr = ds.pixel_array.astype(np.float32)
        if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
            arr = arr.max() - arr
        lo, hi = np.percentile(arr, [1.0, 99.5])
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 65535.0
        else:
            arr = np.zeros_like(arr)
        Image.fromarray(arr.astype(np.uint16), mode="I;16").save(dst, format="PNG")
        return

    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Converting .jpg/.jpeg files requires Pillow (pip install pillow).")
    Image.open(src).convert("L").save(dst, format="PNG")


def _load_csv_metadata(csv_path: Path | None) -> dict[str, dict]:
    if not csv_path:
        return {}
    meta: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row.get("filename") or row.get("file") or "").strip()
            if key:
                meta[key] = row
                meta[Path(key).name] = row
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Import your own de-identified CXRs into OpenRad ER.")
    parser.add_argument("--images", required=True, help="Directory containing .png, .jpg, or .dcm chest X-rays")
    parser.add_argument("--csv", default=None, help="Optional CSV with filename, indication, findings, impression, etc.")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "er_cohort"), help="Output cohort directory")
    parser.add_argument("--max-studies", type=int, default=30, help="Maximum number of studies to import (default: 30)")
    args = parser.parse_args()

    src_dir = Path(args.images).expanduser().resolve()
    if not src_dir.is_dir():
        print(f"ERROR: Image directory not found: {src_dir}", file=sys.stderr)
        sys.exit(1)

    csv_meta = _load_csv_metadata(Path(args.csv).expanduser().resolve() if args.csv else None)
    out_dir = Path(args.out).expanduser().resolve()
    img_dir = out_dir / "images"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in src_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )[: args.max_studies]

    if not files:
        print(f"ERROR: No supported image files ({', '.join(sorted(SUPPORTED_EXTS))}) found in {src_dir}", file=sys.stderr)
        sys.exit(1)

    studies = []
    for idx, src in enumerate(files, start=1):
        row = csv_meta.get(str(src.relative_to(src_dir))) or csv_meta.get(src.name) or {}
        case_id = f"custom{idx:02d}"
        role = (row.get("role") or "acute").strip().lower()
        if role not in ("prior", "followup", "acute", "normal"):
            role = "acute"

        view_pos = (row.get("view_position") or "PA").strip().upper()
        out_name = f"{case_id}_v0_{view_pos}.png"
        _convert_to_png(src, img_dir / out_name)

        patient_id = (row.get("patient_id") or f"BYOD-{idx:04d}").strip()
        patient_name = (row.get("patient_name") or DEFAULT_NAMES[(idx - 1) % len(DEFAULT_NAMES)]).strip()
        accession = (row.get("accession_number") or f"ACC{idx:06d}").strip()[:16]
        indication = (row.get("indication") or "Chest radiograph evaluation.").strip()
        findings = (row.get("findings") or "Reference radiologist findings not provided in CSV.").strip()
        impression = (row.get("impression") or "Clinical correlation recommended.").strip()

        studies.append(
            {
                "case_id": case_id,
                "role": role,
                "category": (row.get("category") or role).strip(),
                "patient_id": patient_id,
                "patient_name": patient_name,
                "patient_sex": (row.get("patient_sex") or "O").strip()[:1].upper(),
                "patient_age": (row.get("patient_age") or "050Y").strip()[:4],
                "accession_number": accession,
                "study_date": (row.get("study_date") or "20260101").strip()[:8],
                "study_description": (row.get("study_description") or f"XR CHEST {view_pos}").strip(),
                "indication": indication,
                "view_positions": [view_pos],
                "modalities": ["DX"],
                "manufacturer": "OpenRad-BYOD",
                "images": [f"images/{out_name}"],
                "ground_truth": {"findings": findings, "impression": impression},
            }
        )

    manifest = {
        "description": f"Custom BYOD CXR cohort imported from {src_dir.name}",
        "counts": {
            "prior": sum(1 for s in studies if s["role"] == "prior"),
            "followup": sum(1 for s in studies if s["role"] == "followup"),
            "acute": sum(1 for s in studies if s["role"] == "acute"),
            "normal": sum(1 for s in studies if s["role"] == "normal"),
            "total": len(studies),
        },
        "studies": studies,
    }
    (out_dir / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Imported {len(studies)} study(ies) into {out_dir}")


if __name__ == "__main__":
    main()
