#!/usr/bin/env python3
"""
Build a Curated, Self-Contained Diverse Overnight ER Cohort from ReXGradient
----------------------------------------------------------------------------
Samples ~20 real multi-view/single-view ReXGradient studies into ./data/er_cohort/:
  - 5 longitudinal patient pairs (5 historical priors + 5 ER follow-ups)
  - 5 acute/critical single ER studies (pneumothorax, effusion, pneumonia, lines/tubes)
  - 5 normal/routine ER studies (for false-positive / negative-control testing)

Copies only the selected PNGs (~15-25 MB total) so the lab runs completely
locally even without the full 300 GB external ReXGradient drive mounted.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_REX_DIR = Path("./rexgradient")
OUT_DIR = PROJECT_ROOT / "data" / "er_cohort"
IMG_OUT_DIR = OUT_DIR / "images"

SYNTHETIC_NAMES = [
    "SILVA^MARIA",
    "SANTOS^JOAO",
    "OLIVEIRA^ANA",
    "PEREIRA^CARLOS",
    "COSTA^JULIANA",
    "ALMEIDA^PEDRO",
    "RODRIGUES^LUCAS",
    "FERREIRA^BEATRIZ",
    "CARVALHO^RAFAEL",
    "GOMES^CAMILA",
    "MARTINS^BRUNO",
    "LIMA^PATRICIA",
    "ARAUJO^THIAGO",
    "RIBEIRO^LARISSA",
    "SOUZA^GABRIEL",
]


def _resolve_existing_images(meta_file: Path, rec: dict) -> list[Path] | None:
    rel_paths = rec.get("ImagePath") or []
    if not rel_paths:
        return None
    resolved = [(meta_file.parent / p).resolve() for p in rel_paths]
    if all(p.exists() for p in resolved):
        return resolved
    return None


def _is_normal_report(rec: dict) -> bool:
    imp = (rec.get("Impression") or "").lower()
    fnd = (rec.get("Findings") or "").lower()
    text = f"{imp} {fnd}"
    positive_normal = any(
        k in imp
        for k in (
            "no acute cardiopulmonary",
            "no acute disease",
            "normal chest",
            "clear lungs",
            "unremarkable chest",
            "no acute pulmonary",
        )
    )
    red_flags = any(
        k in text
        for k in (
            "pneumothorax",
            "effusion",
            "pneumonia",
            "consolidation",
            "edema",
            "cardiomegaly",
            "fracture",
            "endotracheal",
            "picc",
            "mass",
            "nodule",
            "atelectasis",
        )
    )
    return positive_normal and not red_flags


def _is_acute_er_report(rec: dict) -> tuple[bool, str]:
    text = f"{rec.get('Indication') or ''} {rec.get('Impression') or ''}".lower()
    for tag, keywords in [
        ("pneumothorax", ("pneumothorax",)),
        ("tube_or_line", ("endotracheal", "picc", "central venous", "nasogastric")),
        ("pleural_effusion", ("moderate pleural effusion", "large pleural effusion", "pleural effusion")),
        ("pneumonia", ("pneumonia", "consolidation", "airspace opacity")),
        ("pulmonary_edema", ("pulmonary edema", "vascular congestion")),
    ]:
        if any(k in text for k in keywords) and f"no {tag}" not in text and "no pneumothorax" not in text:
            return True, tag
    return False, ""


def _copy_study(
    case_id: str,
    role: str,
    category: str,
    rec: dict,
    img_paths: list[Path],
    patient_name: str,
    study_date_override: str | None = None,
) -> dict:
    local_rel_imgs: list[str] = []
    for idx, src in enumerate(img_paths):
        dst_name = f"{case_id}_v{idx + 1}.png"
        dst_path = IMG_OUT_DIR / dst_name
        shutil.copy2(src, dst_path)
        local_rel_imgs.append(f"images/{dst_name}")

    return {
        "case_id": case_id,
        "role": role,  # "prior" | "followup" | "acute" | "normal"
        "category": category,
        "patient_id": rec.get("PatientID"),
        "patient_name": patient_name,
        "patient_sex": rec.get("PatientSex") or "O",
        "patient_age": rec.get("PatientAge") or "",
        "accession_number": rec.get("AccessionNumber"),
        "study_date": study_date_override or str(rec.get("StudyDate") or ""),
        "study_description": rec.get("StudyDescription") or "XR CHEST",
        "indication": rec.get("Indication") or "",
        "institution": rec.get("InstitutionName") or "OpenRad ER",
        "manufacturer": str(rec.get("Manufacturer") or "").strip("[]'\" "),
        "modalities": rec.get("ImageModality") or ["CR"] * len(img_paths),
        "view_positions": rec.get("ImageViewPosition") or ["PA"] * len(img_paths),
        "images": local_rel_imgs,
        "ground_truth": {
            "findings": rec.get("Findings") or "",
            "impression": rec.get("Impression") or "",
        },
    }


def main() -> None:
    meta_file = SOURCE_REX_DIR / "metadata" / "valid_metadata_view_position.json"
    if not meta_file.exists():
        sys.exit(f"ERROR: Missing ReXGradient metadata at {meta_file}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)

    with meta_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    by_patient: dict[str, list[dict]] = defaultdict(list)
    for rec in data.values():
        by_patient[rec["PatientID"]].append(rec)

    cohort: list[dict] = []
    used_patients: set[str] = set()
    name_idx = 0

    def next_name() -> str:
        nonlocal name_idx
        n = SYNTHETIC_NAMES[name_idx % len(SYNTHETIC_NAMES)]
        name_idx += 1
        return n

    # 1. Pick 5 rich longitudinal patient pairs (prior + ER follow-up)
    # Prefer pairs with distinct dates and interesting clinical follow-ups
    pair_count = 0
    for pid, studies in by_patient.items():
        if pair_count >= 5:
            break
        if len(studies) < 2:
            continue
        studies_sorted = sorted(studies, key=lambda r: str(r.get("StudyDate") or ""))
        # Find two extracted studies for this patient
        extracted: list[tuple[dict, list[Path]]] = []
        for r in studies_sorted:
            imgs = _resolve_existing_images(meta_file, r)
            if imgs:
                extracted.append((r, imgs))
            if len(extracted) >= 2:
                break
        if len(extracted) < 2:
            continue

        (prior_rec, prior_imgs), (fu_rec, fu_imgs) = extracted[0], extracted[1]
        # Prefer pairs where the follow-up has a clear clinical indication
        if not (fu_rec.get("Indication") or "").strip():
            continue

        pname = next_name()
        pair_count += 1
        cohort.append(
            _copy_study(
                case_id=f"pair{pair_count:02d}_prior",
                role="prior",
                category="longitudinal_prior",
                rec=prior_rec,
                img_paths=prior_imgs,
                patient_name=pname,
            )
        )
        cohort.append(
            _copy_study(
                case_id=f"pair{pair_count:02d}_followup",
                role="followup",
                category="longitudinal_followup",
                rec=fu_rec,
                img_paths=fu_imgs,
                patient_name=pname,
            )
        )
        used_patients.add(pid)

    # 2. Pick 5 diverse acute ER single studies across distinct pathology tags
    acute_count = 0
    seen_acute_tags: set[str] = set()
    for rec in data.values():
        if acute_count >= 5:
            break
        pid = rec["PatientID"]
        if pid in used_patients:
            continue
        is_acute, tag = _is_acute_er_report(rec)
        if not is_acute:
            continue
        if tag in seen_acute_tags and len(seen_acute_tags) < 4:
            continue
        imgs = _resolve_existing_images(meta_file, rec)
        if not imgs:
            continue

        acute_count += 1
        seen_acute_tags.add(tag)
        used_patients.add(pid)
        cohort.append(
            _copy_study(
                case_id=f"acute{acute_count:02d}_{tag}",
                role="acute",
                category=tag,
                rec=rec,
                img_paths=imgs,
                patient_name=next_name(),
            )
        )

    # 3. Pick 5 clean normal/routine studies (negative controls)
    normal_count = 0
    for rec in data.values():
        if normal_count >= 5:
            break
        pid = rec["PatientID"]
        if pid in used_patients:
            continue
        if not _is_normal_report(rec):
            continue
        imgs = _resolve_existing_images(meta_file, rec)
        if not imgs:
            continue

        normal_count += 1
        used_patients.add(pid)
        cohort.append(
            _copy_study(
                case_id=f"normal{normal_count:02d}",
                role="normal",
                category="normal_control",
                rec=rec,
                img_paths=imgs,
                patient_name=next_name(),
            )
        )

    manifest_path = OUT_DIR / "cohort_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "description": "Curated diverse 20-study Overnight ER CXR cohort sampled from ReXGradient/valid",
                "counts": {
                    "prior": sum(1 for c in cohort if c["role"] == "prior"),
                    "followup": sum(1 for c in cohort if c["role"] == "followup"),
                    "acute": sum(1 for c in cohort if c["role"] == "acute"),
                    "normal": sum(1 for c in cohort if c["role"] == "normal"),
                    "total": len(cohort),
                },
                "studies": cohort,
            },
            f,
            indent=2,
        )

    total_mb = sum(p.stat().st_size for p in IMG_OUT_DIR.glob("*.png")) / (1024 * 1024)
    print(f"Built ER cohort at {OUT_DIR} ({len(cohort)} studies, {total_mb:.1f} MB)")
    for c in cohort:
        print(
            f"  [{c['role']:8s}] {c['case_id']:24s} | {c['patient_name']:18s} ({c['patient_id']}) | "
            f"Acc={c['accession_number']} | Views={c['view_positions']} | Ind='{(c['indication'] or '')[:42]}'"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build a 20-study curated ER cohort from a local ReXGradient-160K download."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to your local ReXGradient-160K directory (containing metadata/valid_metadata_view_position.json)",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "er_cohort"),
        help="Output cohort directory (default: ./data/er_cohort)",
    )
    args = parser.parse_args()
    SOURCE_REX_DIR = Path(args.source).expanduser().resolve()
    OUT_DIR = Path(args.out).expanduser().resolve()
    IMG_OUT_DIR = OUT_DIR / "images"
    main()
