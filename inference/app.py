"""
OpenRad Shadow Eval — Pluggable ER CXR Report & ACR RADPEER Service (FastAPI)
-----------------------------------------------------------------------------
Supports two modes behind the exact same HTTP contract:
  - INFERENCE_MODE=mock     : Lightweight CPU shadow simulator + negation-aware RADPEER proxy
  - INFERENCE_MODE=medgemma : Real google/medgemma-2-E4B-it (or medgemma-1.5-4b-it) in 4-bit NF4 on RTX 4060
                              handling BOTH:
                                1. POST /analyze_cxr  (Shadow Report + 0..1000 Detection Boxes)
                                2. POST /grade_radpeer (Text-only ACR RADPEER 1/2/3 peer-review grader)

Note: Automated RADPEER grading via MedGemma is an unvalidated research/educational proxy.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

INFERENCE_MODE = os.getenv("INFERENCE_MODE", "mock").lower()
MEDGEMMA_MODEL_ID = os.getenv("MEDGEMMA_MODEL_ID", "google/medgemma-2-E4B-it")
LLAMACPP_URL = os.getenv("LLAMACPP_URL", "http://llama-server:8080").rstrip("/")
MODEL_VERSION = os.getenv(
    "MODEL_VERSION",
    f"{MEDGEMMA_MODEL_ID}-4bit" if INFERENCE_MODE == "medgemma" else (
        "medgemma-2-E4B-it-Q4_K_M-llamacpp" if INFERENCE_MODE in ("llamacpp", "openai_compat") else "mock-shadow-report-v1"
    ),
)
MEDGEMMA_MAX_NEW_TOKENS = int(os.getenv("MEDGEMMA_MAX_NEW_TOKENS", "1024"))
MEDGEMMA_GRADER_MAX_TOKENS = int(os.getenv("MEDGEMMA_GRADER_MAX_TOKENS", "768"))
MEDGEMMA_IMAGE_MAX_DIM = int(os.getenv("MEDGEMMA_IMAGE_MAX_DIM", "896"))
MEDGEMMA_ENABLE_THINKING = os.getenv("MEDGEMMA_ENABLE_THINKING", "false").lower() == "true"
PRELOAD_MODEL = os.getenv("PRELOAD_MODEL", "false").lower() == "true"

app = FastAPI(title="OpenRad Shadow AI & ACR RADPEER Service", version="0.5.0")


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class DetectionBox(BaseModel):
    label: str
    # MedGemma 1.5 normalized coordinates: [ymin, xmin, ymax, xmax] in 0..1000
    box_2d: list[int] = Field(..., min_length=4, max_length=4)
    view_index: int = 0


class PriorReportContext(BaseModel):
    accession_number: str = ""
    study_date: str = ""
    findings: str = ""
    impression: str = ""


class AnalyzeCXRRequest(BaseModel):
    images_b64: list[str] = Field(..., min_length=1, max_length=4)
    view_positions: list[str] = Field(default_factory=list)
    indication: str = ""
    patient_age: str = ""
    patient_sex: str = ""
    study_description: str = ""
    prior_report: PriorReportContext | None = None


class AnalyzeCXRResponse(BaseModel):
    model_version: str
    detections: list[DetectionBox]
    findings: str
    impression: str
    inference_ms: int


class GradeRadpeerRequest(BaseModel):
    indication: str = ""
    ai_findings: str
    ai_impression: str
    radiologist_findings: str
    radiologist_impression: str


class GradeRadpeerResponse(BaseModel):
    radpeer_score: int = Field(..., ge=1, le=3)
    radpeer_label: str
    agreements: list[str]
    missed_by_ai: list[str]
    overcalled_by_ai: list[str]
    rationale: str
    grader_version: str
    grading_ms: int


RADPEER_LABELS = {
    1: "1 — Concur with Interpretation",
    2: "2 — Minor Discrepancy (Unlikely Clinically Significant)",
    3: "3 — Major Discrepancy (Clinically Significant)",
}


# ---------------------------------------------------------------------------
# MedGemma-1.5-4B-IT (4-bit NF4) Engine — shared by report gen & RADPEER grader
# ---------------------------------------------------------------------------
_medgemma_lock = threading.Lock()
_medgemma_model: Any = None
_medgemma_processor: Any = None
_medgemma_load_error: str | None = None


DEFAULT_REPORT_SYSTEM_PROMPT = """You are an expert thoracic radiologist participating in a silent emergency-department AI evaluation.
Analyze the provided chest radiograph(s), clinical indication, and any prior signed radiology report.
Respond ONLY with a valid JSON object matching this exact schema (no markdown fences, no extra text):
{
  "findings": "Concise structured findings covering Lungs & Pleura, Cardiomediastinal Silhouette, Lines & Tubes, and Osseous structures. Explicitly note interval change if a prior report was provided.",
  "impression": "Numbered concise impression (1-3 points).",
  "detections": [
    {
      "label": "Short finding label (max 40 chars)",
      "box_2d": [ymin, xmin, ymax, xmax]
    }
  ]
}

Rules:
- Keep findings and impression concise and strictly grounded in visual evidence in the radiograph.
- For "detections", provide AT MOST 3 unique bounding boxes on the FIRST (frontal) radiograph ONLY for major focal abnormalities or key lines/tubes. Never repeat the same label. Return [] if the radiograph is normal.
- Coordinates are normalized [ymin, xmin, ymax, xmax] on a 0 to 1000 scale."""


DEFAULT_RADPEER_SYSTEM_PROMPT = """You are a senior board-certified thoracic radiologist conducting ACR RADPEER peer-review grading of a shadow AI preliminary chest X-ray report against the official signed radiologist report (ground truth).
Keep any internal thinking very brief (<40 words) and respond ONLY with a valid JSON object matching this exact schema (no markdown fences, no extra text):
{
  "radpeer_score": 1 | 2 | 3,
  "agreements": ["concise clinical finding both reports agree on"],
  "missed_by_ai": ["clinically relevant finding in the official report missed by AI"],
  "overcalled_by_ai": ["finding claimed by AI that is absent or contradicted by the official report"],
  "rationale": "1-2 sentence clinical justification for the ACR RADPEER score."
}

ACR RADPEER Grading Rubric:
- Score 1 (Concur): AI report agrees with the official report on all clinically meaningful findings (minor wording differences or stylistic variations are still Score 1).
- Score 2 (Minor Discrepancy): Discrepancy unlikely to be clinically significant (e.g., mild atelectasis, mild cardiomegaly, minor degenerative change, or benign overcall without major management impact).
- Score 3 (Major Discrepancy): Clinically significant miss or false positive that could alter ER management (e.g., missed or fabricated pneumothorax, moderate/large pleural effusion, focal pneumonia/consolidation, pulmonary edema, malpositioned tube/line, or calling a clearly normal chest X-ray acute pathology)."""

REPORT_SYSTEM_PROMPT = DEFAULT_REPORT_SYSTEM_PROMPT
RADPEER_SYSTEM_PROMPT = DEFAULT_RADPEER_SYSTEM_PROMPT


def _ensure_medgemma_loaded() -> tuple[Any, Any]:
    global _medgemma_model, _medgemma_processor, _medgemma_load_error

    if _medgemma_model is not None and _medgemma_processor is not None:
        return _medgemma_model, _medgemma_processor

    with _medgemma_lock:
        if _medgemma_model is not None and _medgemma_processor is not None:
            return _medgemma_model, _medgemma_processor

        import torch
        from transformers import (
            AutoConfig,
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        if not torch.cuda.is_available():
            _medgemma_load_error = "CUDA GPU not available inside container (check nvidia-smi & docker-compose.gpu.yml)"
            raise RuntimeError(_medgemma_load_error)

        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
        print(f"[MedGemma] Loading {MEDGEMMA_MODEL_ID} in 4-bit NF4 on {torch.cuda.get_device_name(0)}...")

        try:
            cfg = AutoConfig.from_pretrained(MEDGEMMA_MODEL_ID, token=hf_token)
            is_gemma4 = getattr(cfg, "model_type", "") == "gemma4"

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=not is_gemma4,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=is_gemma4,
            )

            # Gemma 4 E4B (MedGemma 2) has a 2.8B-param Per-Layer Embedding (PLE) lookup table (~5.6 GB)
            # and an audio tower (~0.6 GB) unused for chest X-rays. Keeping PLE + audio in host RAM
            # lets 100% of the vision tower and all transformer layers run natively on an 8 GB GPU.
            if is_gemma4:
                device_map: Any = {
                    "model.vision_tower": 0,
                    "model.embed_vision": 0,
                    "model.language_model.embed_tokens": 0,
                    "model.language_model.layers": 0,
                    "model.language_model.norm": 0,
                    "model.language_model.rotary_emb": 0,
                    "model.language_model.per_layer_model_projection": 0,
                    "model.language_model.per_layer_projection_norm": 0,
                    "lm_head": 0,
                    "model.language_model.embed_tokens_per_layer": "cpu",
                    "model.audio_tower": "cpu",
                    "model.embed_audio": "cpu",
                }
            else:
                device_map = "auto"

            _medgemma_processor = AutoProcessor.from_pretrained(MEDGEMMA_MODEL_ID, token=hf_token)
            try:
                _medgemma_model = AutoModelForImageTextToText.from_pretrained(
                    MEDGEMMA_MODEL_ID,
                    quantization_config=quant_config,
                    device_map=device_map,
                    dtype=torch.bfloat16,
                    token=hf_token,
                )
            except TypeError:
                _medgemma_model = AutoModelForImageTextToText.from_pretrained(
                    MEDGEMMA_MODEL_ID,
                    quantization_config=quant_config,
                    device_map=device_map,
                    torch_dtype=torch.bfloat16,
                    token=hf_token,
                )
            _medgemma_model.eval()
            if is_gemma4:
                # Prevent accelerate's AlignDevicesHook from trying to copy the 5.6 GB
                # Per-Layer Embedding table onto the 8 GB GPU during forward(). Instead,
                # perform the tiny index lookup on CPU and move only the fetched embeddings to GPU.
                from accelerate.hooks import remove_hook_from_module

                lm = getattr(getattr(_medgemma_model, "model", None), "language_model", None)
                ple = getattr(lm, "embed_tokens_per_layer", None)
                if ple is not None:
                    remove_hook_from_module(ple, recurse=True)
                    ple.to("cpu")
                    orig_ple_forward = ple.forward

                    def _cpu_ple_forward(input_ids, *args, **kwargs):
                        target_dev = input_ids.device
                        out = orig_ple_forward(input_ids.to("cpu"), *args, **kwargs)
                        return out.to(target_dev)

                    ple.forward = _cpu_ple_forward

            _medgemma_load_error = None
            alloc_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
            print(f"[MedGemma] Ready! VRAM allocated: {alloc_gb:.2f} GB")
            return _medgemma_model, _medgemma_processor
        except Exception as exc:
            _medgemma_load_error = f"{type(exc).__name__}: {exc}"
            print(f"[MedGemma] Load failed: {_medgemma_load_error}")
            raise


def _decode_images(images_b64: list[str]) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for idx, b64 in enumerate(images_b64):
        try:
            raw = base64.b64decode(b64)
            imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image at index {idx}: {exc}")
    return imgs


def _strip_medgemma_thought(raw_text: str) -> str:
    """Strip MedGemma 2 (<|channel>thought...<channel|>) and 1.5 (<unused94>thought...<unused95>) blocks."""
    text = raw_text or ""
    if "<channel|>" in text:
        text = text.split("<channel|>", 1)[1]
    elif "<|channel>" in text:
        text = re.sub(r"<\|channel>\s*thought\b.*?(?=\{|\Z)", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<unused95>" in text:
        text = text.split("<unused95>", 1)[1]
    else:
        text = re.sub(r"<unused94>\s*thought\b.*?(?=\{|\Z)", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Remove trailing turn/EOS special tokens preserved when decoding with skip_special_tokens=False
    text = re.sub(r"(?:<turn\|>|<\|turn>|<end_of_turn>|<eos>|<pad>|<bos>)+", "", text)
    return text.strip()


def _format_chat_prompt(processor: Any, messages: list[dict], json_prefix: str) -> tuple[str, str]:
    use_prefix = "" if MEDGEMMA_ENABLE_THINKING else json_prefix
    try:
        base = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=MEDGEMMA_ENABLE_THINKING,
        )
    except TypeError:
        base = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
    return base + use_prefix, use_prefix


def _extract_json_dict(raw_text: str) -> dict | None:
    text = _strip_medgemma_thought(raw_text)
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()

    # Try strict and lenient (strict=False allows raw newlines inside strings)
    # raw_decode from the first '{' so trailing extra '}' or notes never break parsing.
    decoder = json.JSONDecoder(strict=False)
    candidates = [text, re.sub(r",\s*([}\]])", r"\1", text)]

    for cand in candidates:
        idx = cand.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(cand, idx)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
            idx = cand.find("{", idx + 1)

    # Last-resort repair: if output was truncated mid-JSON, try closing open quotes/braces
    idx = text.find("{")
    if idx != -1:
        snippet = re.sub(r",\s*([}\]])", r"\1", text[idx:])
        for suffix in ('"}', '"]}', '"} }', "}", "]}"):
            try:
                obj, _ = decoder.raw_decode(snippet + suffix)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def _sanitize_detections(raw_dets: Any) -> list[DetectionBox]:
    if not isinstance(raw_dets, list):
        return []
    cleaned: list[DetectionBox] = []
    seen_labels: set[str] = set()
    for item in raw_dets[:12]:
        if len(cleaned) >= 4:
            break
        if not isinstance(item, dict):
            continue
        box = item.get("box_2d")
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            coords = [int(round(float(v))) for v in box]
        except Exception:
            continue
        if max(coords) <= 1 and any(isinstance(v, float) and 0 < v <= 1 for v in box):
            coords = [int(round(float(v) * 1000)) for v in box]

        ymin, xmin, ymax, xmax = [max(0, min(1000, c)) for c in coords]
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if (ymax - ymin) < 15 or (xmax - xmin) < 15:
            continue

        label = str(item.get("label") or "Finding").strip()[:48]
        norm_lbl = label.lower()
        if norm_lbl in seen_labels:
            continue
        seen_labels.add(norm_lbl)
        cleaned.append(DetectionBox(label=label, box_2d=[ymin, xmin, ymax, xmax], view_index=0))
    return cleaned


def _extract_json_string_field(text: str, field: str) -> str:
    m = re.search(rf'"{re.escape(field)}"\s*:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.DOTALL)
    if not m:
        return ""
    try:
        return json.loads(f'"{m.group(1)}"').strip()
    except Exception:
        return m.group(1).replace("\\n", "\n").replace('\\"', '"').strip()


def _stringify_report_field(val: Any) -> str:
    if isinstance(val, list):
        return "\n".join(str(x).strip() for x in val if str(x).strip()).strip()
    if isinstance(val, dict):
        return "\n".join(f"{k}: {v}" for k, v in val.items() if str(v).strip()).strip()
    return str(val or "").strip()


def _parse_medgemma_report(raw_text: str) -> dict:
    parsed = _extract_json_dict(raw_text)
    if parsed:
        findings = _stringify_report_field(parsed.get("findings"))
        impression = _stringify_report_field(parsed.get("impression"))
        if findings or impression:
            return {
                "detections": _sanitize_detections(parsed.get("detections")),
                "findings": findings or impression,
                "impression": impression or findings,
            }

    cleaned = _strip_medgemma_thought(raw_text).strip()
    cleaned = re.sub(r"^```(?:json|text|markdown)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # Salvage findings/impression from truncated JSON (e.g. if detections ran long)
    salvaged_f = _extract_json_string_field(cleaned, "findings")
    salvaged_i = _extract_json_string_field(cleaned, "impression")
    if salvaged_f or salvaged_i:
        return {
            "detections": [],
            "findings": salvaged_f or salvaged_i,
            "impression": salvaged_i or salvaged_f,
        }

    # Resilient prose fallback: cleanly separate FINDINGS and IMPRESSION sections
    imp_match = re.search(r"(?im)^\s*\*?\*?IMPRESSION\s*:\*?\*?\s*", cleaned)
    if imp_match:
        findings_part = cleaned[: imp_match.start()].strip()
        impression_part = cleaned[imp_match.end() :].strip()
    else:
        findings_part = cleaned
        impression_part = ""

    findings_part = re.sub(r"(?im)^\s*\*?\*?FINDINGS\s*:\*?\*?\s*", "", findings_part).strip()
    if not impression_part and findings_part:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", findings_part) if s.strip()]
        impression_part = sents[-1] if sents else findings_part[:300]

    return {
        "detections": [],
        "findings": findings_part[:2200],
        "impression": impression_part[:800],
    }


def _parse_radpeer_output(raw_text: str) -> dict:
    parsed = _extract_json_dict(raw_text)
    if not parsed:
        cleaned = _strip_medgemma_thought(raw_text)
        m_score = re.search(r'"?radpeer_score"?\s*[:=]\s*([123])', cleaned, flags=re.IGNORECASE)
        score = int(m_score.group(1)) if m_score else 2
        m_rat = re.search(r'"?rationale"?\s*:\s*"([^"]+)', cleaned, flags=re.IGNORECASE)
        rationale = (
            m_rat.group(1).strip()[:500]
            if m_rat
            else "Automated RADPEER comparison completed."
        )
        return {
            "radpeer_score": score,
            "agreements": [],
            "missed_by_ai": [],
            "overcalled_by_ai": [],
            "rationale": rationale,
        }
    try:
        score = int(parsed.get("radpeer_score", 2))
    except Exception:
        score = 2
    score = max(1, min(3, score))

    def _clean_list(v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        return [str(x).strip()[:80] for x in v if str(x).strip()][:8]

    return {
        "radpeer_score": score,
        "agreements": _clean_list(parsed.get("agreements")),
        "missed_by_ai": _clean_list(parsed.get("missed_by_ai")),
        "overcalled_by_ai": _clean_list(parsed.get("overcalled_by_ai")),
        "rationale": str(parsed.get("rationale") or "").strip()[:500],
    }


def _build_clinical_prompt(req: AnalyzeCXRRequest, num_images: int) -> str:
    views = ", ".join(req.view_positions) if req.view_positions else f"{num_images} chest view(s)"
    lines = [
        f"Study: {req.study_description or 'Chest Radiograph'}",
        f"Views provided (in order): {views}",
        f"Patient Demographics: Sex={req.patient_sex or 'Unknown'}, Age={req.patient_age or 'Unknown'}",
        f"Clinical Indication: {req.indication or 'Not provided'}",
    ]
    if req.prior_report and (req.prior_report.findings or req.prior_report.impression):
        lines.append("")
        lines.append(f"PRIOR SIGNED RADIOLOGY REPORT (Date: {req.prior_report.study_date or 'Prior'}):")
        if req.prior_report.findings:
            lines.append(f"Prior Findings: {req.prior_report.findings}")
        if req.prior_report.impression:
            lines.append(f"Prior Impression: {req.prior_report.impression}")
        lines.append("Please explicitly note interval changes compared to the prior report.")
    lines.append("")
    lines.append("Generate the JSON detections (on image 1), structured findings, and impression.")
    return "\n".join(lines)


def _run_medgemma_report(req: AnalyzeCXRRequest, images: list[Image.Image]) -> AnalyzeCXRResponse:
    import torch

    t0 = time.perf_counter()
    model, processor = _ensure_medgemma_loaded()

    resized: list[Image.Image] = []
    for im in images[:2]:
        copy_im = im.copy()
        copy_im.thumbnail((MEDGEMMA_IMAGE_MAX_DIM, MEDGEMMA_IMAGE_MAX_DIM), Image.Resampling.LANCZOS)
        resized.append(copy_im)

    prompt_text = _build_clinical_prompt(req, len(resized))
    user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in resized]
    user_content.append({"type": "text", "text": prompt_text})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": REPORT_SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]

    with _medgemma_lock:
        prompt_str, used_prefix = _format_chat_prompt(processor, messages, '{\n  "findings": "')
        inputs = processor(
            text=prompt_str,
            images=resized,
            return_tensors="pt",
        ).to(model.device)
        if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point():
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            generation = model.generate(
                **inputs,
                max_new_tokens=MEDGEMMA_MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.12,
            )
            generated_ids = generation[0][input_len:]

        raw_text = used_prefix + processor.decode(generated_ids, skip_special_tokens=False)
        del inputs, generation, generated_ids
        torch.cuda.empty_cache()

    parsed = _parse_medgemma_report(raw_text)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return AnalyzeCXRResponse(
        model_version=MODEL_VERSION,
        detections=parsed["detections"],
        findings=parsed["findings"],
        impression=parsed["impression"],
        inference_ms=elapsed_ms,
    )


def _run_medgemma_radpeer_grade(req: GradeRadpeerRequest) -> GradeRadpeerResponse:
    import torch

    t0 = time.perf_counter()
    model, processor = _ensure_medgemma_loaded()

    user_prompt = (
        f"Clinical Indication: {req.indication or 'Not provided'}\n\n"
        f"=== OFFICIAL SIGNED RADIOLOGIST REPORT (GROUND TRUTH) ===\n"
        f"Findings: {req.radiologist_findings or 'N/A'}\n"
        f"Impression: {req.radiologist_impression or 'N/A'}\n\n"
        f"=== SHADOW AI REPORT (BEING EVALUATED) ===\n"
        f"Findings: {req.ai_findings or 'N/A'}\n"
        f"Impression: {req.ai_impression or 'N/A'}\n\n"
        f"Assign the ACR RADPEER score (1, 2, or 3) and list clinical agreements, missed findings, and overcalls in JSON."
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": RADPEER_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
    ]

    with _medgemma_lock:
        prompt_str, used_prefix = _format_chat_prompt(processor, messages, '{\n  "radpeer_score": ')
        inputs = processor(
            text=prompt_str,
            return_tensors="pt",
        ).to(model.device)
        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            generation = model.generate(
                **inputs,
                max_new_tokens=MEDGEMMA_GRADER_MAX_TOKENS,
                do_sample=False,
                repetition_penalty=1.12,
            )
            generated_ids = generation[0][input_len:]

        raw_text = used_prefix + processor.decode(generated_ids, skip_special_tokens=False)
        del inputs, generation, generated_ids
        torch.cuda.empty_cache()

    parsed = _parse_radpeer_output(raw_text)
    score = parsed["radpeer_score"]
    return GradeRadpeerResponse(
        radpeer_score=score,
        radpeer_label=RADPEER_LABELS[score],
        agreements=parsed["agreements"],
        missed_by_ai=parsed["missed_by_ai"],
        overcalled_by_ai=parsed["overcalled_by_ai"],
        rationale=parsed["rationale"],
        grader_version=f"{MODEL_VERSION}-radpeer-judge",
        grading_ms=int((time.perf_counter() - t0) * 1000),
    )


# ---------------------------------------------------------------------------
# llama.cpp / OpenAI-Compatible Multimodal Backend (Fast CUDA GGUF + Thinking)
# ---------------------------------------------------------------------------
def _encode_resized_png_b64(img: Image.Image) -> str:
    copy_im = img.copy()
    copy_im.thumbnail((MEDGEMMA_IMAGE_MAX_DIM, MEDGEMMA_IMAGE_MAX_DIM), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy_im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _llamacpp_chat(messages: list[dict], max_tokens: int) -> str:
    body: dict[str, Any] = {
        "model": MODEL_VERSION,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "repeat_penalty": 1.1,
        "chat_template_kwargs": {"enable_thinking": MEDGEMMA_ENABLE_THINKING},
    }
    req = urllib.request.Request(
        f"{LLAMACPP_URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        # Fallback if a very long thought still ran out of max_tokens
        content = str(msg["reasoning_content"])
    return content


def _run_llamacpp_report(req: AnalyzeCXRRequest, images: list[Image.Image]) -> AnalyzeCXRResponse:
    t0 = time.perf_counter()
    prompt_text = _build_clinical_prompt(req, min(2, len(images)))
    user_parts: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_resized_png_b64(im)}"}}
        for im in images[:2]
    ]
    user_parts.append({"type": "text", "text": prompt_text})

    messages = [
        {"role": "system", "content": REPORT_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]
    raw_text = _llamacpp_chat(messages, max_tokens=MEDGEMMA_MAX_NEW_TOKENS)
    parsed = _parse_medgemma_report(raw_text)
    return AnalyzeCXRResponse(
        model_version=MODEL_VERSION,
        detections=parsed["detections"],
        findings=parsed["findings"],
        impression=parsed["impression"],
        inference_ms=int((time.perf_counter() - t0) * 1000),
    )


def _run_llamacpp_radpeer_grade(req: GradeRadpeerRequest) -> GradeRadpeerResponse:
    t0 = time.perf_counter()
    user_prompt = (
        f"Clinical Indication: {req.indication or 'Not provided'}\n\n"
        f"=== OFFICIAL SIGNED RADIOLOGIST REPORT (GROUND TRUTH) ===\n"
        f"Findings: {req.radiologist_findings or 'N/A'}\n"
        f"Impression: {req.radiologist_impression or 'N/A'}\n\n"
        f"=== SHADOW AI REPORT (BEING EVALUATED) ===\n"
        f"Findings: {req.ai_findings or 'N/A'}\n"
        f"Impression: {req.ai_impression or 'N/A'}\n\n"
        f"Assign the ACR RADPEER score (1, 2, or 3) and list clinical agreements, missed findings, and overcalls in JSON."
    )
    messages = [
        {"role": "system", "content": RADPEER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    raw_text = _llamacpp_chat(messages, max_tokens=MEDGEMMA_GRADER_MAX_TOKENS)
    parsed = _parse_radpeer_output(raw_text)
    score = parsed["radpeer_score"]
    return GradeRadpeerResponse(
        radpeer_score=score,
        radpeer_label=RADPEER_LABELS[score],
        agreements=parsed["agreements"],
        missed_by_ai=parsed["missed_by_ai"],
        overcalled_by_ai=parsed["overcalled_by_ai"],
        rationale=parsed["rationale"],
        grader_version=f"{MODEL_VERSION}-radpeer-judge",
        grading_ms=int((time.perf_counter() - t0) * 1000),
    )


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip().splitlines()[0]
        name, used_mib, total_mib = [p.strip() for p in out.split(",")]
        return {
            "cuda_available": True,
            "gpu_name": name,
            "vram_allocated_gb": round(float(used_mib) / 1024.0, 2),
            "vram_total_gb": round(float(total_mib) / 1024.0, 2),
        }
    except Exception:
        return {"cuda_available": False}


# ---------------------------------------------------------------------------
# Mock Mode + Negation-Aware 8-Finding Clinical RADPEER Proxy (Zero GPU)
# ---------------------------------------------------------------------------
CLINICAL_FINDINGS: list[tuple[str, bool, tuple[str, ...]]] = [
    # (label, is_major_er_finding, regex_terms)
    ("Pneumothorax", True, (r"pneumothorax",)),
    ("Pleural Effusion", True, (r"pleural effusion", r"effusion", r"costophrenic.*blunt")),
    ("Pneumonia / Consolidation", True, (r"pneumonia", r"consolidation", r"infiltrate", r"airspace opac")),
    ("Pulmonary Edema", True, (r"pulmonary edema", r"vascular congestion", r"interstitial edema", r"edema")),
    ("Support Lines / Tubes", True, (r"endotracheal", r"ett\b", r"picc", r"chest tube", r"nasogastric", r"orogastric", r"catheter")),
    ("Cardiomegaly", False, (r"cardiomegaly", r"enlarged heart", r"enlargement of the cardiac", r"heart appears enlarged")),
    ("Atelectasis", False, (r"atelectasis", r"volume loss", r"basilar opacity")),
]

NEGATION_PREFIX = re.compile(
    r"(?:\bno\b|\bwithout\b|\bnegative for\b|\babsent\b|\bnormal\b|\bclear of\b|\bfree of\b|\bno evidence of\b|\bnot seen\b|\bno focal\b|\bno acute\b|\bremoval of\b)",
    re.IGNORECASE,
)


def _extract_present_findings(text: str) -> set[str]:
    """Sentence-level negation-aware extraction of core chest X-ray findings."""
    present: set[str] = set()
    sentences = re.split(r"[.;\n]+", text or "")
    for sent in sentences:
        s_clean = sent.strip()
        if not s_clean:
            continue
        for label, _, patterns in CLINICAL_FINDINGS:
            for pat in patterns:
                for m in re.finditer(pat, s_clean, flags=re.IGNORECASE):
                    # Check up to 90 chars back within the same clause (handles lists like
                    # "without focal consolidation, pleural effusion, or pneumothorax")
                    window = s_clean[max(0, m.start() - 90) : m.start()]
                    # Stop negation scope if a contrast clause ("but", "however") appears after negation
                    clause = re.split(r"\b(?:but|however|though|except)\b", window, flags=re.IGNORECASE)[-1]
                    if not NEGATION_PREFIX.search(clause):
                        present.add(label)
                        break
    return present


def _run_mock_radpeer_grade(req: GradeRadpeerRequest) -> GradeRadpeerResponse:
    t0 = time.perf_counter()
    rad_text = f"{req.radiologist_findings} {req.radiologist_impression}"
    ai_text = f"{req.ai_findings} {req.ai_impression}"

    rad_set = _extract_present_findings(rad_text)
    ai_set = _extract_present_findings(ai_text)
    major_map = {label: is_major for label, is_major, _ in CLINICAL_FINDINGS}

    agreements = sorted(rad_set & ai_set)
    missed = sorted(rad_set - ai_set)
    overcalled = sorted(ai_set - rad_set)

    if not rad_set and not ai_set:
        agreements = ["No acute cardiopulmonary abnormality"]
        score = 1
        rationale = "Both the official radiologist report and shadow AI report agree there is no acute cardiopulmonary finding."
    elif not missed and not overcalled:
        score = 1
        rationale = f"Shadow AI concurs with the official radiologist on all extracted clinical findings ({', '.join(agreements)})."
    else:
        has_major_miss = any(major_map.get(x, True) for x in missed)
        has_major_overcall = any(major_map.get(x, True) for x in overcalled)
        if has_major_miss or has_major_overcall:
            score = 3
            parts = []
            if missed:
                parts.append(f"missed {', '.join(missed)}")
            if overcalled:
                parts.append(f"overcalled {', '.join(overcalled)}")
            rationale = f"Clinically significant discrepancy: shadow AI {' and '.join(parts)} relative to the signed radiologist report."
        else:
            score = 2
            rationale = "Minor discrepancy limited to non-urgent findings (e.g., mild cardiomegaly/atelectasis) unlikely to change ER management."

    return GradeRadpeerResponse(
        radpeer_score=score,
        radpeer_label=RADPEER_LABELS[score],
        agreements=agreements,
        missed_by_ai=missed,
        overcalled_by_ai=overcalled,
        rationale=rationale,
        grader_version="negation-matcher-radpeer-proxy-v1",
        grading_ms=max(1, int((time.perf_counter() - t0) * 1000)),
    )


def _run_mock_report(req: AnalyzeCXRRequest, images: list[Image.Image]) -> AnalyzeCXRResponse:
    t0 = time.perf_counter()
    time.sleep(random.uniform(0.7, 1.3))

    dims = [im.size for im in images]
    indication_lc = (req.indication or "").lower()
    views_str = ", ".join(req.view_positions) if req.view_positions else f"{len(dims)} view(s)"
    prior_prefix = ""
    if req.prior_report and (req.prior_report.impression or req.prior_report.findings):
        p_date = req.prior_report.study_date or "prior exam"
        p_imp = (req.prior_report.impression or req.prior_report.findings)[:140]
        prior_prefix = f'COMPARISON: Prior chest radiograph ({p_date}; prior impression: "{p_imp}").\n'

    if any(k in indication_lc for k in ("pneumothorax", "trauma", "mvc")):
        detections = [
            DetectionBox(label="Suspected R apical pneumothorax", box_2d=[110, 175, 310, 415]),
        ]
        findings = (
            f"Lungs & Pleura ({views_str}, {dims[0][0]}x{dims[0][1]}px): Subtle right apical lucency "
            "raising suspicion for small pneumothorax. No large pleural effusion. "
            "Cardiomediastinal silhouette is midline. Osseous structures intact."
        )
        impression = "1. Suspected small right apical pneumothorax (shadow mock simulation)."
    elif any(k in indication_lc for k in ("picc", "intubat", "tube", "orogastric", "line")):
        detections = [
            DetectionBox(label="Support line / tube tip", box_2d=[260, 420, 480, 590]),
        ]
        findings = (
            f"Lines & Tubes ({views_str}): Central venous/support catheter projects over the "
            "mediastinum. Lungs show mild bibasilar atelectasis without pneumothorax. "
            "Cardiomediastinal contour is stable."
        )
        impression = "1. Support line/tube identified; correlate tip position clinically.\n2. Mild bibasilar atelectasis."
    elif any(k in indication_lc for k in ("fever", "cough", "pneumonia", "shortness", "sob", "hypoxia", "edema")):
        detections = [
            DetectionBox(label="R lower lung airspace opacity", box_2d=[540, 175, 790, 440]),
            DetectionBox(label="Mild cardiomegaly", box_2d=[465, 395, 775, 735]),
        ]
        findings = (
            f"Lungs & Pleura ({views_str}): Patchy right lower lobe airspace opacity compatible "
            "with consolidation/pneumonia. No pneumothorax or large pleural effusion. "
            "Cardiomediastinal silhouette shows mild cardiomegaly."
        )
        impression = "1. Right lower lobe consolidation, suspicious for pneumonia.\n2. Mild cardiomegaly."
    else:
        detections = []
        findings = (
            f"Lungs & Pleura ({views_str}): The lungs are clear without focal consolidation, "
            "pleural effusion, or pneumothorax. Cardiomediastinal silhouette and osseous structures are normal."
        )
        impression = "1. No acute cardiopulmonary abnormality."

    if prior_prefix:
        findings = f"{prior_prefix}{findings}"
        impression = f"{impression}\n(Interval comparison referenced against prior exam dated {req.prior_report.study_date or 'prior'}.)"

    return AnalyzeCXRResponse(
        model_version=MODEL_VERSION,
        detections=detections,
        findings=findings,
        impression=impression,
        inference_ms=int((time.perf_counter() - t0) * 1000),
    )


@app.on_event("startup")
def _maybe_preload() -> None:
    if INFERENCE_MODE == "medgemma" and PRELOAD_MODEL:
        threading.Thread(target=_ensure_medgemma_loaded, daemon=True).start()


class InferenceConfigRequest(BaseModel):
    enable_thinking: bool


class PromptConfigRequest(BaseModel):
    report_system_prompt: str | None = None
    radpeer_system_prompt: str | None = None
    reset: bool = False


def _prompts_payload() -> dict:
    return {
        "report_system_prompt": REPORT_SYSTEM_PROMPT,
        "radpeer_system_prompt": RADPEER_SYSTEM_PROMPT,
        "default_report_system_prompt": DEFAULT_REPORT_SYSTEM_PROMPT,
        "default_radpeer_system_prompt": DEFAULT_RADPEER_SYSTEM_PROMPT,
        "is_report_custom": REPORT_SYSTEM_PROMPT.strip() != DEFAULT_REPORT_SYSTEM_PROMPT.strip(),
        "is_radpeer_custom": RADPEER_SYSTEM_PROMPT.strip() != DEFAULT_RADPEER_SYSTEM_PROMPT.strip(),
    }


@app.post("/config")
def update_inference_config(req: InferenceConfigRequest) -> dict:
    global MEDGEMMA_ENABLE_THINKING
    MEDGEMMA_ENABLE_THINKING = bool(req.enable_thinking)
    return {"thinking_enabled": MEDGEMMA_ENABLE_THINKING}


@app.get("/prompts")
def get_prompts() -> dict:
    return _prompts_payload()


@app.post("/prompts")
def update_prompts(req: PromptConfigRequest) -> dict:
    global REPORT_SYSTEM_PROMPT, RADPEER_SYSTEM_PROMPT
    if req.reset:
        REPORT_SYSTEM_PROMPT = DEFAULT_REPORT_SYSTEM_PROMPT
        RADPEER_SYSTEM_PROMPT = DEFAULT_RADPEER_SYSTEM_PROMPT
        return _prompts_payload()
    if req.report_system_prompt is not None:
        cleaned = req.report_system_prompt.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="report_system_prompt cannot be empty")
        REPORT_SYSTEM_PROMPT = cleaned
    if req.radpeer_system_prompt is not None:
        cleaned = req.radpeer_system_prompt.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="radpeer_system_prompt cannot be empty")
        RADPEER_SYSTEM_PROMPT = cleaned
    return _prompts_payload()


@app.get("/health")
def health() -> dict:
    gpu_info: dict[str, Any] = {"cuda_available": False}
    model_loaded = _medgemma_model is not None
    load_err = _medgemma_load_error

    if INFERENCE_MODE == "medgemma":
        try:
            import torch

            if torch.cuda.is_available():
                gpu_info = {
                    "cuda_available": True,
                    "gpu_name": torch.cuda.get_device_name(0),
                    "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2),
                    "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
                }
        except Exception as exc:
            gpu_info = {"cuda_available": False, "error": str(exc)}
    elif INFERENCE_MODE in ("llamacpp", "openai_compat"):
        gpu_info = _query_nvidia_smi()
        try:
            with urllib.request.urlopen(f"{LLAMACPP_URL}/health", timeout=2) as r:
                h = json.loads(r.read().decode("utf-8"))
                model_loaded = r.status == 200 and h.get("status") == "ok"
                load_err = None if model_loaded else str(h)
        except Exception as exc:
            model_loaded = False
            load_err = str(exc)

    return {
        "status": "ok",
        "mode": INFERENCE_MODE,
        "model_version": MODEL_VERSION,
        "thinking_enabled": MEDGEMMA_ENABLE_THINKING,
        "custom_prompt": (
            REPORT_SYSTEM_PROMPT.strip() != DEFAULT_REPORT_SYSTEM_PROMPT.strip()
            or RADPEER_SYSTEM_PROMPT.strip() != DEFAULT_RADPEER_SYSTEM_PROMPT.strip()
        ),
        "model_loaded": model_loaded,
        "load_error": load_err,
        "gpu": gpu_info,
    }


@app.post("/analyze_cxr", response_model=AnalyzeCXRResponse)
def analyze_cxr(req: AnalyzeCXRRequest) -> AnalyzeCXRResponse:
    images = _decode_images(req.images_b64)
    if INFERENCE_MODE == "mock":
        return _run_mock_report(req, images)
    if INFERENCE_MODE == "medgemma":
        try:
            return _run_medgemma_report(req, images)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"MedGemma report generation failed: {exc}")
    if INFERENCE_MODE in ("llamacpp", "openai_compat"):
        try:
            return _run_llamacpp_report(req, images)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"llama.cpp report generation failed: {exc}")
    raise HTTPException(status_code=501, detail=f"Unsupported INFERENCE_MODE='{INFERENCE_MODE}'")


@app.post("/grade_radpeer", response_model=GradeRadpeerResponse)
def grade_radpeer(req: GradeRadpeerRequest) -> GradeRadpeerResponse:
    if INFERENCE_MODE == "mock":
        return _run_mock_radpeer_grade(req)
    if INFERENCE_MODE == "medgemma":
        try:
            return _run_medgemma_radpeer_grade(req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"MedGemma RADPEER grading failed: {exc}")
    if INFERENCE_MODE in ("llamacpp", "openai_compat"):
        try:
            return _run_llamacpp_radpeer_grade(req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"llama.cpp RADPEER grading failed: {exc}")
    raise HTTPException(status_code=501, detail=f"Unsupported INFERENCE_MODE='{INFERENCE_MODE}'")
