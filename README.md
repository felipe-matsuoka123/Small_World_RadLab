# OpenRad ER — Local Radiology IT, Silent AI Shadow Deployment & ACR RADPEER Lab

**OpenRad ER** is an open-source, 100% local educational laboratory that simulates a real Emergency Room radiology IT workflow and **Silent Deployment (Shadow Mode)** evaluation of **MedGemma 2 (`google/medgemma-2-E4B-it`)** on consumer hardware (tested on a single 8 GB **NVIDIA RTX 4060**).

Everything runs in Docker on your own machine — **no cloud uploads, no PHI leaves your workstation, and you can test it on your own de-identified Chest X-Rays.**

> **Educational & Research Use Only:** This project is an educational radiology-IT simulation and research benchmark. It is **not** a medical device and must **not** be used for clinical diagnosis, triage, or patient care. Automated ACR RADPEER scoring via MedGemma is an unvalidated educational proxy.

---

## What It Simulates

When you launch a batch of 1–10 Chest X-Rays from **X-Ray Room 1, 2, or 3** (`http://localhost:8500`), real DICOM studies travel across a local hospital network (`pacs-net`) and split into two parallel tracks:

1. **Human Radiologist Track (Top Branch):** Reads the official study in **OHIF v3** and signs the reference radiologist report without being biased by AI.
2. **Silent Shadow AI Track (Apache Airflow DAG `er_cxr_triage`):**
   - **PACS Download (`GET orthanc:8042`)**: Orthanc's `OnStableStudy` webhook triggers Airflow, which validates the study, guards against infinite AI loops (`Manufacturer == OpenRad-AI`), fetches the DICOM, converts `MONOCHROME1` / Window-Level, strips PHI, and retrieves any **Prior Signed Report** from PostgreSQL.
   - **MedGemma AI (`openrad-inference :8000`)**: Queued through Airflow's `gpu_pool (slots=1)` so an 8 GB GPU never OOMs during ER rushes. Generates a structured shadow report (`findings`, `impression`) + normalized `0–1000` bounding boxes.
   - **Save to PACS (`STOW-RS :8042`)**: Burns AI detection boxes into a DICOM Secondary Capture overlay and pushes it back to Orthanc PACS via **DICOMweb STOW-RS**.
3. **Convergence — Automated ACR RADPEER (`1 / 2 / 3`):** Compares the Human Radiologist Report against the MedGemma Shadow Report, computes a **RADPEER 1 (Concur) / 2 (Minor) / 3 (Major)** score with agreements, missed findings, and overcalls, and saves the complete audit record to PostgreSQL.

---

## Architecture & Docker Networking (`pacs-net`)

| Component | Container | AE Title / Protocol | Host Port → Container Port |
|---|---|---|---|
| **Main Web App (Pipeline + Reports)** | `openrad-dashboard` | HTTP / FastAPI | `localhost:8500` → `:8500` |
| **Virtual X-Ray Rooms 1–3** | `openrad-dashboard` / `openrad-xray-sim` | `XRAY_ROOM_01`, `02`, `03` (`DIMSE C-STORE`) | Internal `pacs-net` → `:4242` |
| **PACS Server + OHIF v3** | `openrad-pacs` (Orthanc) | `ORTHANC_PACS` (`DIMSE`, `DICOMweb`, `OHIF`) | `:4242` (DIMSE), `:8042` (HTTP/OHIF) |
| **Workflow Orchestrator** | `openrad-airflow` (Apache Airflow) | REST API + `gpu_pool (slots=1)` | `localhost:8081` → `:8080` (`admin`/`admin`) |
| **AI Inference & RADPEER Grader** | `openrad-inference` | HTTP `/analyze_cxr`, `/grade_radpeer` | `localhost:8000` → `:8000` |
| **Audit & PACS Index DB** | `openrad-postgres` (PostgreSQL 16) | `orthanc`, `airflow`, `openrad_audit` | `localhost:5433` → `:5432` |

---

## Quick Start (60 Seconds)

### Prerequisites
- Docker Engine + Docker Compose v2
- Python 3 (standard library only for the synthetic demo)
- *(Optional, GPU mode only)* NVIDIA GPU (≥ 8 GB VRAM) + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) + a free Hugging Face token after accepting the license at [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it)

### Option A — CPU Mock Mode (Works on Any Laptop, Zero Token Needed)
```bash
git clone https://github.com/felipe-matsuoka123/Small_World_RadLab.git
cd Small_World_RadLab
./start.sh mock
```
Open **http://localhost:8500**, pick **1–10 images** with the slider, and click **Run**.

### Option B — Local GPU Mode with MedGemma 2 (`google/medgemma-2-E4B-it`, 4-bit NF4)
```bash
cp .env.example .env
# Edit .env and set HF_TOKEN=hf_your_token_here
./start.sh gpu
```
First launch downloads `google/medgemma-2-E4B-it` into a persistent Docker volume (`hf-cache`) and loads it in 4-bit NF4 (~4–5 GB VRAM on an RTX 4060). You can also switch to `google/medgemma-1.5-4b-it` anytime via `MEDGEMMA_MODEL_ID` in `.env`.

---

## Try It on Your Own Data (Bring Your Own Dataset)

No restricted medical images are bundled in this repository (`data/er_cohort/` is git-ignored). You can run OpenRad ER on **any de-identified Chest X-Ray dataset**:

### 1. Instant Synthetic Demo (Default)
If `data/er_cohort/` is empty, `./start.sh` automatically runs:
```bash
python3 scripts/generate_demo_cohort.py
```
This creates 6 lightweight synthetic CXR phantoms (including 1 longitudinal prior + follow-up pair) with zero extra Python packages.

### 2. Import Your Own Folder of CXRs (`.png`, `.jpg`, or `.dcm` + Optional CSV)
```bash
python3 scripts/import_custom_cohort.py \
  --images /path/to/your_deidentified_cxrs \
  --csv /path/to/reference_reports.csv
```
Your CSV only needs a `filename` column; optional columns include `patient_id`, `patient_name`, `study_date`, `view_position`, `indication`, `findings`, `impression`, and `role` (`prior`, `followup`, `acute`, or `normal`).

After importing a new dataset, restart the dashboard and seed any `prior` studies:
```bash
docker compose restart dashboard
docker exec openrad-xray-sim python xray_machine.py seed-priors
```

### 3. Reference Example: ReXGradient-160K
In our local experiments, we evaluated MedGemma against real multi-view chest radiographs and official radiologist reports from **ReXGradient-160K** (`rajpurkarlab/ReXGradient-160K`), sampling 20 diverse studies (5 longitudinal prior/follow-up pairs, 5 acute ER cases, and 5 normal controls).

Because ReXGradient-160K is governed by a non-commercial Data Access Agreement that prohibits redistribution, users who wish to reproduce the ReXGradient setup must individually request access on Hugging Face and run the included cohort builder locally:
```bash
python3 scripts/build_er_cohort.py --source /path/to/your/ReXGradient
```
*Attribution: Example experiments referenced in this repository use data from the **ReXGradient-160K Data Repository**, sourced from **Gradient Health**, under its Non-Commercial Data Access and Use Agreement.*

---

## Useful Commands

```bash
# Run an offline batch RADPEER benchmark against ./data/er_cohort (writes Markdown report to data/benchmarks/)
python3 scripts/benchmark_cohort.py

# Reset experiment studies from PACS, OHIF, and Reports (also available via the UI 'Reset' button)
curl -X POST http://localhost:8500/api/reset

# Stop all containers (preserves cached MedGemma weights in hf-cache)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
```

---

## Repository Structure

```text
openrad-pacs-lab/
├── start.sh                    # One-command launcher (./start.sh mock | ./start.sh gpu)
├── docker-compose.yml          # Core stack (Orthanc, Postgres, Airflow, Dashboard, Mock AI)
├── docker-compose.gpu.yml      # GPU override (MedGemma-2-E4B-IT 4-bit NF4 + hf-cache)
├── .env.example                # Hugging Face token & MedGemma config template
├── pacs/                       # Orthanc config + OnStableStudy webhook plugin
├── airflow/                    # Apache Airflow container + er_cxr_triage DAG
├── inference/                  # FastAPI service (Mock mode & MedGemma 2 / 1.5 GPU mode)
├── dashboard/                  # Centralized Web App (:8500) — pipeline_ui.html & reports_ui.html
├── modality_sim/               # CLI virtual X-Ray modality (C-ECHO, C-STORE, seed-priors)
├── postgres/                   # Multi-database init schema (orthanc, airflow, openrad_audit)
├── scripts/
│   ├── generate_demo_cohort.py # Zero-dependency synthetic CXR phantom generator
│   ├── import_custom_cohort.py # Generic BYOD importer (.png/.jpg/.dcm + optional CSV)
│   ├── build_er_cohort.py      # ReXGradient-160K cohort sampler example
│   └── benchmark_cohort.py     # Offline RADPEER benchmark runner
└── data/                       # Local git-ignored cohort & benchmark directory
```

## License

Code is released under the [MIT License](LICENSE). Third-party models (`google/medgemma-2-E4B-it`, subject to Google's HAI-DEF terms) and any user-supplied datasets remain subject to their respective licenses.
