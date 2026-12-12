# Small World Rad Lab

A local radiology IT and shadow AI orchestration lab running on a single machine with Docker. It wires together virtual X-ray rooms, **Orthanc PACS**, **Apache Airflow**, **MedGemma 2**, **OHIF v3**, and **PostgreSQL** so you can run and inspect a full chest X-ray AI pipeline end to end.

![Small World Rad Lab Pipeline](docs/openrad_demo.gif)

## How the Orchestration Works

When you launch a batch of 1 to 10 studies from `http://localhost:8500`, the pipeline runs through these steps:

1. **DICOM Ingestion (`C-STORE`):** Three virtual X-ray rooms (`XRAY_ROOM_01` to `03`) transmit 16-bit DICOM studies to **Orthanc PACS** (`ORTHANC_PACS`).
2. **Event Trigger & Loop Guard:** Orthanc's `OnStableStudy` hook triggers an **Apache Airflow** DAG (`er_cxr_triage`) once all instances of a study arrive. Historical priors and AI-generated overlay series are skipped so the pipeline never re-triggers itself.
3. **Parallel Execution in Airflow:**
   - **Regular Radiologist Workflow:** Runs alongside the AI track and loads the reference radiologist report for evaluation.
   - **PACS Download & De-identification:** Airflow pulls the raw DICOMs from Orthanc, applies window/level normalization, strips DICOM headers into 8-bit PNGs, and checks PostgreSQL for any prior signed report text for that patient.
   - **Queued Local Inference (`gpu_pool = 1`):** Studies queue through a single-slot Airflow pool so an 8 GB GPU does not run out of memory during a batch. **MedGemma 2 (`E4B`)** runs locally via `llama.cpp` (with a live Thinking ON/OFF switch and an editable system prompt in the UI) to output structured findings, impression, and bounding boxes.
   - **Save Back to PACS (`STOW-RS`):** Airflow renders the bounding boxes into a DICOM Secondary Capture overlay (`Series 900`) and uploads it back to Orthanc via DICOMweb.
4. **RADPEER Evaluation & Review:** Once both reports are available, Airflow runs a text-only ACR RADPEER (`1 / 2 / 3`) comparison between the human and AI reports and writes the audit record to PostgreSQL. Results can be reviewed in the Validation Tool with an embedded **OHIF v3** viewer.

## Services

| Service | Container | Role |
|---|---|---|
| Web UI & Proxy | `openrad-dashboard` | Single entry point on `localhost:8500` (Pipeline, Validation Tool, embedded Orthanc & Airflow) |
| PACS & Viewer | `openrad-pacs` | Orthanc DICOM server (`:4242` DIMSE, `:8042` DICOMweb + OHIF v3) with `OnStableStudy` hook |
| Orchestrator | `openrad-airflow` | Apache Airflow running `er_cxr_triage` and managing the 1-slot `gpu_pool` (`:8081`, `admin`/`admin`) |
| Model Runtime | `openrad-llama` | `llama.cpp` CUDA server hosting `medgemma-2-E4B-it-GGUF:Q4_K_M` |
| Inference API | `openrad-inference` | FastAPI wrapper handling `/analyze_cxr`, `/grade_radpeer`, live prompt edits, and thinking toggle |
| Database | `openrad-postgres` | PostgreSQL 16 storing Orthanc index, Airflow metadata, pipeline events, and audit logs |

## Running Locally

Requires **Docker** (with Compose v2) and **Python 3**.

### CPU Mock Mode (No GPU or Token)
```bash
git clone https://github.com/felipe-matsuoka123/Small_World_RadLab.git
cd Small_World_RadLab
./start.sh mock
```

### Local GPU Mode (`llama.cpp` CUDA, 8 GB VRAM)
Accept the terms for [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it) on Hugging Face, then add your token to `.env`:
```bash
cp .env.example .env
# Set HF_TOKEN=hf_your_token_here in .env
./start.sh llama
```
*(A PyTorch 4-bit NF4 option is also included via `./start.sh gpu`.)*

Open **[http://localhost:8500](http://localhost:8500)** once the containers are up.

## Bringing Your Own Data

No clinical images are stored in this repository (`data/er_cohort/` is git-ignored). See [data/README.md](data/README.md) for details:

- **Default:** `./start.sh` generates a small synthetic chest X-ray set on first launch if `data/er_cohort/` is empty.
- **Custom folder (`.png`, `.jpg`, `.dcm` + optional CSV):**
  ```bash
  python3 scripts/import_custom_cohort.py --images /path/to/cxrs --csv /path/to/reports.csv
  ```
- **ReXGradient-160K example:** If you have individual access to [ReXGradient-160K](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K), you can sample a local cohort with:
  ```bash
  python3 scripts/build_er_cohort.py --source /path/to/ReXGradient
  ```

*Attribution: Local benchmark tests used data from the **ReXGradient-160K Data Repository**, sourced from **Gradient Health**, under its Non-Commercial Data Access and Use Agreement.*

## Disclaimer & License

For educational and research use only. Not a medical device and not intended for clinical diagnosis or patient care. Automated RADPEER scoring is an unvalidated proxy.

Code is released under the [MIT License](LICENSE). Model weights and user-provided datasets remain under their respective licenses.
