# Small World RadLab (OpenRad ER)

**See how hospital radiology IT and clinical AI actually work together — running 100% locally on your own workstation.**

![OpenRad ER Pipeline Highlights](docs/openrad_demo.gif)

---

## The Vision

Most medical AI projects stop at a notebook: upload an image, print a prediction.

Real clinical radiology does not work that way. In a hospital, exams leave an X-ray room as standardized DICOM studies, arrive at a **PACS server**, are read by radiologists inside a **clinical viewer**, and any new AI model must first be evaluated safely in **Shadow Mode** — running quietly in the background without disrupting care or sending patient data to the cloud.

**Small World RadLab** shrinks that entire hospital ecosystem onto a single computer so radiologists, residents, students, and engineers can **watch, test, and understand** every piece of the journey — from image acquisition to automated peer review.

---

## What You Can Explore

- **Watch a Live Hospital Pipeline:** Send 1–10 exams from virtual ER X-ray rooms into a real **Orthanc PACS**, follow the parallel **Regular Radiologist Workflow** alongside an **Apache Airflow** silent AI pipeline, and see AI overlays saved back to PACS in real time.
- **Run Clinical AI Locally (`MedGemma 2`):** Powered by **MedGemma 2 (`E4B`)** running completely offline on a single 8 GB consumer GPU — with a live **Thinking ON/OFF** toggle and a **live prompt editor** right inside the pipeline so you can experiment with reporting and grading instructions without restarting anything.
- **Review in a Real Clinical Viewer (OHIF v3):** Open every evaluated exam inside an embedded **OHIF v3** DICOM viewer alongside the human radiologist report, the shadow AI report, and **ACR RADPEER (`1 / 2 / 3`)** agreement, missed, and overcalled tags.
- **Bring Your Own Data — Zero Cloud Uploads:** Nothing ever leaves your machine. Out of the box it runs on generated synthetic chest X-rays, or you can drop in your own de-identified folder of studies to evaluate how local AI performs on your data.

> **Educational & Research Use Only:** Small World RadLab is an educational radiology-IT simulation and research workbench. It is **not** a medical device and must **not** be used for clinical diagnosis, triage, or patient care. Automated ACR RADPEER scoring is an unvalidated educational proxy.

---

## Quick Start (60 Seconds)

You only need **Docker** and **Python 3**.

### 1. Try on Any Laptop (No GPU or Token Required)
```bash
git clone https://github.com/felipe-matsuoka123/Small_World_RadLab.git
cd Small_World_RadLab
./start.sh mock
```
Open **[http://localhost:8500](http://localhost:8500)**, choose the number of images, and click **Run**.

### 2. Run Real Local MedGemma 2 on an 8 GB NVIDIA GPU (Recommended)
Accept the model terms at [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it), add your Hugging Face token to `.env`, and launch the fast `llama.cpp` CUDA backend:
```bash
cp .env.example .env
# Add HF_TOKEN=hf_your_token_here to .env
./start.sh llama
```
*(A PyTorch 4-bit NF4 backend is also available via `./start.sh gpu`.)*

---

## Try It on Your Own Data

No restricted clinical images are bundled in this repository. You can test the lab in three ways (see [data/README.md](data/README.md) for full details):

1. **Instant Synthetic Demo (Default):** `./start.sh` automatically generates a small synthetic chest X-ray set (including a prior + follow-up pair) on first run.
2. **Your Own De-Identified Folder (`.png`, `.jpg`, or `.dcm` + optional CSV):**
   ```bash
   python3 scripts/import_custom_cohort.py \
     --images /path/to/your_deidentified_cxrs \
     --csv /path/to/reference_reports.csv
   ```
3. **Example Benchmark with ReXGradient-160K:** To reproduce our local multi-view evaluation on [ReXGradient-160K](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K), request dataset access individually and build your local cohort with:
   ```bash
   python3 scripts/build_er_cohort.py --source /path/to/your/ReXGradient
   ```

*Attribution: Local benchmark examples reference data from the **ReXGradient-160K Data Repository**, sourced from **Gradient Health**, under its Non-Commercial Data Access and Use Agreement.*

---

<details>
<summary><b>Technical Architecture &amp; Useful Commands</b></summary>

### Services (`pacs-net`)
| Component | Container | Purpose / Access |
|---|---|---|
| **Web App (Pipeline, Validation Tool, Embedded PACS & Airflow)** | `openrad-dashboard` | `http://localhost:8500` |
| **Virtual X-Ray Rooms 1–3** | `openrad-dashboard` / `openrad-xray-sim` | `XRAY_ROOM_01..03` (`DIMSE C-STORE` → `:4242`) |
| **PACS Server + OHIF v3** | `openrad-pacs` (Orthanc) | `ORTHANC_PACS` (`:4242` DIMSE, `:8042` DICOMweb & OHIF) |
| **Workflow Orchestrator** | `openrad-airflow` (Apache Airflow) | `er_cxr_triage` DAG + `gpu_pool (slots=1)` (`:8081`, `admin`/`admin`) |
| **Inference Engine** | `openrad-llama` + `openrad-inference` | `llama.cpp` CUDA (`medgemma-2-E4B-it-GGUF:Q4_K_M`) + FastAPI (`:8000`) |
| **Database** | `openrad-postgres` (PostgreSQL 16) | `orthanc`, `airflow`, and `openrad_audit` (`:5433`) |

### Helpful Commands
```bash
# Re-record a 1080p highlight video & GIF directly from your running stack
uv run --with playwright python3 scripts/record_demo.py --images 3 --gif

# Run an offline batch RADPEER benchmark against ./data/er_cohort
python3 scripts/benchmark_cohort.py

# Stop containers (preserves downloaded model weights in Docker volumes)
docker compose -f docker-compose.yml -f docker-compose.llamacpp.yml down
```

</details>

---

## License

Code is released under the [MIT License](LICENSE). Third-party models (`google/medgemma-2-E4B-it`, subject to Google's HAI-DEF terms) and any user-supplied datasets remain subject to their respective licenses.
