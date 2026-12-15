# Small World Rad Lab

I built this because I always found it hard to picture how servers, containers, and imaging machines actually talk to each other when deploying AI in a real radiology department.

Small World Rad Lab is a local sandbox that runs everything in Docker on a single machine: three virtual X-ray rooms, an Orthanc PACS server, Apache Airflow, MedGemma 2 running locally on an 8 GB GPU, an embedded OHIF v3 viewer, and PostgreSQL. You can launch a batch of chest X-rays, watch the silent deployment pipeline run in real time, and compare the AI output against the radiologist report.

![Small World Rad Lab Demo](docs/openrad_demo.gif)

## Screenshots

### Live Pipeline & Telemetry
Watch exams move from X-ray rooms into Orthanc PACS, split between the regular radiologist workflow and the background Airflow AI pipeline, and track per-study inference latency and VRAM usage at the bottom.

![Live Pipeline](docs/screenshot_pipeline.png)

### Validation Tool (OHIF v3 + ACR RADPEER)
Inspect the 16-bit DICOM study and the Series 900 AI bounding-box overlay directly in OHIF v3 alongside the clinical indication, human report, MedGemma shadow report, and ACR RADPEER (1 / 2 / 3) tags.

![Validation Tool](docs/screenshot_validation.png)

### Live Prompt Editor
Open the prompt editor from the MedGemma node to read or tweak both the reporting prompt and the RADPEER grading prompt. Changes apply to the next study without restarting any containers.

![Prompt Editor](docs/screenshot_prompt.png)

### Embedded Orthanc PACS
Browse the real DICOM studies stored in Orthanc, including historical priors and the `SHADOW_AI_READY`, `VALIDATED`, and `RADPEER_*` labels written back by the pipeline.

![Orthanc PACS](docs/screenshot_orthanc.png)

## How a Batch Runs

1. Three virtual X-ray rooms (`XRAY_ROOM_01` to `03`) send 16-bit DICOM studies to Orthanc PACS over `C-STORE`.
2. When a study finishes arriving, Orthanc triggers an Apache Airflow DAG (`er_cxr_triage`), skipping historical priors and AI overlays so it never loops.
3. The exam runs down two tracks in parallel: the regular radiologist workflow loads the reference report, while Airflow downloads and de-identifies the DICOMs, queues them one at a time on the GPU (`gpu_pool = 1`), runs MedGemma 2, and writes the bounding-box overlay back to Orthanc via `STOW-RS`.
4. Once both reports are ready, the pipeline runs an ACR RADPEER (1 / 2 / 3) comparison and saves everything to PostgreSQL so you can inspect it in the Validation Tool.

## Running It Locally

You need Docker (with Compose v2) and Python 3.

### Without a GPU (mock mode)
Works on any laptop, no Hugging Face token required:

```bash
git clone https://github.com/felipe-matsuoka123/Small_World_RadLab.git
cd Small_World_RadLab
./start.sh mock
```

### With an 8 GB NVIDIA GPU (MedGemma 2 via llama.cpp)
Accept the model terms at [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it), put your Hugging Face token in `.env`, and start the stack:

```bash
cp .env.example .env
# Add HF_TOKEN=hf_your_token_here inside .env
./start.sh llama
```

There is also a PyTorch 4-bit NF4 option via `./start.sh gpu`.

Once it is up, open **[http://localhost:8500](http://localhost:8500)**. Everything (Pipeline, Validation Tool, Orthanc, and Airflow) is accessible from there.

## Using Your Own Chest X-Rays

No clinical images are included in the repo (`data/er_cohort/` is git-ignored). See [data/README.md](data/README.md) for the full format, or pick one of these options:

- **Synthetic default:** if `data/er_cohort/` is empty, `./start.sh` generates a small synthetic set automatically.
- **Your own folder** (`.png`, `.jpg`, or `.dcm`, plus an optional CSV of reference reports):
  ```bash
  python3 scripts/import_custom_cohort.py --images /path/to/cxrs --csv /path/to/reports.csv
  ```
- **ReXGradient-160K:** if you have individual access to [ReXGradient-160K](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K), you can build a local sample cohort with:
  ```bash
  python3 scripts/build_er_cohort.py --source /path/to/ReXGradient
  ```

*Attribution: Local tests used data from the ReXGradient-160K Data Repository, sourced from Gradient Health, under its Non-Commercial Data Access and Use Agreement.*

## What Is Running Under the Hood

- `openrad-dashboard` (`:8500`): FastAPI web UI and proxy for the pipeline, validation tool, Orthanc, and Airflow
- `openrad-pacs` (`:4242` / `:8042`): Orthanc DICOM server with DICOMweb, OHIF v3, and the `OnStableStudy` webhook
- `openrad-airflow` (`:8081`, `admin`/`admin`): Apache Airflow running `er_cxr_triage` with a 1-slot GPU pool
- `openrad-llama` & `openrad-inference` (`:8000`): `llama.cpp` CUDA server running `medgemma-2-E4B-it-GGUF:Q4_K_M` behind a FastAPI wrapper
- `openrad-postgres` (`:5433`): PostgreSQL 16 for Orthanc, Airflow, pipeline events, and audit logs

## Note & License

This is an educational and research sandbox, not a medical device. Do not use it for clinical care or diagnosis.

Code is under the [MIT License](LICENSE). Model weights and any datasets you supply remain under their own licenses.
