# Small World Rad Lab

This project was built to make it easier to see how servers, containers, and imaging machines talk to each other when deploying AI in a radiology department.

Small World Rad Lab is a local sandbox that runs in Docker on a single machine. It connects three virtual X-ray rooms, an Orthanc PACS server, Apache Airflow, MedGemma 2 running locally on an 8 GB GPU, an embedded OHIF v3 viewer, and PostgreSQL. You can send a batch of chest X-rays, watch the silent deployment pipeline run in real time, and compare the AI output against the radiologist report.

![Small World Rad Lab Demo](docs/openrad_demo.gif)

## Screenshots

Live pipeline canvas, completed study list, and GPU latency and VRAM chart:

![Live Pipeline](docs/screenshot_pipeline.png)

Validation tool showing the 16-bit study and Series 900 AI overlay in OHIF v3 alongside the clinical indication, human report, MedGemma shadow report, and ACR RADPEER tags:

![Validation Tool](docs/screenshot_validation.png)

Live prompt editor for viewing or editing the reporting and RADPEER grading prompts without restarting containers:

![Prompt Editor](docs/screenshot_prompt.png)

Embedded Orthanc PACS showing stored studies, historical priors, and labels written back by the pipeline:

![Orthanc PACS](docs/screenshot_orthanc.png)

## How a batch runs

1. Three virtual X-ray rooms send 16-bit DICOM studies to Orthanc PACS over C-STORE.
2. Once all images of a study arrive, Orthanc triggers an Apache Airflow DAG (er_cxr_triage), skipping historical priors and AI overlays so it never loops.
3. The exam runs down two tracks in parallel: the regular radiologist workflow loads the reference report, while Airflow downloads and de-identifies the DICOMs, queues them one at a time on the GPU, runs MedGemma 2, and writes the bounding-box overlay back to Orthanc via STOW-RS.
4. Once both reports are ready, the pipeline runs an ACR RADPEER (1 / 2 / 3) comparison and saves everything to PostgreSQL for review in the Validation Tool.

## Running locally

Requires Docker (with Compose v2) and Python 3.

Without a GPU (mock mode, no Hugging Face token needed):

```bash
git clone https://github.com/felipe-matsuoka123/Small_World_RadLab.git
cd Small_World_RadLab
./start.sh mock
```

With an 8 GB NVIDIA GPU (MedGemma 2 via llama.cpp). Accept the model terms at https://huggingface.co/google/medgemma-2-E4B-it, add your Hugging Face token to `.env`, and run:

```bash
cp .env.example .env
# Add HF_TOKEN=hf_your_token_here inside .env
./start.sh llama
```

A PyTorch 4-bit option is also available with `./start.sh gpu`.

Once the containers are up, open http://localhost:8500. Everything (Pipeline, Validation Tool, Orthanc, and Airflow) is accessible from there.

## Using your own chest X-rays

No clinical images are included in this repository. On first launch, `./start.sh` generates a small synthetic set automatically so you can test the pipeline right away.

To load your own folder of images (.png, .jpg, or .dcm) with an optional CSV of reports, or to sample a local ReXGradient-160K cohort if you have individual access, see [data/README.md](data/README.md) or run:

```bash
# Import your own folder of de-identified chest X-rays
python3 scripts/import_custom_cohort.py --images /path/to/cxrs --csv /path/to/reports.csv

# Or build a local sample from ReXGradient-160K
python3 scripts/build_er_cohort.py --source /path/to/ReXGradient
```

Local tests used data from the ReXGradient-160K Data Repository, sourced from Gradient Health, under its Non-Commercial Data Access and Use Agreement.

## Services

- openrad-dashboard (port 8500): web UI and proxy for the pipeline, validation tool, Orthanc, and Airflow
- openrad-pacs (ports 4242 and 8042): Orthanc DICOM server with DICOMweb, OHIF v3, and the OnStableStudy webhook
- openrad-airflow (port 8081, login admin/admin): Apache Airflow running er_cxr_triage with a 1-slot GPU pool
- openrad-llama and openrad-inference (port 8000): llama.cpp CUDA server running medgemma-2-E4B-it-GGUF:Q4_K_M behind a FastAPI wrapper
- openrad-postgres (port 5433): PostgreSQL 16 for Orthanc, Airflow, pipeline events, and audit logs

## Contributors

- [felipe-matsuoka123](https://github.com/felipe-matsuoka123)
- Antigravity (Google DeepMind)

## Note and license

Educational and research sandbox only. Not a medical device and not intended for clinical diagnosis or patient care.

Code is released under the [MIT License](LICENSE). Model weights and any datasets you supply remain under their own licenses.
