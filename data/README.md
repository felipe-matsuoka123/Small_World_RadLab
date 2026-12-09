# Local Data Directory (Bring Your Own Data)

`data/er_cohort/` is intentionally **git-ignored** so restricted medical imaging datasets are never redistributed in this repository.

## How to populate `data/er_cohort/`

1. **Instant zero-setup demo (synthetic phantoms):**
   ```bash
   python3 scripts/generate_demo_cohort.py
   ```
   *(Also runs automatically when you launch `./start.sh` if `data/er_cohort/` is empty.)*

2. **Your own de-identified Chest X-Rays (`.png`, `.jpg`, or `.dcm` + optional CSV):**
   ```bash
   python3 scripts/import_custom_cohort.py --images /path/to/your_cxrs --csv /path/to/reports.csv
   ```

3. **Example with ReXGradient-160K** *(requires accepting the ReXGradient-160K Non-Commercial Data Access Agreement on Hugging Face)*:
   ```bash
   python3 scripts/build_er_cohort.py --source /path/to/ReXGradient
   ```
