# bdhs-u5m-survey-weighted-ml

[![Repository](https://img.shields.io/badge/GitHub-subtlemyst%2Fbdhs--u5m--survey--weighted--ml-blue)](https://github.com/subtlemyst/bdhs-u5m-survey-weighted-ml)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21063454.svg)](https://doi.org/10.5281/zenodo.21063454)

Survey-weighted, temporally validated machine learning pipeline for **under-five mortality (U5M) population risk stratification** using Bangladesh Demographic and Health Survey (DHS) child-records (KR) data.

**Repository:** https://github.com/subtlemyst/bdhs-u5m-survey-weighted-ml  
**Archived release (v1.0.1):** https://doi.org/10.5281/zenodo.21063454

**Temporal split:** BDHS 2014 (train) → BDHS 2017–18 (validation / calibration selection) → BDHS 2022 (locked test).

## Features

- DHS sampling weights (`v005`) and cluster structure (`v021`, `v022`) in fitting and evaluation
- Strict train–validation–test separation across survey waves
- Post-hoc calibration selected on validation only
- Cluster-bootstrap uncertainty, decision curves, SHAP explainability, fairness diagnostics, and CRSS policy layer

## Repository layout

```
src/cmrs_pipeline.py      # Main end-to-end pipeline
scripts/                  # Export, sensitivity, and figure-generation utilities
data/                     # BDHS KR files (not included — see Data access)
outputs/                  # Tables and stats backing the manuscript
paper/                    # LaTeX manuscript, supplement, bibliography, figures
requirements.txt
```

## Requirements

- Python 3.10+ recommended
- Dependencies: `pip install -r requirements.txt`

Pinned versions used in the manuscript runs are listed in `paper/supplementary_material.tex` (Section S1).

## Data access

This repository **does not** include DHS microdata. Request the following Bangladesh KR files from the [DHS Program](https://dhsprogram.com/data/available-datasets.cfm) and place them in `data/`:

| Wave      | File            |
|-----------|-----------------|
| 2014      | `BDKR72FL.DTA`  |
| 2017–18   | `BDKR7RFL.DTA`  |
| 2022      | `BDKR81FL.DTA`  |

Use of these files is subject to DHS data-access terms.

## Quick start

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
mkdir data
# copy BDHS KR .DTA files into data/
python src/cmrs_pipeline.py
```

Outputs are written to `outputs/`. Manuscript figures are expected under `paper/figures/` (regenerate with `scripts/generate_manuscript_figures.py` where applicable).

### Supplementary analyses

| Script | Purpose |
|--------|---------|
| `scripts/export_pairwise_auc_ci.py` | Pairwise cluster-bootstrap ROC-AUC comparisons |
| `scripts/run_sensitivity_battery.py` | Predictor ablation and robustness battery |
| `scripts/compute_crss_tier_ci.py` | CRSS tier uncertainty intervals |
| `scripts/export_review_stats.py` | Manuscript table statistics export |

## Manuscript

LaTeX sources are in `paper/`:

- `manuscript.tex` — main article
- `supplementary_material.tex` — supplementary tables and implementation details
- `cas-refs.bib` — bibliography

Compile on Overleaf or locally: pdfLaTeX → BibTeX → pdfLaTeX ×2 (see `paper/OVERLEAF_README.txt`). **Do not commit compiled PDFs** from `paper/` (they are listed in `.gitignore`).

## Citation

If you use this code, please cite the accompanying manuscript (DOI upon publication) and the Zenodo archive:

```bibtex
@software{bdhs_u5m_survey_weighted_ml,
  title   = {Survey-weighted U5M risk stratification pipeline for Bangladesh DHS},
  author  = {Chowdhury, Md. Rafiul Azam and Khan, Rezaul Mursalin and others},
  year    = {2026},
  version = {v1.0.1},
  url     = {https://github.com/subtlemyst/bdhs-u5m-survey-weighted-ml},
  doi     = {10.5281/zenodo.21063454}
}
```

## License

MIT License — see [LICENSE](LICENSE).

## Ethics

Analysis uses de-identified secondary DHS microdata. Researchers must comply with DHS Program terms of use.
