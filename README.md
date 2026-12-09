# Uncertainty-Aware Spatial Evidence Integration for Biodiversity-Sensitive Renewable Energy Planning

> **Academic Context:** Developed as an applied research project during the *Global Program on "The AI Economy: Innovation, Skills & Entrepreneurship"* (IEDE) at Tsinghua University. This repository provides a reproducible proof-of-concept pipeline for uncertainty-aware spatial screening in renewable energy planning.

**Release type:** source-code snapshot with unit tests and documentation  
**Research alignment:** IEDE thesis Working Draft v16  
**Status:** limited reproducibility package; not a complete end-to-end reproduction archive

## 1. Purpose

This release preserves the supplied IEDE workflow and preprocessing-repair Python modules, documents their configuration and expected inputs, and provides the existing unit-test suite. It supports inspection and testing of selected workflow functions. It does **not** independently reproduce all empirical results described in earlier project records or establish ecological/model validity.

## 2. Contents

```text
uncertainty-spatial-screening-renewables/
├── README.md
├── requirements.txt
├── config/
│   └── research_config.json
├── src/
│   ├── iede_workflow.py
│   └── iede_data_preprocessing_repair.py
├── tests/
│   └── test_workflow.py
├── docs/
│   ├── Full_Research_Report.pdf
│   └── DATA_DICTIONARY.md
└── reports/
    └── TEST_REPORT.txt
```

## 3. Scope and configuration

The documented operational extent is 97.0–110.0°E and 8.0–23.5°N, intersected with the operational CLV administrative study extent. Thailand is retained as an exploratory source domain for Asian-elephant transfer functions in the code. H3 resolution 7 is a design setting, not proof of a verified canonical grid.

The configured environmental design includes WorldClim v2.1 BIO1–BIO19 at 5 arc-minutes for the 1970–2000 baseline, and two MODIS seasonal windows: 1 July–31 October 2023 (flood) and 1 January–30 April 2024 (dry). These settings do not verify the underlying raster/HDF inputs or QA lineage.

See [`config/research_config.json`](config/research_config.json) for machine-readable settings and [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) for expected input/output fields.

## 4. Installation

Use Python 3.10 or 3.11 in a clean virtual environment. Install dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1

Geospatial dependencies (GeoPandas, Shapely, Rasterio, PROJ/GDAL) may require platform-specific wheels or system libraries. Record the actual Python and package versions used in any reproduction attempt.

## 5. Run unit tests

From the release root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The supplied test suite contains eight unit tests. A passing result confirms only the tested functions and edge cases; it is not an end-to-end pipeline run, independent spatial validation, predictive validation or ecological validation.

## 6. Run selected workflow functions

There is no command-line entry point or complete notebook in this release. The workflow module exposes callable functions; use them in a controlled Python session after preparing the expected input tables and boundary file. Example import:

```python
from pathlib import Path
from iede_workflow import load_source_tables, audit_data, prepare_analysis_tables

DATA_DIR = Path("data")  # provide your own prepared inputs

tables = load_source_tables(DATA_DIR)
audit, details = audit_data(tables, DATA_DIR)
background, occurrences = prepare_analysis_tables(tables)
```

This example is an entry point to selected functions, not a complete reproduction command. Expected filenames and required fields are documented in the Data Dictionary.

## 7. Reproduction status

A full reproduction requires, at minimum, the exact prepared CSV inputs, the province boundary GeoPackage, source metadata and licences, environmental raster/HDF source files and QA layers where relevant, processing configuration, and a traceable run manifest. These are not distributed in this release. The Colab notebook named in the original working README is also not included.

Accordingly, the release does not claim to reproduce final MaxEnt outputs, seasonal clustering results, TreeSHAP attributions, transferability metrics or screening maps. See `README.md` sections above for scope and data requirements.

## 8. Data, privacy and licensing

No research data are bundled. Do not add GBIF, MODIS, WorldClim or administrative data to a public release without checking the applicable terms and attribution requirements. Code released for academic and non-commercial research reproducibility.

## 9. Citation and versioning

Cite this artifact as: **IEDE Source Code Release 1.0.0 (2026-11-23), source-code snapshot aligned to thesis Working Draft v16.** The SHA-256 checksum is provided in `reports/SHA256SUMS.txt` for the final ZIP artifact.

