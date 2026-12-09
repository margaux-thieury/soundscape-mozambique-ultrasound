# Beyond the audible: ultrasonic soundscapes in Maputo National Park

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18959834.svg)](https://zenodo.org/records/18959834?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6ImI4MjliMTEzLWY1ZTAtNDM5OC1iZmJkLTNmMWE0MjBhYTkzOCIsImRhdGEiOnt9LCJyYW5kb20iOiJkM2YyY2FmOTQ1ZGQyYmZlZDlmNGQyYjJlZmNjNmI0MyJ9.8qUppOvSjg1oxeIEoNw1aQBdMrT2NNrBJN8VuNbnGV5C0L1iYIWDQd04-bHImScmvyE0dzNXlUFzDy6meW_wkA)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)

This repository contains the scripts required to reproduce the ecoacoustic analyses and Figures 2B, 3, 4 and 5 presented in:

> **Beyond the audible: an information-theoretic framework reveals the ecological value of ultrasonic soundscapes.**
>
> Thieury M., Sèbe F., Rouch J., Sabbagh B., Grimault N., Emonet R., Mathevon N., Fonseca P. — Submitted to *Ecological Informatics*.

## Data availability

The data required to reproduce the analyses are available in two repositories:

- **Zenodo:** [https://doi.org/10.5281/zenodo.18959834](https://zenodo.org/records/18959834?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6ImI4MjliMTEzLWY1ZTAtNDM5OC1iZmJkLTNmMWE0MjBhYTkzOCIsImRhdGEiOnt9LCJyYW5kb20iOiJkM2YyY2FmOTQ1ZGQyYmZlZDlmNGQyYjJlZmNjNmI0MyJ9.8qUppOvSjg1oxeIEoNw1aQBdMrT2NNrBJN8VuNbnGV5C0L1iYIWDQd04-bHImScmvyE0dzNXlUFzDy6meW_wkA) — acoustic features (`features_256_v2.zip`), classification outputs (`results_prediction_RF_V2.zip`), figures, taxon presence data (`presence_rate_acoustic_data.xlsx`) and selected audio samples.
- **Recherche Data Gouv:** DOI **[TO BE ADDED]** — complete raw audio recordings (approximately 750 GB, lossless FLAC).

The audio subset on Zenodo contains one minute of recording every two hours for one day per campaign and habitat (five campaigns and five habitats). It is intended for listening and testing, not for regenerating the complete feature dataset.

**All main analyses and figures can be reproduced from the intermediate data on Zenodo, without downloading the complete raw recordings.**

## Repository structure

```text
.
├── scripts/
│   ├── 01_extract_spectral_features.py   # Acoustic feature extraction
│   ├── 02_model_selection_svm_rf.py       # SVM / Random Forest comparison
│   ├── 03_classification_rf.py           # Random Forest classification
│   ├── 04_make_figures_3_4_5.py           # Results and Figures 3–5
│   └── 05_make_figure_2B_radar.py         # Figure 2B: radar plots
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation and quick start

Python 3.9 or later is required. Install the dependencies in your Python environment:

```bash
pip install -r requirements.txt
```
Scripts can be run from the repository root using Python, or opened in Spyder and executed after checking the paths in the `EDIT HERE` block at the top of each script. Relative paths are resolved from the repository root.

| To reproduce | Download from Zenodo | Run (in `scripts/`) |
|---|---|---|
| Figure 2B | `presence_rate_acoustic_data.xlsx` | `05_make_figure_2B_radar.py` |
| Figures 3–5 directly | `results_prediction_RF_V2.zip` | `04_make_figures_3_4_5.py` |
| Classification and Figures 3–5 | `features_256_v2.zip` | `03_classification_rf.py`, then `04_make_figures_3_4_5.py` |
| Model selection | `features_256_v2.zip` | `02_model_selection_svm_rf.py` |

Extract the downloaded archives into `data/` and place the Excel file directly in `data/`. The expected data layout is described in `data/README.md`.

## Pipeline

The pipeline is organized into two components: taxon presence analysis (Figure 2B) and acoustic classification (Figures 3–5). All scripts listed below are located in `scripts/`.

### A — Figure 2B: Radar plots of dominant taxa presence

- **Script:** `05_make_figure_2B_radar.py`
- **Input (Zenodo):** `data/presence_rate_acoustic_data.xlsx`
- **Output:** `data/figures_RF_V2/Figure2B_radar/` (10 PNG files)
- **Description:** Generates radar plots of taxon presence rates across five habitats, five campaigns and day/night periods. Presence rate is the proportion of annotated one-minute recordings containing vocalizations of the taxon: birds, insects and amphibians in the audible band; bats and insects in the ultrasonic band. Months are positioned according to the calendar, and aggregated values are checked against the raw annotations.

This script is independent of the acoustic classification workflow. For the ultrasonic band at the pond (Lagoon), the recordings from 11 March and 5 July 2023 are used instead of 17 March and 1 July 2023, respectively.

### B — Acoustic classification workflow

#### B.1 — Acoustic feature extraction

- **Script:** `01_extract_spectral_features.py`
- **Input:** Complete raw audio recordings (75 site-days, WAV format).
- **Output (also provided on Zenodo):** `data/features_256_v2/` (75 CSV files and `_metadata/frequency_bin_map_v2.csv`).
- **Description:** Extracts 256 log-transformed spectral features from mono recordings sampled at 96 kHz, using a 100-ms Hann STFT with 50% overlap and no padding. Time-averaged spectral magnitudes are grouped into 128 audible frequency groups (150–18,000 Hz) and 128 ultrasonic groups (18,000–35,850 Hz), then transformed using `ln(x + 1e-10)`. Day/night is determined from local sunrise and sunset (Africa/Maputo). Recordings shorter than 50 s are excluded; incomplete recording days are retained without padding or simulation.

For this step only, download the complete audio dataset from Recherche Data Gouv and convert the FLAC files to WAV while preserving their original bit depth and file names. For example, for 16-bit recordings:

```bash
ffmpeg -i in.flac -c:a pcm_s16le out.wav
```

Use `pcm_s24le` for 24-bit recordings. The expected audio directory structure is:

```text
<campaign folder>/<logger>_segments/YYYYMMDD_HHMMSS.wav
```

Logger identifiers are 6, 9, 10, 11 and 12.

#### B.2 — Model selection: SVM vs Random Forest

- **Script:** `02_model_selection_svm_rf.py`
- **Input (Zenodo):** `data/features_256_v2/`
- **Output:** `optimization_grid_selection.csv` and `optimization_outer_scores.csv`.
- **Description:** Compares Support Vector Machines (SVM) and Random Forest models using 64, 128 and 256 spectral bins and nested cross-validation, with one recording-day rank held out at a time.

This step evaluates model and feature-resolution choices. It is not required to run the final classification, which uses a fixed Random Forest configuration.

#### B.3 — Random Forest classification

- **Script:** `03_classification_rf.py`
- **Input (Zenodo):** `data/features_256_v2/`
- **Output (also provided on Zenodo):** `data/results_prediction_RF_V2/` (four summary CSV files and 522 prediction tables containing class probabilities).
- **Description:** Performs classification across three spectral representations (audible, ultrasonic and full spectrum), seven prediction tasks (58 settings in total) and three held-out day ranks. The fixed Random Forest uses 300 trees, `max_features='sqrt'`, balanced class weights and random seed 24; it does not use fold-specific winners from B.2.

The three recording days of each site are ranked 0, 1 and 2, and each rank is held out in turn. Ecological classes combine campaign, habitat and day/night period (50 classes).

#### B.4 — Classification results and figure generation

- **Script:** `04_make_figures_3_4_5.py`
- **Input (Zenodo):** Four summary CSV files in `data/results_prediction_RF_V2/`.
- **Output:** `data/figures_RF_V2/` (seven PNG figures and `Figure3_Wilcoxon_Holm_12_tests.csv`).
- **Description:** Generates Figures 3, 4 and 5 from the classification summary tables and performs the Holm-corrected Wilcoxon tests.

This step can be run directly using the classification outputs provided on Zenodo, without re-running model selection or classification.

## Reproducibility notes

- Campaign labels: `MAY2022`, `DECEMBRE2022`, `MARCH2023`, `JULY2023`, `OCTOBER2023`.
- Habitat labels: `Forest`, `Lake`, `Lagoon` (displayed as **Pond**), `Savannah`, `Wetgrassland`.
- Random seed: 24. Results may differ slightly across scikit-learn versions; use `environment_versions.txt` to reproduce the original environment.
- Prediction tables are saved as `.csv.gz` by default. Set `COMPRESS_PREDICTIONS = False` in `03_classification_rf.py` to save uncompressed CSV files.
- Runtime and memory requirements: not yet documented.

## Citation

Please cite the article and the Zenodo dataset (see `CITATION.cff`).

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). Zenodo data are released under CC BY 4.0; see the Recherche Data Gouv record for the license applicable to the raw recordings.

## Contact

**Margaux Thieury** — [thieury-m@hotmail.fr](mailto:thieury-m@hotmail.fr) — [ORCID](https://orcid.org/0009-0005-8964-3815)

