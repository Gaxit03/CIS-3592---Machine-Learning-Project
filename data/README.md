# Datasets

All datasets are aligned to a single binary target convention inside `src/run_study.py`: **`y = 1` (phishing)** and **`y = 0` (legitimate)**.

| File | Role | Raw Shape | Clean Rows | Phishing (`y = 1`) | Source |
| :--- | :--- | :---: | ---: | ---: | :--- |
| `primary_dataset.csv` | Primary (Dec 2026) | `26,152 × 2` | `26,152` | `14,666` (56.1%) | OpenPhish GitHub history + Hacker News Algolia API |
| `dataset_B_05_2020.csv` | Secondary (2020) | `11,430 × 89` | `11,429` | `5,714` (50.0%) | Hannousse & Yahiouche (2021), Mendeley Data V3 (`doi:10.17632/c2gw7fy2j4.3`) |
| `PhiUSIIL_Phishing_URL_Dataset.csv` | Secondary (2024) | `235,795 × 56` | `235,370` | `100,520` (42.7%) | UCI ML Repository ID 967 (omitted from git due to 54 MB file size) |

## Raw Label Coding
- **`primary_dataset.csv`** and **`PhiUSIIL_Phishing_URL_Dataset.csv`**: raw `label = 0` is phishing, `label = 1` is legitimate (`run_study.py` flips both via `y = (raw["label"] == 0).astype(int)`).
- **`dataset_B_05_2020.csv`**: `status == "phishing"` maps to `y = 1`.

## Downloading PhiUSIIL 2024
Download `PhiUSIIL_Phishing_URL_Dataset.csv` from the [UCI Machine Learning Repository (ID 967)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) and place it inside `data/` (or alongside `run_study.py` if running from the repo root).
