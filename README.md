# Why High-Accuracy Phishing URL Detectors Fail on New Attacks

**A Cross-Dataset Evaluation of Shortcut Learning, Feature Shift, and Retraining Strategies Using 2020, 2024, and December 2026 URL Data**

*CIS3592 Machine Learning Research Project — University of Sri Jayewardenepura*  
*Author: A.G. Sanduwara (FC223013) | December 2026*

---

## Key Findings

Across **272,951 clean URLs** spanning three eras (External 2020, PhiUSIIL 2024, and a self-collected Primary December 2026 dataset), four model families, and strictly domain-disjoint splits:

| Finding | Key Evidence |
| :--- | :--- |
| **Shortcut Collapse (H1)** | Every legitimate URL in PhiUSIIL 2024 follows `https://www.<domain>` with no path. A one-line heuristic reaches **F1 = 0.995** in-dataset, while an 18-feature Random Forest collapses from **F1 = 0.996 (AUC 0.998)** to **F1 = 0.720 (AUC 0.470, 98.8% FPR)** on Dec 2026 data (HistGB drops to **AUC = 0.274**). |
| **Hostname-Only Transfer** | Stripping path, query, scheme, and prefix shortcuts to retain **8 hostname-only features** gives models trained on 2020 and 2024 the same Dec 2026 RF F1 and AUC to three decimals (a large gain for 2024, a modest one for 2020) (**F1 = 0.856, AUC = 0.896**). In an exploratory 4-model check on External 2020 Host-only features, Logistic Regression leads at **F1 = 0.864 (AUC = 0.915, FPR = 18.4%)**. |
| **Historical Interference (H3)** | Pooling PhiUSIIL (~188k rows) with 15,747 fresh URLs leaves **FPR stuck at 43.9%**. Across 3 random domain-disjoint seeds, even **50/50 sample weighting** yields **18.5% ± 3.5% FPR**, whereas dropping PhiUSIIL cuts FPR to **7.1% ± 0.6%** (**F1 = 0.935 ± 0.007**; single-seed **F1 = 0.941, FPR = 6.5%**) on same-source Dec 2026 holdout data. *Note: when evaluated in reverse on unseen External 2020 domains, the Fresh Primary-only model flagged **64.6%** of legitimate URLs, showing replacement helps on new data from the same sources rather than guaranteeing universal cross-source transfer.* |
| **HTTPS Erosion (H2)** | Phishing URLs using HTTPS rose monotonically with non-overlapping 95% Wilson CIs: **33.32%** (2020) → **48.63%** (2024) → **59.70%** (2026). **100% (101/101)** of missed phishing links in the adapted holdout used HTTPS. |

---

## Repository Structure

```text
├── README.md                                  # Project overview & key findings
├── requirements.txt                           # Python dependencies
├── data/
│   ├── primary_dataset.csv                    # 26,152 URLs (Primary Dec 2026)
│   ├── dataset_B_05_2020.csv                  # 11,430 URLs (External 2020)
│   └── README.md                              # Dataset notes & PhiUSIIL UCI download link
├── src/
│   ├── run_study.py                           # Core deterministic ML pipeline (auto-resolves data/ & results/)
│   ├── run_confidence_threshold.py            # Confidence intervals & threshold check (Tables 5.9, 5.10)
│   └── run_supplementary_analyses.py          # Added post-run: Tables 5.4, 5.6 & reverse-transfer check (writes exp5_fresh_to_ext2020.csv)
├── notebooks/
│   ├── analysis.ipynb                         # Data collection & merging notebook
│   └── phishing_generalization_study.ipynb    # Interactive notebook displaying tables & charts
├── results/
│   ├── *.csv                                  # 13 exported experiment & audit tables
│   └── figures/
│       ├── fig1_dataset_shift.png
│       ├── fig2_cross_dataset_f1.png
│       ├── fig3_ablation.png
│       ├── fig4_adaptation_curve.png
│       ├── fig5_https_trend.png
│       └── fig6_pr_and_failure_modes.png
├── report/
│   └── Phishing_Generalization_Final_Report.docx   # Final research report
└── archive/
    ├── collect.py                             # Earlier 36-website HTML link scraper (saves url, phish, collected)
    ├── collect_hn_api.py                      # Companion OpenPhish + HN Algolia API collector (saves URL, label, source, collected_at)
    ├── analysis.py                            # Earlier single-dataset prototype
    ├── primary_20261231_1218.csv              # Earlier 964-row snapshot
    └── from_analysis_ipynb/                   # Earlier prototype notebook plots
```

---

## Reproducing the Study

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `PhiUSIIL_Phishing_URL_Dataset.csv` (UCI ML Repository ID 967 — see [`data/README.md`](data/README.md)) and place it alongside `primary_dataset.csv` and `dataset_B_05_2020.csv` in your working directory.
3. Run the full pipeline:
   ```bash
   python src/run_study.py
   ```

---

## References

1. Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website) [Dataset].* UCI Machine Learning Repository (ID 967). https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset | https://doi.org/10.1016/j.cose.2023.103545
2. Petchetti, S. C. (2026). *Beyond 99.9% accuracy: feature engineering and dataset artefacts in phishing URL detection.* Royal Society Open Science. https://doi.org/10.1098/rsos.260829
3. OpenPhish Community Feed (2026). *Public Phishing Feed Repository.* https://github.com/openphish/public_feed
4. Hacker News Algolia Search API (2026). *Search by Date Endpoint.* https://hn.algolia.com/api/v1/search_by_date
5. Hannousse, A., & Yahiouche, S. (2021). *Web page phishing detection [Dataset].* Mendeley Data, V3. https://doi.org/10.17632/c2gw7fy2j4.3
6. Sanduwara, A. G. (2026). *CIS-3592 Machine Learning Project, Codebase and Results [GitHub Repository].* https://github.com/Gaxit03/CIS-3592---Machine-Learning-Project
