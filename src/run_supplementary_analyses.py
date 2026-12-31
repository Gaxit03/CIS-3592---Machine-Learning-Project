"""
Supplementary Reproducibility Analyses (added after initial study run)

Reproduces the three post-core analyses referenced in the final report:
  1. results/feature_importances.csv      (Table 5.4: in-dataset RF Gini/MDI importances)
  2. results/exp3_weighted_stability.csv  (Table 5.6: 3-seed sample-weighted retraining)
  3. results/exp5_fresh_to_ext2020.csv    (Reverse-transfer check: Fresh Primary -> unseen Ext 2020)

Usage (from repository root):
    python src/run_supplementary_analyses.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

import run_study as rs

OUT = rs.OUT


def run_feature_importances(X_phi, y_phi, X_pri, y_pri):
    rf_phi = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf_phi.fit(X_phi[rs.ALL_COLS], y_phi)

    rf_pri = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf_pri.fit(X_pri[rs.ALL_COLS], y_pri)

    df = pd.DataFrame({
        "feature": rs.ALL_COLS,
        "phiusiil_rf_gini": rf_phi.feature_importances_,
        "primary_rf_gini": rf_pri.feature_importances_,
    }).sort_values("phiusiil_rf_gini", ascending=False)
    df.to_csv(OUT / "feature_importances.csv", index=False)
    print("\n=== FEATURE IMPORTANCES (Built-in RF Gini/MDI) ===")
    print(df.round(4).to_string(index=False))


def run_weighted_stability(X_phi, y_phi, X_pri, y_pri, seeds=(42, 101, 202)):
    # Old-weight settings: None = naive sample-count pool (~92% old / 8% new)
    configs = [
        ("Naive pool (~92% old / 8% new)", None),
        ("Weighted 50% old / 50% new", 0.50),
        ("Weighted 20% old / 80% new", 0.20),
        ("Weighted 10% old / 90% new", 0.10),
        ("Fresh Primary only (0% old)", 0.00),
    ]
    rows = []
    for seed in seeds:
        gss_phi = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        phi_tr, _ = next(gss_phi.split(X_phi, y_phi, groups=X_phi["domain"]))
        Xp_tr, yp_tr = X_phi.iloc[phi_tr][rs.ALL_COLS], y_phi.iloc[phi_tr]

        gss_pri = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
        pool_idx, hold_idx = next(gss_pri.split(X_pri, y_pri, groups=X_pri["domain"]))
        X_pool, y_pool = X_pri.iloc[pool_idx][rs.ALL_COLS], y_pri.iloc[pool_idx]
        X_hold, y_hold = X_pri.iloc[hold_idx][rs.ALL_COLS], y_pri.iloc[hold_idx]

        n_old, n_new = len(Xp_tr), len(X_pool)
        for label, old_w in configs:
            rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed)
            if old_w == 0.0:
                rf.fit(X_pool, y_pool)
            else:
                X_tr = pd.concat([Xp_tr, X_pool], ignore_index=True)
                y_tr = pd.concat([yp_tr, y_pool], ignore_index=True)
                if old_w is None:
                    sw = None
                else:
                    sw = np.concatenate([
                        np.full(n_old, old_w / n_old),
                        np.full(n_new, (1.0 - old_w) / n_new),
                    ]) * (n_old + n_new)
                rf.fit(X_tr, y_tr, sample_weight=sw)
            prob = rf.predict_proba(X_hold)[:, 1]
            m = rs.eval_metrics(y_hold.values, prob)
            rows.append({"strategy": label, "seed": seed, **m})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp3_weighted_stability.csv", index=False)
    print("\n=== EXP 3B: 3-SEED WEIGHTED RETRAINING SUMMARY ===")
    summary = df.groupby("strategy")[["f1", "roc_auc", "pr_auc", "fpr", "fnr"]].agg(["mean", "std"])
    print(summary.round(4).to_string())


def run_reverse_transfer(X_pri, y_pri, X_ext, y_ext):
    pri_domains = set(X_pri["domain"])
    ext_disjoint = ~X_ext["domain"].isin(pri_domains)
    Xe, ye = X_ext[ext_disjoint], y_ext[ext_disjoint]

    gss_pri = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
    pool_idx, hold_idx = next(gss_pri.split(X_pri, y_pri, groups=X_pri["domain"]))
    X_pool, y_pool = X_pri.iloc[pool_idx], y_pri.iloc[pool_idx]
    X_hold, y_hold = X_pri.iloc[hold_idx], y_pri.iloc[hold_idx]

    rows = []
    for feat_label, cols in [("All 18 URL", rs.ALL_COLS), ("Host-only (8)", rs.HOST_COLS)]:
        rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
        rf.fit(X_pool[cols], y_pool)
        for test_label, Xt, yt in [
            ("Primary 40% holdout", X_hold, y_hold),
            ("External 2020 (disjoint)", Xe, ye),
        ]:
            prob = rf.predict_proba(Xt[cols])[:, 1]
            m = rs.eval_metrics(yt.values, prob)
            rows.append({"trained_on": "Fresh Primary (60% pool)", "features": feat_label, "tested_on": test_label, **m})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp5_fresh_to_ext2020.csv", index=False)
    print("\n=== EXP 5: REVERSE TRANSFER (FRESH PRIMARY -> EXT 2020) ===")
    print(df[["features", "tested_on", "n", "precision", "recall", "f1", "roc_auc", "fpr", "fnr"]].round(3).to_string(index=False))


def main():
    raw_phi = pd.read_csv(rs.find_data_file("PhiUSIIL_Phishing_URL_Dataset.csv"), encoding="utf-8-sig")[["URL", "label"]]
    raw_ext = pd.read_csv(rs.find_data_file("dataset_B_05_2020.csv"))[["url", "status"]]
    raw_pri = pd.read_csv(rs.find_data_file("primary_dataset.csv"))[["URL", "label"]]

    phi = pd.DataFrame({"url": raw_phi["URL"], "y": (raw_phi["label"] == 0).astype(int)}).dropna().drop_duplicates("url").reset_index(drop=True)
    ext = pd.DataFrame({"url": raw_ext["url"], "y": (raw_ext["status"] == "phishing").astype(int)}).dropna().drop_duplicates("url").reset_index(drop=True)
    pri = pd.DataFrame({"url": raw_pri["URL"], "y": (raw_pri["label"] == 0).astype(int)}).dropna().drop_duplicates("url").reset_index(drop=True)

    X_phi = rs.extract_features(phi["url"])
    X_ext = rs.extract_features(ext["url"])
    X_pri = rs.extract_features(pri["url"])

    run_feature_importances(X_phi, phi["y"], X_pri, pri["y"])
    run_weighted_stability(X_phi, phi["y"], X_pri, pri["y"])
    run_reverse_transfer(X_pri, pri["y"], X_ext, ext["y"])


if __name__ == "__main__":
    main()
