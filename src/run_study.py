"""
Cross-Era Phishing URL Generalization & Shortcut-Learning Study
Datasets:
  - External 2020: dataset_B_05_2020.csv (11,430 URLs)
  - PhiUSIIL 2024: PhiUSIIL_Phishing_URL_Dataset.csv (235,795 URLs)
  - Primary Dec 2026: primary_dataset.csv (26,152 URLs; OpenPhish + HN API)

Label convention throughout this script:
  y = 1 -> Phishing
  y = 0 -> Legitimate
"""
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent if BASE_DIR.name == "src" else BASE_DIR
DATA_DIR = ROOT / "data" if (ROOT / "data").is_dir() else ROOT

def find_data_file(filename: str) -> Path:
    for cand in (DATA_DIR / filename, ROOT / filename):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find {filename} in {DATA_DIR} or {ROOT}")

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)

# Consistent visual style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})
COLORS = {
    "primary": "#0F4C81",
    "accent": "#C0392B",
    "teal": "#0E7C7B",
    "amber": "#D97706",
    "slate": "#475569",
    "light": "#CBD5E1",
}

SUSPICIOUS_TERMS = re.compile(
    r"(login|signin|sign-in|verify|verification|account|update|secure|security|"
    r"bank|wallet|password|confirm|support|appeal|suspend|unlock|bonus|claim)",
    re.I,
)

FREE_HOSTING = (
    "pages.dev", "vercel.app", "netlify.app", "blogspot.com", "github.io",
    "workers.dev", "weebly.com", "firebaseapp.com", "web.app", "square.site",
    "gitbook.io", "webflow.io", "hashnode.dev", "azurewebsites.net", "zya.me",
)


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_features(urls) -> pd.DataFrame:
    rows = []
    for raw in urls:
        u = str(raw).strip()
        ul = u.lower()
        try:
            p = urlsplit(ul)
            host_full = p.hostname or ""
            path = p.path or ""
            query = p.query or ""
        except ValueError:
            host_full, path, query = "", "", ""
        host = host_full.removeprefix("www.")
        is_ip = int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host)))
        labels = [x for x in host.split(".") if x]
        path_clean = path.strip("/")
        rows.append({
            # Host-only (8)
            "host_len": len(host),
            "host_dots": 0 if is_ip else host.count("."),
            "host_hyphens": host.count("-"),
            "host_digits": sum(c.isdigit() for c in host),
            "host_digit_ratio": sum(c.isdigit() for c in host) / max(len(host), 1),
            "host_entropy": shannon_entropy(host),
            "longest_label": max((len(x) for x in labels), default=0),
            "is_ip": is_ip,
            # Scheme / Prefix (2)
            "is_https": int(ul.startswith("https://")),
            "has_www": int("://www." in ul),
            # Path / Query / Structure (5)
            "has_path": int(bool(path_clean)),
            "path_len": len(path_clean),
            "path_depth": len(path_clean.split("/")) if path_clean else 0,
            "has_query": int(bool(query)),
            "query_len": len(query),
            # Lexical / Obfuscation (3)
            "url_entropy": shannon_entropy(re.sub(r"^https?://(www\.)?", "", ul)),
            "has_at": int("@" in ul),
            "suspicious_kw": len(SUSPICIOUS_TERMS.findall(ul)),
            # Grouping key (not a model feature)
            "domain": host,
        })
    return pd.DataFrame(rows)


HOST_COLS = [
    "host_len", "host_dots", "host_hyphens", "host_digits",
    "host_digit_ratio", "host_entropy", "longest_label", "is_ip",
]
PREFIX_COLS = ["is_https", "has_www"]
PATH_COLS = ["has_path", "path_len", "path_depth", "has_query", "query_len"]
LEX_COLS = ["url_entropy", "has_at", "suspicious_kw"]
ALL_COLS = HOST_COLS + PREFIX_COLS + PATH_COLS + LEX_COLS


def wilson_ci(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, mid - half, mid + half


def eval_metrics(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": len(y_true),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "fpr": fp / max(fp + tn, 1),
        "fnr": fn / max(fn + tp, 1),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def make_models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "DecisionTree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "HistGB": HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42),
    }


def main():
    print("1. Loading and auditing datasets...")
    raw_phi = pd.read_csv(find_data_file("PhiUSIIL_Phishing_URL_Dataset.csv"), encoding="utf-8-sig")[["URL", "label"]]
    raw_ext = pd.read_csv(find_data_file("dataset_B_05_2020.csv"))[["url", "status"]]
    raw_pri = pd.read_csv(find_data_file("primary_dataset.csv"))[["URL", "label"]]

    phi = pd.DataFrame({
        "url": raw_phi["URL"],
        "y": (raw_phi["label"] == 0).astype(int),
    }).dropna().drop_duplicates("url").reset_index(drop=True)

    ext = pd.DataFrame({
        "url": raw_ext["url"],
        "y": (raw_ext["status"] == "phishing").astype(int),
    }).dropna().drop_duplicates("url").reset_index(drop=True)

    pri = pd.DataFrame({
        "url": raw_pri["URL"],
        "y": (raw_pri["label"] == 0).astype(int),
    }).dropna().drop_duplicates("url").reset_index(drop=True)

    print("Extracting 18 URL-only features across all 3 datasets...")
    X_phi = extract_features(phi["url"])
    X_ext = extract_features(ext["url"])
    X_pri = extract_features(pri["url"])

    # Dataset audit summary
    audit = pd.DataFrame([
        {"dataset": "External 2020", "raw_rows": len(raw_ext), "clean_rows": len(ext),
         "phishing": int(ext["y"].sum()), "legit": int((ext["y"] == 0).sum()),
         "phish_pct": round(100 * ext["y"].mean(), 1), "unique_domains": X_ext["domain"].nunique()},
        {"dataset": "PhiUSIIL 2024", "raw_rows": len(raw_phi), "clean_rows": len(phi),
         "phishing": int(phi["y"].sum()), "legit": int((phi["y"] == 0).sum()),
         "phish_pct": round(100 * phi["y"].mean(), 1), "unique_domains": X_phi["domain"].nunique()},
        {"dataset": "Primary Dec 2026", "raw_rows": len(raw_pri), "clean_rows": len(pri),
         "phishing": int(pri["y"].sum()), "legit": int((pri["y"] == 0).sum()),
         "phish_pct": round(100 * pri["y"].mean(), 1), "unique_domains": X_pri["domain"].nunique()},
    ])
    audit.to_csv(OUT / "dataset_audit.csv", index=False)
    print("\n=== DATASET AUDIT ===")
    print(audit.to_string(index=False))

    # Strict domain-disjoint filtering for cross-dataset tests
    ext_domains = set(X_ext["domain"])
    phi_domains = set(X_phi["domain"])
    pri_domains = set(X_pri["domain"])

    print(f"\nDomain overlap: PhiUSIIL∩Ext2020 = {len(phi_domains & ext_domains)}, "
          f"PhiUSIIL∩Primary = {len(phi_domains & pri_domains)}, "
          f"Ext2020∩Primary = {len(ext_domains & pri_domains)}")

    # Split PhiUSIIL and External 2020 by domain
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    phi_tr, phi_te = next(gss.split(X_phi, phi["y"], groups=X_phi["domain"]))
    ext_tr, ext_te = next(gss.split(X_ext, ext["y"], groups=X_ext["domain"]))

    # Domain-disjoint external eval masks
    ext_no_phi = ~X_ext["domain"].isin(phi_domains)
    phi_no_ext = ~X_phi["domain"].isin(ext_domains)
    pri_no_phi = ~X_pri["domain"].isin(phi_domains)
    pri_no_ext = ~X_pri["domain"].isin(ext_domains)

    # ---- Feature mean & direction table across all 3 datasets ----
    dir_rows = []
    for col in ALL_COLS:
        r = {"feature": col}
        for name, X, y in [("Ext2020", X_ext, ext["y"]), ("PhiUSIIL", X_phi, phi["y"]), ("Primary", X_pri, pri["y"])]:
            m0 = X.loc[y == 0, col].mean()
            m1 = X.loc[y == 1, col].mean()
            r[f"{name}_legit"] = round(m0, 3)
            r[f"{name}_phish"] = round(m1, 3)
            r[f"{name}_dir"] = "+" if m1 > m0 + 1e-6 else ("-" if m1 < m0 - 1e-6 else "0")
        r["consistent_all3"] = (r["Ext2020_dir"] == r["PhiUSIIL_dir"] == r["Primary_dir"]) and r["Primary_dir"] != "0"
        dir_rows.append(r)
    dir_df = pd.DataFrame(dir_rows)
    dir_df.to_csv(OUT / "feature_directions.csv", index=False)
    print("\n=== FEATURE DIRECTIONS (phish vs legit) ===")
    print(dir_df.to_string(index=False))

    # ---- HTTPS Wilson CIs across eras ----
    https_rows = []
    for name, X, y in [("External 2020", X_ext, ext["y"]), ("PhiUSIIL 2024", X_phi, phi["y"]), ("Primary Dec 2026", X_pri, pri["y"])]:
        s = X.loc[y == 1, "is_https"]
        p, lo, hi = wilson_ci(int(s.sum()), len(s))
        https_rows.append({"dataset": name, "phishing_n": len(s), "https_count": int(s.sum()),
                           "https_pct": round(100 * p, 2), "ci_low": round(100 * lo, 2), "ci_high": round(100 * hi, 2)})
    https_df = pd.DataFrame(https_rows)
    https_df.to_csv(OUT / "https_trend.csv", index=False)
    print("\n=== PHISHING USING HTTPS (Wilson 95% CI) ===")
    print(https_df.to_string(index=False))

    # ---- Experiment 1: Cross-dataset & feature-set matrix ----
    print("\n2. Running Experiment 1: Cross-dataset generalization matrix...")
    exp1_rows = []

    # One-line shortcut rule: not (https://www. with no path) => phishing
    rule_sets = {
        "External 2020": (X_ext, ext["y"]),
        "PhiUSIIL 2024 (test)": (X_phi.iloc[phi_te], phi["y"].iloc[phi_te]),
        "Primary Dec 2026": (X_pri, pri["y"]),
    }
    for test_name, (Xt, yt) in rule_sets.items():
        pred_prob = (~((Xt["is_https"] == 1) & (Xt["has_www"] == 1) & (Xt["has_path"] == 0))).astype(float).values
        m = eval_metrics(yt.values, pred_prob)
        exp1_rows.append({"trained_on": "Rule", "features": "https+www+no_path", "model": "One-line rule",
                          "tested_on": test_name, **m})

    for train_name, Xtr_all, ytr_all, tr_idx, tests in [
        ("PhiUSIIL 2024", X_phi, phi["y"], phi_tr, [
            ("PhiUSIIL 2024 (test)", X_phi.iloc[phi_te], phi["y"].iloc[phi_te]),
            ("External 2020", X_ext[ext_no_phi], ext["y"][ext_no_phi]),
            ("Primary Dec 2026", X_pri[pri_no_phi], pri["y"][pri_no_phi]),
        ]),
        ("External 2020", X_ext, ext["y"], ext_tr, [
            ("External 2020 (test)", X_ext.iloc[ext_te], ext["y"].iloc[ext_te]),
            ("PhiUSIIL 2024", X_phi[phi_no_ext], phi["y"][phi_no_ext]),
            ("Primary Dec 2026", X_pri[pri_no_ext], pri["y"][pri_no_ext]),
        ]),
    ]:
        for feat_label, cols in [("All 18 URL", ALL_COLS), ("Host-only (8)", HOST_COLS)]:
            for mname, model in make_models().items():
                model.fit(Xtr_all.iloc[tr_idx][cols], ytr_all.iloc[tr_idx])
                for test_name, Xt, yt in tests:
                    prob = model.predict_proba(Xt[cols])[:, 1]
                    m = eval_metrics(yt.values, prob)
                    exp1_rows.append({"trained_on": train_name, "features": feat_label, "model": mname,
                                      "tested_on": test_name, **m})

    exp1_df = pd.DataFrame(exp1_rows)
    exp1_df.to_csv(OUT / "exp1_cross_dataset.csv", index=False)
    print("\n=== EXP 1 SUMMARY (RandomForest) ===")
    print(exp1_df[exp1_df["model"].isin(["RandomForest", "One-line rule"])][
        ["trained_on", "features", "model", "tested_on", "n", "precision", "recall", "f1", "roc_auc", "fpr", "fnr"]
    ].round(3).to_string(index=False))

    # 5-fold GroupKFold stability check on PhiUSIIL (RandomForest)
    cv_rows = []
    for label, cols in [("All 18 URL", ALL_COLS), ("Host-only (8)", HOST_COLS)]:
        rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
        scores = cross_val_score(rf, X_phi[cols], phi["y"], groups=X_phi["domain"], cv=GroupKFold(5), scoring="f1")
        cv_rows.append({"dataset": "PhiUSIIL 2024", "features": label, "cv_f1_mean": scores.mean(), "cv_f1_std": scores.std()})
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUT / "exp1_group_cv.csv", index=False)
    print("\n=== 5-FOLD GROUP CV (PhiUSIIL, RF) ===")
    print(cv_df.round(4).to_string(index=False))

    # ---- Experiment 2: Leave-One-Feature-Out & Group Ablation (PhiUSIIL -> Primary) ----
    print("\n3. Running Experiment 2: Leave-One-Feature-Out & Group Ablation...")
    Xt_pri = X_pri[pri_no_phi]
    yt_pri = pri["y"][pri_no_phi].values

    rf_base = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf_base.fit(X_phi.iloc[phi_tr][ALL_COLS], phi["y"].iloc[phi_tr])
    base_pri = eval_metrics(yt_pri, rf_base.predict_proba(Xt_pri[ALL_COLS])[:, 1])
    base_phi = eval_metrics(phi["y"].iloc[phi_te].values, rf_base.predict_proba(X_phi.iloc[phi_te][ALL_COLS])[:, 1])

    ablation_rows = [{
        "dropped": "NONE (All 18 baseline)",
        "kind": "baseline",
        "phi_f1": base_phi["f1"], "pri_f1": base_pri["f1"],
        "pri_auc": base_pri["roc_auc"], "pri_fpr": base_pri["fpr"], "pri_fnr": base_pri["fnr"],
        "delta_pri_f1": 0.0,
    }]

    # Group drops
    for gname, gcols in [
        ("Drop Path/Query (5)", PATH_COLS),
        ("Drop Prefix/Scheme (2)", PREFIX_COLS),
        ("Drop Lexical (3)", LEX_COLS),
        ("Drop Host-only (8)", HOST_COLS),
        ("Drop Path+Prefix (7)", PATH_COLS + PREFIX_COLS),
    ]:
        keep = [c for c in ALL_COLS if c not in gcols]
        rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
        rf.fit(X_phi.iloc[phi_tr][keep], phi["y"].iloc[phi_tr])
        mp = eval_metrics(yt_pri, rf.predict_proba(Xt_pri[keep])[:, 1])
        mi = eval_metrics(phi["y"].iloc[phi_te].values, rf.predict_proba(X_phi.iloc[phi_te][keep])[:, 1])
        ablation_rows.append({
            "dropped": gname, "kind": "group",
            "phi_f1": mi["f1"], "pri_f1": mp["f1"],
            "pri_auc": mp["roc_auc"], "pri_fpr": mp["fpr"], "pri_fnr": mp["fnr"],
            "delta_pri_f1": mp["f1"] - base_pri["f1"],
        })

    # Individual LOFO drops
    for col in ALL_COLS:
        keep = [c for c in ALL_COLS if c != col]
        rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
        rf.fit(X_phi.iloc[phi_tr][keep], phi["y"].iloc[phi_tr])
        mp = eval_metrics(yt_pri, rf.predict_proba(Xt_pri[keep])[:, 1])
        mi = eval_metrics(phi["y"].iloc[phi_te].values, rf.predict_proba(X_phi.iloc[phi_te][keep])[:, 1])
        ablation_rows.append({
            "dropped": f"-{col}", "kind": "single",
            "phi_f1": mi["f1"], "pri_f1": mp["f1"],
            "pri_auc": mp["roc_auc"], "pri_fpr": mp["fpr"], "pri_fnr": mp["fnr"],
            "delta_pri_f1": mp["f1"] - base_pri["f1"],
        })

    ablation_df = pd.DataFrame(ablation_rows).sort_values(["kind", "delta_pri_f1"], ascending=[True, False])
    ablation_df.to_csv(OUT / "exp2_ablation.csv", index=False)
    print("\n=== EXP 2 TOP ABLATION RESULTS ===")
    print(ablation_df.head(14).round(3).to_string(index=False))

    # ---- Experiment 3: Domain-Disjoint Adaptation Curve on Primary Dec 2026 ----
    print("\n4. Running Experiment 3: Domain-disjoint adaptation curve...")
    pri_gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
    pool_idx, hold_idx = next(pri_gss.split(X_pri, pri["y"], groups=X_pri["domain"]))
    X_pool, y_pool, dom_pool = X_pri.iloc[pool_idx].reset_index(drop=True), pri["y"].iloc[pool_idx].reset_index(drop=True), X_pri["domain"].iloc[pool_idx].reset_index(drop=True)
    X_hold, y_hold = X_pri.iloc[hold_idx].reset_index(drop=True), pri["y"].iloc[hold_idx].reset_index(drop=True)
    hold_urls = pri["url"].iloc[hold_idx].reset_index(drop=True)

    # Sample domains for adaptation fractions
    unique_doms = np.array(sorted(dom_pool.unique()))
    fracs = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
    adapt_rows = []
    # Fixed subsample of PhiUSIIL for fast, fair comparison alongside full PhiUSIIL
    X_phi_tr_all = X_phi.iloc[phi_tr][ALL_COLS]
    y_phi_tr_all = phi["y"].iloc[phi_tr]

    best_adapt_prob = None
    for frac in fracs:
        if frac == 0.0:
            X_tr_comb = X_phi_tr_all
            y_tr_comb = y_phi_tr_all
            n_pri_added = 0
        else:
            n_dom = max(1, int(round(frac * len(unique_doms))))
            chosen_doms = set(RNG.choice(unique_doms, size=n_dom, replace=False))
            mask = dom_pool.isin(chosen_doms)
            n_pri_added = int(mask.sum())
            X_tr_comb = pd.concat([X_phi_tr_all, X_pool.loc[mask, ALL_COLS]], ignore_index=True)
            y_tr_comb = pd.concat([y_phi_tr_all, y_pool.loc[mask]], ignore_index=True)

        for mname, model in [
            ("RandomForest", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)),
            ("HistGB", HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42)),
        ]:
            model.fit(X_tr_comb, y_tr_comb)
            prob = model.predict_proba(X_hold[ALL_COLS])[:, 1]
            m = eval_metrics(y_hold.values, prob)
            adapt_rows.append({"strategy": "PhiUSIIL + Fresh Primary", "model": mname,
                               "primary_frac": frac, "n_primary_added": n_pri_added, **m})
            if frac == 1.0 and mname == "RandomForest":
                best_adapt_prob = prob

    # Fresh Primary ONLY baseline (using 100% of pool)
    for mname, model in [
        ("RandomForest", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)),
        ("HistGB", HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42)),
    ]:
        model.fit(X_pool[ALL_COLS], y_pool)
        prob = model.predict_proba(X_hold[ALL_COLS])[:, 1]
        m = eval_metrics(y_hold.values, prob)
        adapt_rows.append({"strategy": "Fresh Primary only", "model": mname,
                           "primary_frac": 1.0, "n_primary_added": len(X_pool), **m})

    adapt_df = pd.DataFrame(adapt_rows)
    adapt_df.to_csv(OUT / "exp3_adaptation.csv", index=False)
    print("\n=== EXP 3 ADAPTATION CURVE (RandomForest) ===")
    print(adapt_df[adapt_df["model"] == "RandomForest"][
        ["strategy", "primary_frac", "n_primary_added", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "fnr"]
    ].round(3).to_string(index=False))

    # ---- Experiment 4: Base-Rate Adjusted Precision & Failure-Mode Analysis ----
    print("\n5. Running Experiment 4: Base-rate realism & failure-mode analysis...")
    # Compare 0% adaptation (PhiUSIIL-only) vs 100% adaptation on untouched holdout
    rf0 = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf0.fit(X_phi_tr_all, y_phi_tr_all)
    prob0 = rf0.predict_proba(X_hold[ALL_COLS])[:, 1]
    m0 = eval_metrics(y_hold.values, prob0)
    m1 = eval_metrics(y_hold.values, best_adapt_prob)

    br_rows = []
    for label, m in [("PhiUSIIL-only (0% fresh)", m0), ("Adapted (PhiUSIIL + pool)", m1)]:
        tpr, fpr = m["recall"], m["fpr"]
        for prev in [0.001, 0.01, 0.05, float(y_hold.mean())]:
            adj_prec = (tpr * prev) / max(tpr * prev + fpr * (1 - prev), 1e-12)
            fa_per_catch = (fpr * (1 - prev)) / max(tpr * prev, 1e-12)
            br_rows.append({
                "model": label, "phishing_prevalence_pct": round(100 * prev, 2),
                "tpr": round(tpr, 3), "fpr": round(fpr, 3),
                "adjusted_precision": round(adj_prec, 4),
                "false_alarms_per_true_catch": round(fa_per_catch, 2),
            })
    br_df = pd.DataFrame(br_rows)
    br_df.to_csv(OUT / "exp4_base_rate.csv", index=False)
    print("\n=== BASE-RATE ADJUSTED PRECISION (Untouched Primary Holdout) ===")
    print(br_df.to_string(index=False))

    # Failure-mode breakdown of Adapted RandomForest on untouched holdout
    hold_pred = (best_adapt_prob >= 0.5).astype(int)
    hold_err = pd.DataFrame({
        "url": hold_urls, "domain": X_hold["domain"],
        "y_true": y_hold.values, "y_pred": hold_pred, "prob": best_adapt_prob,
        "is_https": X_hold["is_https"], "has_path": X_hold["has_path"],
        "host_hyphens": X_hold["host_hyphens"],
    })
    hold_err["is_free_host"] = hold_err["domain"].apply(lambda d: int(any(d == fh or d.endswith("." + fh) for fh in FREE_HOSTING)))
    fn_df = hold_err[(hold_err["y_true"] == 1) & (hold_err["y_pred"] == 0)]
    tp_df = hold_err[(hold_err["y_true"] == 1) & (hold_err["y_pred"] == 1)]
    fp_df = hold_err[(hold_err["y_true"] == 0) & (hold_err["y_pred"] == 1)]

    fm_summary = pd.DataFrame([
        {"group": "True Positives (Caught Phish)", "n": len(tp_df),
         "https_pct": round(100 * tp_df["is_https"].mean(), 1),
         "has_path_pct": round(100 * tp_df["has_path"].mean(), 1),
         "free_host_pct": round(100 * tp_df["is_free_host"].mean(), 1),
         "avg_hyphens": round(tp_df["host_hyphens"].mean(), 2)},
        {"group": "False Negatives (Missed Phish)", "n": len(fn_df),
         "https_pct": round(100 * fn_df["is_https"].mean(), 1),
         "has_path_pct": round(100 * fn_df["has_path"].mean(), 1),
         "free_host_pct": round(100 * fn_df["is_free_host"].mean(), 1),
         "avg_hyphens": round(fn_df["host_hyphens"].mean(), 2)},
        {"group": "False Positives (False Alarms)", "n": len(fp_df),
         "https_pct": round(100 * fp_df["is_https"].mean(), 1),
         "has_path_pct": round(100 * fp_df["has_path"].mean(), 1),
         "free_host_pct": round(100 * fp_df["is_free_host"].mean(), 1),
         "avg_hyphens": round(fp_df["host_hyphens"].mean(), 2)},
    ])
    fm_summary.to_csv(OUT / "exp4_failure_modes.csv", index=False)
    print("\n=== FAILURE-MODE BREAKDOWN (Adapted RF on Holdout) ===")
    print(fm_summary.to_string(index=False))

    print("\nTop 10 domains in Missed Phishing (FN):")
    print(fn_df["domain"].value_counts().head(10).to_string())
    print("\nTop 10 domains in False Alarms (FP):")
    print(fp_df["domain"].value_counts().head(10).to_string())

    # ---- Generating Publication-Grade Figures ----
    print("\n6. Saving figures...")

    # Fig 1: Shortcut shift across 3 eras
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    plot_feats = [
        ("is_https", "Uses HTTPS (share)"),
        ("has_www", "Has 'www.' Prefix (share)"),
        ("has_path", "Has URL Path (share)"),
        ("host_hyphens", "Hyphens in Hostname (mean)"),
    ]
    for ax, (col, title) in zip(axes.flat, plot_feats):
        data = pd.DataFrame({
            "External\n2020": [X_ext.loc[ext["y"] == 0, col].mean(), X_ext.loc[ext["y"] == 1, col].mean()],
            "PhiUSIIL\n2024": [X_phi.loc[phi["y"] == 0, col].mean(), X_phi.loc[phi["y"] == 1, col].mean()],
            "Primary\nDec 2026": [X_pri.loc[pri["y"] == 0, col].mean(), X_pri.loc[pri["y"] == 1, col].mean()],
        }, index=["Legitimate", "Phishing"]).T
        data.plot.bar(ax=ax, rot=0, color=[COLORS["teal"], COLORS["accent"]], width=0.7, edgecolor="none")
        ax.set_title(title)
        ax.legend(frameon=False, loc="best")
    fig.suptitle("URL Feature Distributions Shift Sharply Across Datasets (2020 → 2024 → 2026)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG / "fig1_dataset_shift.png", dpi=260, bbox_inches="tight")
    plt.close()

    # Fig 2: Cross-dataset F1 & FPR comparison (RandomForest)
    rf_exp1 = exp1_df[exp1_df["model"] == "RandomForest"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, train_src, title in [
        (axes[0], "PhiUSIIL 2024", "Trained on PhiUSIIL 2024"),
        (axes[1], "External 2020", "Trained on External 2020"),
    ]:
        sub = rf_exp1[rf_exp1["trained_on"] == train_src]
        piv = sub.pivot(index="tested_on", columns="features", values="f1")
        piv.plot.bar(ax=ax, rot=10, color=[COLORS["primary"], COLORS["amber"]], width=0.68)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.set_ylabel("F1-Score (Phishing)")
        ax.set_xlabel("")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax.legend(frameon=False, loc="lower left")
    fig.suptitle("Experiment 1: In-Dataset vs. Cross-Dataset Generalization (Random Forest)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / "fig2_cross_dataset_f1.png", dpi=260, bbox_inches="tight")
    plt.close()

    # Fig 3: Group Ablation impact on Primary F1 & FPR
    grp = ablation_df[ablation_df["kind"].isin(["baseline", "group"])].copy()
    grp = grp.sort_values("pri_f1", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    bar_colors = [COLORS["accent"] if "NONE" in d else COLORS["primary"] for d in grp["dropped"]]
    axes[0].barh(grp["dropped"], grp["pri_f1"], color=bar_colors)
    axes[0].set_xlim(0, 1.02)
    axes[0].set_xlabel("F1-Score on Primary Dec 2026")
    axes[0].set_title("Primary F1 After Dropping Feature Group")
    for i, v in enumerate(grp["pri_f1"]):
        axes[0].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=8.5)

    axes[1].barh(grp["dropped"], grp["pri_fpr"] * 100, color=bar_colors)
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("False Positive Rate on Legitimate Links (%)")
    axes[1].set_title("False Alarms After Dropping Feature Group")
    for i, v in enumerate(grp["pri_fpr"] * 100):
        axes[1].text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=8.5)

    fig.suptitle("Experiment 2: Removing Feature Groups Does Not Restore Transfer", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / "fig3_ablation.png", dpi=260, bbox_inches="tight")
    plt.close()

    # Fig 4: Adaptation curve (Domain-disjoint)
    ad_rf = adapt_df[(adapt_df["model"] == "RandomForest") & (adapt_df["strategy"] == "PhiUSIIL + Fresh Primary")].sort_values("primary_frac")
    ad_gb = adapt_df[(adapt_df["model"] == "HistGB") & (adapt_df["strategy"] == "PhiUSIIL + Fresh Primary")].sort_values("primary_frac")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x_pct = ad_rf["primary_frac"] * 100
    axes[0].plot(x_pct, ad_rf["f1"], "o-", color=COLORS["primary"], lw=2.2, label="Random Forest")
    axes[0].plot(x_pct, ad_gb["f1"], "s--", color=COLORS["teal"], lw=2.0, label="HistGradientBoosting")
    axes[0].set_xlabel("Fresh Primary Domains Added to Training (%)")
    axes[0].set_ylabel("F1-Score (Untouched Primary Holdout)")
    axes[0].set_title("F1 with Domain-Disjoint Adaptation")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].legend(frameon=False)

    axes[1].plot(x_pct, ad_rf["fpr"] * 100, "o-", color=COLORS["accent"], lw=2.2, label="False Positive Rate (RF)")
    axes[1].plot(x_pct, ad_rf["fnr"] * 100, "s--", color=COLORS["amber"], lw=2.0, label="False Negative Rate (RF)")
    axes[1].set_xlabel("Fresh Primary Domains Added to Training (%)")
    axes[1].set_ylabel("Error Rate (%)")
    fresh = adapt_df[(adapt_df["model"] == "RandomForest") & (adapt_df["strategy"] != "PhiUSIIL + Fresh Primary")].iloc[-1]
    axes[0].axhline(fresh["f1"], ls=":", color="black", label="Fresh only (RF)")
    axes[1].axhline(fresh["fpr"] * 100, ls=":", color="black", label="Fresh only: false positives")
    axes[1].set_title("Error Rates as Fresh Data Is Added")
    axes[1].set_ylim(0, 100)
    axes[1].legend(frameon=False)

    fig.suptitle("Experiment 3: Pooling Old and Fresh Data Versus Fresh Data Only", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / "fig4_adaptation_curve.png", dpi=260, bbox_inches="tight")
    plt.close()

    # Fig 5: HTTPS in phishing URLs (2020 -> 2024 -> 2026)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    err_lo = https_df["https_pct"] - https_df["ci_low"]
    err_hi = https_df["ci_high"] - https_df["https_pct"]
    bars = ax.bar(https_df["dataset"], https_df["https_pct"], yerr=[err_lo, err_hi], capsize=6,
                  color=[COLORS["slate"], COLORS["primary"], COLORS["accent"]], width=0.58)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Phishing URLs Using HTTPS (%)")
    ax.set_title("HTTPS Usage Among Phishing URLs Across Eras (Wilson 95% CI)")
    for b, v in zip(bars, https_df["https_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(FIG / "fig5_https_trend.png", dpi=260, bbox_inches="tight")
    plt.close()

    # Fig 6: Precision-Recall Curve + Failure Modes
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    p0, r0, _ = precision_recall_curve(y_hold.values, prob0)
    p1, r1, _ = precision_recall_curve(y_hold.values, best_adapt_prob)
    axes[0].plot(r0, p0, lw=2.0, color=COLORS["accent"], label=f"PhiUSIIL-only (AP={m0['pr_auc']:.3f})")
    axes[0].plot(r1, p1, lw=2.2, color=COLORS["teal"], label=f"Adapted RF (AP={m1['pr_auc']:.3f})")
    axes[0].set_xlabel("Recall (Phishing Caught)")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve (Untouched Primary Holdout)")
    axes[0].legend(frameon=False, loc="lower left")

    fm_plot = fm_summary.set_index("group")[["https_pct", "has_path_pct", "free_host_pct"]]
    fm_plot.columns = ["Uses HTTPS", "Has Path", "Free Hosting"]
    fm_plot.index = ["Caught Phish\n(TP)", "Missed Phish\n(FN)", "False Alarms\n(FP)"]
    fm_plot.plot.bar(ax=axes[1], rot=0, color=[COLORS["primary"], COLORS["teal"], COLORS["amber"]], width=0.72)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Share of Group (%)")
    axes[1].set_title("Failure-Mode Characteristics (Adapted RF)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.suptitle("Experiment 4: Precision-Recall Trade-off & What Slips Past the Model", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / "fig6_pr_and_failure_modes.png", dpi=260, bbox_inches="tight")
    plt.close()

    print("\nAll results and 6 figures saved to results/ and results/figures/!")


if __name__ == "__main__":
    main()
