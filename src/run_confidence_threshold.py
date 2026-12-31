"""Added after the main study: domain-bootstrap 95% intervals and a threshold check.
Uses the same splits and settings as run_study.py. Thresholds are chosen on validation
domains taken from the adaptation pool, never on the holdout."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from run_study import extract_features, find_data_file, ALL_COLS, HOST_COLS, OUT

def load(f, u, l, bad):
    d = pd.read_csv(find_data_file(f), encoding="utf-8-sig")[[u, l]].dropna().drop_duplicates(u)
    y = (d[l] == bad).astype(int).reset_index(drop=True)
    return extract_features(d[u]), y

Xp, yp = load("PhiUSIIL_Phishing_URL_Dataset.csv", "URL", "label", 0)
Xe, ye = load("dataset_B_05_2020.csv", "url", "status", "phishing")
Xr, yr = load("primary_dataset.csv", "URL", "label", 0)

def split(X, y, size):
    return next(GroupShuffleSplit(n_splits=1, test_size=size, random_state=42).split(X, y, groups=X["domain"]))

ptr, _ = split(Xp, yp, 0.2)
etr, _ = split(Xe, ye, 0.2)
pool, hold = split(Xr, yr, 0.4)

def rf(X, y, cols):
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                  random_state=42).fit(X[cols], y)

def counts(y, pred, groups):
    t = pd.DataFrame({"g": groups, "tp": (y == 1) & pred, "fp": (y == 0) & pred,
                      "fn": (y == 1) & ~pred, "tn": (y == 0) & ~pred})
    return t.groupby("g").sum().to_numpy(float)

def metrics(c):
    tp, fp, fn, tn = c.T
    return np.array([2 * tp / (2 * tp + fp + fn), fp / (fp + tn), fn / (fn + tp)])

rng = np.random.default_rng(42)
rows = []
def compare(name, X, y, a_label, a, b_label, b):
    g = X["domain"].to_numpy()
    ta, tb = counts(y.to_numpy(), a, g), counts(y.to_numpy(), b, g)
    w = rng.multinomial(len(ta), np.ones(len(ta)) / len(ta), size=2000)
    sa, sb = metrics(w @ ta), metrics(w @ tb)
    for i, m in enumerate(["F1", "FPR", "FNR"]):
        for label, v, s in [(a_label, metrics(ta.sum(0))[i], sa[i]), (b_label, metrics(tb.sum(0))[i], sb[i]),
                            ("difference", metrics(tb.sum(0))[i] - metrics(ta.sum(0))[i], sb[i] - sa[i])]:
            lo, hi = np.percentile(s, [2.5, 97.5])
            rows.append({"comparison": name, "model": label, "metric": m, "value": v, "low": lo, "high": hi})

# 1. All features versus hostname only, tested on December 2026
for src, X, y, tr, seen in [("PhiUSIIL", Xp, yp, ptr, set(Xp["domain"])), ("External 2020", Xe, ye, etr, set(Xe["domain"]))]:
    keep = ~Xr["domain"].isin(seen)
    T, ty = Xr[keep], yr[keep]
    preds = [rf(X.iloc[tr], y.iloc[tr], cols).predict_proba(T[cols])[:, 1] >= 0.5 for cols in (ALL_COLS, HOST_COLS)]
    compare(f"{src}: all vs host-only", T, ty, "all 18", preds[0], "host-only", preds[1])

# 2. Pooled versus fresh-only on the untouched holdout
Pool, py = Xr.iloc[pool], yr.iloc[pool]
H, hy = Xr.iloc[hold], yr.iloc[hold]
old, oy = Xp.iloc[ptr], yp.iloc[ptr]
def train(kind, X, y):
    if kind == "Pooled":
        X, y = pd.concat([old, X]), pd.concat([oy, y])
    return rf(X, y, ALL_COLS)
prob = {k: train(k, Pool, py).predict_proba(H[ALL_COLS])[:, 1] for k in ("Pooled", "Fresh only")}
compare("Holdout: pooled vs fresh-only", H, hy, "pooled", prob["Pooled"] >= 0.5, "fresh only", prob["Fresh only"] >= 0.5)

# 3. Threshold check
fit, val = split(Pool, py, 0.25)
thr_rows = []
for kind in ("Pooled", "Fresh only"):
    m = train(kind, Pool.iloc[fit], py.iloc[fit])
    pv = m.predict_proba(Pool.iloc[val][ALL_COLS])[:, 1]
    ph = m.predict_proba(H[ALL_COLS])[:, 1]
    legit = pv[py.iloc[val].to_numpy() == 0]
    for target in (None, 0.10, 0.05, 0.01):
        t = 0.5 if target is None else float(np.nextafter(np.quantile(legit, 1 - target, method="higher"), 2))
        pred = ph >= t
        f1, fpr, fnr = metrics(counts(hy.to_numpy(), pred, H["domain"].to_numpy()).sum(0))
        thr_rows.append({"training": kind, "target_fpr": "default" if target is None else target,
                         "threshold": t, "holdout_fpr": fpr, "holdout_fnr": fnr, "holdout_f1": f1})

pd.DataFrame(rows).to_csv(OUT / "exp6_confidence_intervals.csv", index=False)
pd.DataFrame(thr_rows).to_csv(OUT / "exp7_threshold.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(thr_rows).round(3).to_string(index=False))
