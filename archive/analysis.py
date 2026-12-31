"""Do phishing URL detectors work on URLs collected elsewhere, or later?"""
import glob, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def parts(url):
    u = str(url).lower().strip()
    rest = re.sub(r"^[a-z]+://", "", u)
    host = re.split(r"[/?#]", rest)[0]
    return u, rest, re.sub(r"^www\.", "", host)

def features(urls, host_only):
    rows = []
    for url in urls:
        u, rest, host = parts(url)
        text = host if host_only else u
        row = {"length": len(text), "dots": text.count("."), "hyphens": text.count("-"),
               "digit_share": sum(c.isdigit() for c in text) / max(len(text), 1),
               "is_ip": int(bool(re.fullmatch(r"[\d.]+(:\d+)?", host))),
               "longest_part": max(map(len, host.split(".")))}
        if not host_only:
            row.update(https=int(u.startswith("https://")), www=int("://www." in u),
                       has_path=int("/" in rest.rstrip("/")), slashes=rest.count("/"),
                       query=int("?" in rest), at=int("@" in u))
        rows.append(row)
    return pd.DataFrame(rows)

def split(d):
    return next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                .split(d, groups=d["host"]))

results = []
def report(trained_on, feature_set, model, test, truth, pred, score):
    results.append({"trained_on": trained_on, "features": feature_set, "model": model,
                    "test": test, "n": len(truth),
                    "precision": precision_score(truth, pred, zero_division=0),
                    "recall": recall_score(truth, pred), "f1": f1_score(truth, pred),
                    "auc": roc_auc_score(truth, score)})

# Data
a = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
a = pd.DataFrame({"url": a["URL"], "phish": (a["label"] == 0).astype(int)}).drop_duplicates("url")
b = pd.read_csv("dataset_B_05_2020.csv")
b = pd.DataFrame({"url": b["url"], "phish": (b["status"] == "phishing").astype(int)})
files = sorted(glob.glob("primary_*.csv"))
assert files, "Run collect.py first"
mine = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("url")
for d in (a, b):
    d["host"] = d["url"].map(lambda x: parts(x)[2])
a = a[~a["host"].isin(b["host"])]
a_tr, a_te = split(a)
b_tr, b_te = split(b)
mine = mine[~mine["url"].isin(a["url"]) & ~mine["url"].isin(b["url"])]
print("Primary files:", files)
print(mine["phish"].value_counts())
seen = mine["url"].map(lambda x: parts(x)[2]).isin(set(a["host"]) | set(b["host"]))
print("Share of primary URLs whose hostname is in a secondary set:", round(seen.mean(), 3))

sources = {
    "PhiUSIIL": (a.iloc[a_tr], {"PhiUSIIL": a.iloc[a_te], "External 2020": b, "Primary": mine}),
    "External 2020": (b.iloc[b_tr], {"External 2020": b.iloc[b_te], "PhiUSIIL": a, "Primary": mine}),
}

# One-line rule: anything not shaped like https://www.domain is phishing
for name, d in sources["PhiUSIIL"][1].items():
    u = d["url"].str.lower()
    pred = ~(u.str.startswith("https://www.") & ~u.str[12:].str.rstrip("/").str.contains("/"))
    report("rule", "full URL", "One-line rule", name, d["phish"], pred, pred)

for trained_on, (train, tests) in sources.items():
    for host_only, label in [(False, "full URL"), (True, "hostname only")]:
        X = features(train["url"], host_only)
        models = {
            "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "Random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                    n_jobs=-1, random_state=42),
            "Gradient boosting": HistGradientBoostingClassifier(random_state=42)}
        for model_name, model in models.items():
            print("Training", trained_on, label, model_name)
            model.fit(X, train["phish"])
            for name, d in tests.items():
                p = model.predict_proba(features(d["url"], host_only))[:, 1]
                report(trained_on, label, model_name, name, d["phish"], p >= 0.5, p)
            if trained_on == "PhiUSIIL" and not host_only and model_name == "Random forest":
                sample = a.iloc[a_te].sample(min(5000, len(a_te)), random_state=42)
                Xs = features(sample["url"], False)
                r = permutation_importance(model, Xs, sample["phish"], scoring="roc_auc",
                                           n_repeats=5, random_state=42)
                importance = pd.Series(r.importances_mean, index=Xs.columns).sort_values()

table = pd.DataFrame(results).round(3)
table.to_csv("results.csv", index=False)
print(table.to_string(index=False))
print(importance.round(4))

# Figures
shares = {}
for name, d in [("PhiUSIIL", a), ("External 2020", b), ("Primary", mine)]:
    u = d["url"].str.lower()
    for label, flag in [("legit", 0), ("phish", 1)]:
        s = u[d["phish"] == flag]
        shares[f"{name}\n{label}"] = {"https": s.str.startswith("https://").mean(),
                                     "www": s.str.contains("://www.", regex=False).mean()}
pd.DataFrame(shares).T.plot.bar(rot=0, figsize=(10, 4), ylabel="Share of URLs")
plt.tight_layout()
plt.savefig("url_shortcuts.png", dpi=200)
plt.figure(figsize=(7, 4))
importance.plot.barh(xlabel="Fall in AUC when shuffled")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=200)
