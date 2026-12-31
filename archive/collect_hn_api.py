# pip install requests pandas
import requests, pandas as pd
from datetime import datetime, timezone

now = datetime.now(timezone.utc).isoformat()

r = requests.get("https://openphish.com/feed.txt", timeout=30)
r.raise_for_status()
rows = [(u.strip(), 0, "openphish") for u in r.text.splitlines() if u.strip()]

before = None
for _ in range(3):
    params = {"tags": "story", "hitsPerPage": 1000}
    if before:
        params["numericFilters"] = f"created_at_i<{before}"
    r = requests.get("https://hn.algolia.com/api/v1/search_by_date",
                     params=params, timeout=30)
    r.raise_for_status()
    hits = r.json()["hits"]
    if not hits:
        break
    rows += [(h["url"], 1, "hackernews") for h in hits if h.get("url")]
    before = hits[-1]["created_at_i"]

df = pd.DataFrame(rows, columns=["URL", "label", "source"]).drop_duplicates("URL")
df["collected_at"] = now
df.to_csv("primary_urls.csv", index=False)
print(df.label.value_counts())