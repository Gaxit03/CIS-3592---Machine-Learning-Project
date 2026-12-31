"""Collect the primary dataset: current phishing URLs and legitimate homepage links.
Never open the phishing URLs; only their text is stored."""
import re
from urllib.request import Request, urlopen
import pandas as pd

def get(url):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urlopen(req, timeout=15).read().decode("utf-8", "ignore")

SITES = """wikipedia.org bbc.com github.com python.org nus.edu.sg gov.lk sjp.ac.lk mozilla.org
apache.org nasa.gov who.int un.org nature.com reuters.com cnn.com theguardian.com nytimes.com
stackoverflow.com w3.org mit.edu stanford.edu ox.ac.uk cam.ac.uk ubuntu.com debian.org
microsoft.com apple.com ibm.com oracle.com adobe.com cloudflare.com npmjs.com pypi.org
dailymirror.lk dialog.lk slt.lk""".split()

phish = get("https://openphish.com/feed.txt").split()
legit = []
for site in SITES:
    try:
        links = re.findall(r'href="(https?://[^"]+)"', get("https://" + site))
        pages = [u for u in dict.fromkeys(links)
                 if not re.search(r"\.(css|js|png|jpe?g|svg|ico|woff2?|webmanifest)(\?|$)", u)]
        legit += pages[:30]
    except Exception as error:
        print("skipped", site, error)

data = pd.DataFrame({"url": phish + legit, "phish": [1] * len(phish) + [0] * len(legit)})
data = data.drop_duplicates("url")
data["collected"] = pd.Timestamp.now()
name = f"primary_{pd.Timestamp.now():%Y%m%d_%H%M}.csv"
data.to_csv(name, index=False)
print(name)
print(data["phish"].value_counts())
