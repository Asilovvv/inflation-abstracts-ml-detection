"""Retrieve publication metadata (year, type, container, publisher) for every DOI in the dataset from Crossref,
with DataCite as a fallback (e.g. arXiv DOIs). Output: doi_metadata.csv."""
import json, time, concurrent.futures as cf, urllib.request, urllib.parse
import pandas as pd
raw = pd.read_json("data/classified_abstracts.json", dtype=str)
dois = sorted({d.strip() for d in raw["DOI"].dropna() if d.strip()})
UA = {"User-Agent": "inflation-abstracts-ml-detection/1.0 (research; https://github.com/Asilovvv/inflation-abstracts-ml-detection)"}
def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(2 * (k + 1))
        except Exception:
            time.sleep(2 * (k + 1))
    return "ERR"
def year_of(m, *keys):
    for k in keys:
        dp = (m.get(k) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]: return int(dp[0][0])
    return None
def one(doi):
    m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    if isinstance(m, dict):
        m = m["message"]
        return dict(doi=doi, source="crossref", year=year_of(m, "published", "issued", "published-print", "published-online", "created"),
                    type=m.get("type"), container=(m.get("container-title") or [""])[0], publisher=m.get("publisher"))
    d = get("https://api.datacite.org/dois/" + urllib.parse.quote(doi))
    if isinstance(d, dict):
        a = d["data"]["attributes"]
        return dict(doi=doi, source="datacite", year=a.get("publicationYear"), type=(a.get("types") or {}).get("resourceTypeGeneral"),
                    container=(a.get("container") or {}).get("title", ""), publisher=a.get("publisher") if isinstance(a.get("publisher"), str) else (a.get("publisher") or {}).get("name"))
    return dict(doi=doi, source="none" if m is None and d is None else "error", year=None, type=None, container=None, publisher=None)
with cf.ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(one, dois))
df = pd.DataFrame(rows); df.to_csv("crossref/doi_metadata.csv", index=False)
print(len(dois), df.source.value_counts().to_dict(), "with year:", df.year.notna().sum())
