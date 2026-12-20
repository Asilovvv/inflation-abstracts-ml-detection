"""RQ1 with real publication years (Crossref/DataCite) and the publisher chi-square with documented grouping."""
import pandas as pd, numpy as np, json
from scipy import stats
import statsmodels.api as sm
raw = pd.read_json("data/classified_abstracts.json", dtype=str)
raw["Label"] = raw["Label"].astype(int)
df = raw.drop_duplicates(subset="Abstract", keep="first").copy()
md = pd.read_csv("crossref/doi_metadata.csv")
df["doi"] = df["DOI"].str.strip()
df = df.merge(md[["doi", "year", "type", "publisher", "source"]], on="doi", how="left")
out = {"n_unique": len(df), "with_year": int(df.year.notna().sum())}
y = df.dropna(subset=["year"]).copy(); y["year"] = y.year.astype(int)
out["year_min"], out["year_max"] = int(y.year.min()), int(y.year.max())
out["year_median"] = float(y.year.median())
bins = [0, 2000, 2010, 2015, 2018, 2020, 2022, 2024, 2100]
labels = ["≤2000", "2001–2010", "2011–2015", "2016–2018", "2019–2020", "2021–2022", "2023–2024", "2025–"]
y["period"] = pd.cut(y.year, bins=bins, labels=labels)
tab = y.groupby("period", observed=False).Label.agg(["size", "sum"]); tab["share"] = tab["sum"] / tab["size"]
out["by_period"] = {str(k): dict(n=int(r["size"]), ml=int(r["sum"]), share=round(float(r["share"]), 3)) for k, r in tab.iterrows()}
by_year = y.groupby("year").Label.agg(["size", "sum"])
out["by_year"] = {int(k): [int(a), int(b)] for k, (a, b) in by_year.iterrows()}
# logistic regression of ML label on publication year
X = sm.add_constant(y.year - 2015); fit = sm.Logit(y.Label, X).fit(disp=0)
out["logit_or_per_year"] = float(np.exp(fit.params.iloc[1])); out["logit_ci"] = [float(v) for v in np.exp(fit.conf_int().iloc[1])]
out["logit_p"] = float(fit.pvalues.iloc[1])
# first year with an ML paper
out["first_ml_year"] = int(y[y.Label == 1].year.min())
out["ml_since_2019_share"] = float((y[y.Label == 1].year >= 2019).mean())
out["all_since_2019_share"] = float((y.year >= 2019).mean())
# publisher chi-square: DOI prefix, prefixes with < 15 abstracts pooled into "other"
df["prefix"] = df["doi"].str.split("/").str[0]
cnt = df.prefix.value_counts()
for thr in [20]:
    g = df.prefix.where(df.prefix.map(cnt) >= thr, "other").fillna("missing")
    ct = pd.crosstab(g, df.Label)
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    out["chi2"] = dict(threshold=thr, groups=int(ct.shape[0]), chi2=float(chi2), dof=int(dof), p=float(p), min_expected=float(exp.min()),
                       cells_lt5=int((exp < 5).sum()), cramers_v=float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))),
                       table={k: [int(a), int(b)] for k, (a, b) in ct.iterrows()})
# the original, ungrouped test for comparison
ct0 = pd.crosstab(df.prefix.fillna("missing"), df.Label); c0 = stats.chi2_contingency(ct0)
out["chi2_ungrouped"] = dict(groups=int(ct0.shape[0]), chi2=float(c0[0]), dof=int(c0[2]), cells_lt5=int((c0[3] < 5).sum()), share_lt5=float((c0[3] < 5).mean()))
json.dump(out, open("crossref/rq1_years.json", "w"), indent=1, ensure_ascii=False)
y[["DOI", "year", "Label"]].to_csv("crossref/years_by_abstract.csv", index=False)
print(json.dumps({k: v for k, v in out.items() if k not in ("by_year",)}, indent=1, ensure_ascii=False))
