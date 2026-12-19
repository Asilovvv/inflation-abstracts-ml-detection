"""Statistics for the revision: paired comparisons of the tuned ensemble with every other model, per protocol.
- Wilcoxon signed-rank test (as in the first version), with the number of tied seeds;
- Nadeau & Bengio (2003) corrected resampled t-test, which accounts for the overlap of training sets across seeds;
- 95% bootstrap CI of the mean error difference, resampling test abstracts within each seed (needs saved predictions).
Usage: python stats_revision.py   (reads results_*.json and predictions_*.json next to this script)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REF = "Tuned ensemble (+ MPNet, CV threshold)"


def nadeau_bengio(d, n_train, n_test):
    d = np.asarray(d, float); J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("nan"), 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def bootstrap_ci(pa, pb, B=5000, seed=0):
    """pa, pb: {seed: dict(y, pred)} for two models on identical test sets. Resample test abstracts within each seed."""
    rng = np.random.default_rng(seed); diffs = np.zeros(B)
    for s in pa:
        y = np.asarray(pa[s]["y"]); ea = (np.asarray(pa[s]["pred"]) != y).astype(float); eb = (np.asarray(pb[s]["pred"]) != y).astype(float)
        assert pa[s]["idx"] == pb[s]["idx"]
        idx = rng.integers(0, len(y), size=(B, len(y)))
        diffs += (eb[idx].mean(1) - ea[idx].mean(1))
    diffs /= len(pa)
    return np.percentile(diffs, [2.5, 97.5]).tolist()


def compare(tag):
    res = json.load(open(HERE / "results" / f"results_{tag}.json"))
    try:
        preds = json.load(open(HERE / "results" / f"predictions_{tag}.json"))
    except FileNotFoundError:
        preds = {}
    ref = res[REF]; out = {}
    for name, r in res.items():
        if name == REF or len(r["per_seed_error"]) != len(ref["per_seed_error"]):
            continue
        d = np.array(r["per_seed_error"]) - np.array(ref["per_seed_error"])   # > 0: the ensemble is better
        ties = int((np.abs(d) < 1e-9).sum())
        try:
            w = float(stats.wilcoxon(d).pvalue) if ties < len(d) else 1.0
        except ValueError:
            w = float("nan")
        t, p_nb = nadeau_bengio(d, r["n_train"], r["n_test"])
        row = dict(diff_pp=round(100 * d.mean(), 2), wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=ties,
                   wilcoxon_p=round(w, 4), nb_t=round(t, 2), nb_p=round(p_nb, 4))
        if REF in preds and name in preds:
            lo, hi = bootstrap_ci(preds[REF], preds[name])
            row["boot_ci_pp"] = [round(100 * lo, 2), round(100 * hi, 2)]
        out[name] = row
    return out


if __name__ == "__main__":
    tags = sys.argv[1:] or ["A", "B", "B750", "A_fresh", "B_fresh"]
    allres = {}
    for tag in tags:
        if not (HERE / "results" / f"results_{tag}.json").exists():
            continue
        allres[tag] = compare(tag)
        print(f"\n== {tag}: {REF} vs others (diff > 0: ensemble better)")
        for k, v in sorted(allres[tag].items(), key=lambda kv: kv[1]["diff_pp"]):
            print(f"  {k:48s} {v}")
    json.dump(allres, open(HERE / "results" / "stats_revision.json", "w"), indent=1)
