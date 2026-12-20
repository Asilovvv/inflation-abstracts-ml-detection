"""Two checks on the tuned ensemble, same splits and seeds as experiments.py.
(1) Recall-oriented operating point for literature screening: the threshold is the highest one whose out-of-fold
    recall on the training part is at least 95%; we report test recall, precision, the share of abstracts flagged
    and the work saved over sampling (WSS@95 = (TN + FN) / N - 0.05).
(2) Objective consistency: member hyperparameters tuned for accuracy instead of ML-class F1 (threshold still by accuracy).
Output: results_screening.json"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_predict, GridSearchCV
from sklearn.pipeline import make_pipeline, make_union
from sklearn.linear_model import LogisticRegression
import experiments as E

class ScreenStack(E.TunedStack):
    def fit(self, X, y):
        y = np.asarray(y); self.fitted_, oof = [], []
        for kind, est in self.members:
            f = clone(est).fit(self._col(X, kind), y)
            best = f.best_estimator_ if hasattr(f, "best_estimator_") else f
            oof.append(cross_val_predict(clone(best), self._col(X, kind), y, cv=E.CV, method="predict_proba")[:, 1])
            self.fitted_.append((kind, f))
        p = np.mean(oof, axis=0); grid = np.linspace(0.2, 0.8, 61)
        self.threshold_ = float(grid[np.argmax([((p >= t).astype(int) == y).mean() for t in grid])])
        fine = np.linspace(0.01, 0.8, 159)
        rec = np.array([(p[y == 1] >= t).mean() for t in fine])
        self.t95_ = float(fine[rec >= 0.95].max())
        self.classes_ = np.array([0, 1]); return self

def members(scoring):
    G = lambda est, grid: GridSearchCV(est, grid, cv=E.CV, scoring=scoring, n_jobs=-1)
    return [("text", G(make_pipeline(make_union(E.word_tfidf(), E.char_tfidf()), LogisticRegression(class_weight="balanced", max_iter=3000)), {"logisticregression__C": E.Cs})),
            ("text", G(E.NBSVM(), {"C": E.Cs})), ("idx", G(E.EmbLR("allenai-specter"), {"C": E.Cs})), ("idx", G(E.EmbLR("all-mpnet-base-v2"), {"C": E.Cs}))]

def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    n = len(y)
    return dict(error=(fp + fn) / n, recall=tp / (tp + fn), precision=tp / max(tp + fp, 1), flagged=(tp + fp) / n, wss95=(tn + fn) / n - 0.05, fn=fn)

out_path = Path(__file__).resolve().parent / "results" / "results_screening.json"
out = json.load(open(out_path)) if out_path.exists() else {}
protocol = sys.argv[1]; seeds = range(10)
data = E.raw if protocol == "A" else E.raw.drop_duplicates(subset="Abstract", keep="first")
rows = []
for seed in seeds:
    tr, te = train_test_split(data, test_size=0.25, stratify=data["Label"], random_state=seed)
    if protocol in ("A", "B750"):
        tr, _ = train_test_split(tr, train_size=750, stratify=tr["Label"], random_state=seed)
    Xtr, Xte = E.inputs("pair", tr), E.inputs("pair", te); ytr, yte = tr["Label"].values, te["Label"].values
    r = {"seed": seed}
    for tag, scoring in [("f1", "f1"), ("acc", "accuracy")]:
        m = ScreenStack(members(scoring)).fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
        r[f"{tag}_acc_threshold"] = metrics(yte, (p >= m.threshold_).astype(int)); r[f"{tag}_thr"] = m.threshold_
        if tag == "f1":
            r["f1_recall95"] = metrics(yte, (p >= m.t95_).astype(int)); r["t95"] = m.t95_
    rows.append(r)
    print(protocol, seed, {k: (round(v["error"], 4) if isinstance(v, dict) else v) for k, v in r.items()}, flush=True)
def agg(key):
    d = pd.DataFrame([r[key] for r in rows]); return {c: [float(d[c].mean()), float(d[c].std(ddof=1) / np.sqrt(len(d)))] for c in d.columns}
out[protocol] = dict(per_seed=rows, f1_tuned=agg("f1_acc_threshold"), acc_tuned=agg("acc_acc_threshold"), recall95=agg("f1_recall95"),
                     thresholds=dict(acc=[r["f1_thr"] for r in rows], recall95=[r["t95"] for r in rows]))
json.dump(out, open(out_path, "w"), indent=1)
print(json.dumps({k: out[protocol][k] for k in ("f1_tuned", "acc_tuned", "recall95")}, indent=1))
