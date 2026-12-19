"""Experiments for the paper.

Protocol A (comparable with Kumar, Cohen & Cohen, 2026): raw 1,138 abstracts, 10 seeds, stratified 25% test
(285 abstracts), 750 training abstracts sampled (stratified) from the remaining 853.
Protocol B (clean): 13 duplicate abstracts removed (1,125 rows), 10 seeds, stratified 25% test, train on the rest.

Every hyperparameter is chosen by 5-fold cross-validation on the training part only (scoring: F1 of the ML
class). The test part of each seed is used once, for the final score.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import make_pipeline, make_union, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent  # data, embeddings and results live next to this script
raw = pd.read_json(HERE / "data" / "classified_abstracts.json", dtype=str)
raw["Label"] = raw["Label"].astype(int)
EMB = {k: np.load(HERE / "embeddings" / f"emb_{k}.npy") for k in ["allenai-specter", "all-mpnet-base-v2"]}


def word_tfidf(min_df=2):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, stop_words="english", sublinear_tf=True)


def char_tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


class NBSVM(BaseEstimator, ClassifierMixin):
    """NB-weighted logistic regression on binary n-gram features (Wang & Manning, 2012)."""
    def __init__(self, C=1.0, alpha=1.0):
        self.C, self.alpha = C, alpha

    def fit(self, X, y):
        self.vec_ = CountVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english", binary=True)
        F = self.vec_.fit_transform(X)
        y = np.asarray(y)
        p = self.alpha + F[y == 1].sum(0)
        q = self.alpha + F[y == 0].sum(0)
        self.r_ = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
        self.clf_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000)
        self.clf_.fit(F.multiply(self.r_).tocsr(), y)
        self.classes_ = self.clf_.classes_
        return self

    def _t(self, X):
        return self.vec_.transform(X).multiply(self.r_).tocsr()

    def predict(self, X): return self.clf_.predict(self._t(X))
    def predict_proba(self, X): return self.clf_.predict_proba(self._t(X))
    def decision_function(self, X): return self.clf_.decision_function(self._t(X))


class EmbLR(BaseEstimator, ClassifierMixin):
    """Logistic regression on precomputed sentence embeddings; X holds row indices into the embedding matrix."""
    def __init__(self, emb="allenai-specter", C=1.0):
        self.emb, self.C = emb, C

    def fit(self, X, y):
        self.clf_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)
        self.clf_.fit(EMB[self.emb][np.asarray(X)], y)
        self.classes_ = self.clf_.classes_
        return self

    def predict(self, X): return self.clf_.predict(EMB[self.emb][np.asarray(X)])
    def predict_proba(self, X): return self.clf_.predict_proba(EMB[self.emb][np.asarray(X)])
    def decision_function(self, X): return self.clf_.decision_function(EMB[self.emb][np.asarray(X)])


class Stack(BaseEstimator, ClassifierMixin):
    """Soft-voting ensemble: mean of the probabilities of its members. Members get (text, row index) pairs."""
    def __init__(self, members=None):
        self.members = members

    def fit(self, X, y):
        self.fitted_ = []
        for kind, est in self.members:
            self.fitted_.append((kind, clone(est).fit(self._col(X, kind), y)))
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _col(X, kind):
        return [t for t, _ in X] if kind == "text" else [i for _, i in X]

    def predict_proba(self, X):
        p = np.mean([e.predict_proba(self._col(X, k))[:, 1] for k, e in self.fitted_], axis=0)
        return np.c_[1 - p, p]

    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
    def decision_function(self, X): return self.predict_proba(X)[:, 1] - 0.5


class TunedStack(Stack):
    """Soft-voting ensemble whose decision threshold is chosen on out-of-fold training predictions
    (maximising accuracy). Member hyperparameters come from their own inner grid search on the training part."""
    def fit(self, X, y):
        from sklearn.model_selection import cross_val_predict
        y = np.asarray(y)
        self.fitted_, oof = [], []
        for kind, est in self.members:
            f = clone(est).fit(self._col(X, kind), y)
            best = f.best_estimator_ if hasattr(f, "best_estimator_") else f
            oof.append(cross_val_predict(clone(best), self._col(X, kind), y, cv=CV, method="predict_proba")[:, 1])
            self.fitted_.append((kind, f))
        p = np.mean(oof, axis=0)
        grid = np.linspace(0.2, 0.8, 61)
        self.threshold_ = float(grid[np.argmax([((p >= t).astype(int) == y).mean() for t in grid])])
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X): return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)
    def decision_function(self, X): return self.predict_proba(X)[:, 1] - self.threshold_


class CVThreshold(BaseEstimator, ClassifierMixin):
    """Wraps a single model (with its own inner grid search) and picks the decision threshold that maximises
    accuracy on out-of-fold training scores, exactly as the tuned ensemble does."""
    def __init__(self, est=None):
        self.est = est

    def fit(self, X, y):
        from sklearn.model_selection import cross_val_predict
        y = np.asarray(y)
        self.f_ = clone(self.est).fit(X, y)
        best = self.f_.best_estimator_ if hasattr(self.f_, "best_estimator_") else self.f_
        s = cross_val_predict(clone(best), X, y, cv=CV, method="decision_function")
        grid = np.unique(np.quantile(s, np.linspace(0.5, 0.95, 91)))
        self.threshold_ = float(grid[np.argmax([((s >= t).astype(int) == y).mean() for t in grid])])
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X): return self.f_.decision_function(X) - self.threshold_
    def predict(self, X): return (self.decision_function(X) >= 0).astype(int)


CV = StratifiedKFold(5, shuffle=True, random_state=0)
G = lambda est, grid: GridSearchCV(est, grid, cv=CV, scoring="f1", n_jobs=-1)
Cs = [0.1, 0.3, 1, 3, 10]

# name -> (input kind, estimator factory)
MODELS = {
    "Decision Tree": ("text", lambda s: G(make_pipeline(word_tfidf(), DecisionTreeClassifier(class_weight="balanced", random_state=s)),
                                          {"decisiontreeclassifier__max_depth": [5, 10, 20, None]})),
    "AdaBoost (decision stumps)": ("text", lambda s: make_pipeline(word_tfidf(), AdaBoostClassifier(n_estimators=300, random_state=s))),
    "Complement Naive Bayes": ("text", lambda s: G(make_pipeline(word_tfidf(), ComplementNB()), {"complementnb__alpha": [0.1, 0.3, 1.0]})),
    "Random Forest": ("text", lambda s: make_pipeline(word_tfidf(), RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=s, n_jobs=-1))),
    "Logistic Regression (words)": ("text", lambda s: G(make_pipeline(word_tfidf(), LogisticRegression(class_weight="balanced", max_iter=3000)), {"logisticregression__C": Cs})),
    "Linear SVM (words)": ("text", lambda s: G(make_pipeline(word_tfidf(), LinearSVC(class_weight="balanced")), {"linearsvc__C": Cs})),
    "Linear SVM (words + characters)": ("text", lambda s: G(make_pipeline(make_union(word_tfidf(), char_tfidf()), LinearSVC(class_weight="balanced")), {"linearsvc__C": Cs})),
    "NB-SVM (Wang & Manning)": ("text", lambda s: G(NBSVM(), {"C": Cs})),
    "SPECTER embeddings + LR": ("idx", lambda s: G(EmbLR("allenai-specter"), {"C": Cs})),
    "MPNet embeddings + LR": ("idx", lambda s: G(EmbLR("all-mpnet-base-v2"), {"C": Cs})),
    "Ensemble (words+chars LR, NB-SVM, SPECTER LR)": ("pair", lambda s: Stack([
        ("text", G(make_pipeline(make_union(word_tfidf(), char_tfidf()), LogisticRegression(class_weight="balanced", max_iter=3000)), {"logisticregression__C": Cs})),
        ("text", G(NBSVM(), {"C": Cs})),
        ("idx", G(EmbLR("allenai-specter"), {"C": Cs}))])),
    "Linear SVM (words) + CV threshold": ("text", lambda s: CVThreshold(G(make_pipeline(word_tfidf(), LinearSVC(class_weight="balanced")), {"linearsvc__C": Cs}))),
    "Logistic Regression (words) + CV threshold": ("text", lambda s: CVThreshold(G(make_pipeline(word_tfidf(), LogisticRegression(class_weight="balanced", max_iter=3000)), {"logisticregression__C": Cs}))),
    "NB-SVM + CV threshold": ("text", lambda s: CVThreshold(G(NBSVM(), {"C": Cs}))),
    "MPNet embeddings + LR + CV threshold": ("idx", lambda s: CVThreshold(G(EmbLR("all-mpnet-base-v2"), {"C": Cs}))),
    "Tuned ensemble (+ MPNet, CV threshold)": ("pair", lambda s: TunedStack([
        ("text", G(make_pipeline(make_union(word_tfidf(), char_tfidf()), LogisticRegression(class_weight="balanced", max_iter=3000)), {"logisticregression__C": Cs})),
        ("text", G(NBSVM(), {"C": Cs})),
        ("idx", G(EmbLR("allenai-specter"), {"C": Cs})),
        ("idx", G(EmbLR("all-mpnet-base-v2"), {"C": Cs}))])),
}


def inputs(kind, rows):
    if kind == "text": return rows["Abstract"].tolist()
    if kind == "idx": return rows.index.tolist()
    return list(zip(rows["Abstract"].tolist(), rows.index.tolist()))


def run(protocol, names, seeds=range(10)):
    """protocol: A (raw data, 750 training), B (de-duplicated, all remaining 843 for training),
    B750 (de-duplicated, 750 training abstracts sampled as in A: separates the duplicate effect from training size)."""
    data = raw if protocol == "A" else raw.drop_duplicates(subset="Abstract", keep="first")
    out, preds = {}, {}
    for name in names:
        kind, make = MODELS[name]
        rows, t0 = [], time.time()
        for seed in seeds:
            tr, te = train_test_split(data, test_size=0.25, stratify=data["Label"], random_state=seed)
            if protocol in ("A", "B750"):
                tr, _ = train_test_split(tr, train_size=750, stratify=tr["Label"], random_state=seed)
            m = make(seed).fit(inputs(kind, tr), tr["Label"].values)
            X_te, y_te = inputs(kind, te), te["Label"].values
            pred = m.predict(X_te)
            score = m.decision_function(X_te) if hasattr(m, "decision_function") else m.predict_proba(X_te)[:, 1]
            preds.setdefault(name, {})[str(seed)] = dict(idx=te.index.tolist(), y=y_te.tolist(), pred=np.asarray(pred).astype(int).tolist())
            rows.append(dict(error=1 - accuracy_score(y_te, pred), acc=accuracy_score(y_te, pred),
                             f1=f1_score(y_te, pred), prec=precision_score(y_te, pred, zero_division=0),
                             rec=recall_score(y_te, pred), auc=roc_auc_score(y_te, score),
                             n_train=len(tr), n_test=len(te)))
        r = pd.DataFrame(rows)
        out[name] = {k: [float(r[k].mean()), float(r[k].std(ddof=1) / np.sqrt(len(r)))] for k in ["error", "acc", "f1", "prec", "rec", "auc"]}
        out[name]["per_seed_error"] = r["error"].round(4).tolist()
        out[name]["n_train"], out[name]["n_test"] = int(r.n_train[0]), int(r.n_test[0])
        out[name]["seeds"] = list(seeds)
        print(f"[{protocol}] {name:48s} error {100*r.error.mean():5.2f} ± {100*r.error.std(ddof=1)/np.sqrt(len(r)):.2f}  "
              f"F1 {r.f1.mean():.3f}  AUC {r.auc.mean():.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return out, preds


if __name__ == "__main__":
    # usage: python experiments.py PROTOCOL [--fresh] [model names...]
    #   --fresh uses seeds 100-109, never used during model development
    protocol = sys.argv[1]
    args = sys.argv[2:]
    fresh = "--fresh" in args
    names = [a for a in args if a != "--fresh"] or list(MODELS)
    tag = protocol + ("_fresh" if fresh else "")
    res, preds = run(protocol, names, seeds=range(100, 110) if fresh else range(10))
    ppath = HERE / "results" / f"predictions_{tag}.json"
    try:
        oldp = json.load(open(ppath))
    except FileNotFoundError:
        oldp = {}
    oldp.update(preds)
    json.dump(oldp, open(ppath, "w"))
    path = HERE / "results" / f"results_{tag}.json"
    try:
        old = json.load(open(path))
    except FileNotFoundError:
        old = {}
    old.update(res)
    json.dump(old, open(path, "w"), indent=1)
