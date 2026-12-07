import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import shap

from sklearn.ensemble import RandomForestClassifier

from joblib import Parallel, delayed

from utils import (CAT, FEATURES, OUT, SEEDS, ci, fit_explain,
                   ground_truth, realization, relevant, tau_b, tv_distance)

RESULTS = os.path.join(OUT, "reference_fidelity.csv")
SETTINGS = ["xor_0.01", "xor_0.05", "categorical_0.01", "minority_specific_0.01", "rare_subgroup_0.05"]
ESTIMATORS = ["anova", "mi", "treeshap_cw", "rf_shap", "mlp_perm"]

                      
def anova(X, y):
    from sklearn.feature_selection import f_classif

    return np.nan_to_num(f_classif(X, y)[0], nan = 0.0, posinf = 0.0, neginf = 0.0)


def mi(X, y, cat, B = 10):
    X = np.asarray(X, float)
    D = X.shape[1]

    edges = {j: np.quantile(X[:, j], np.linspace(0, 1, B + 1)[1:-1]) for j in range(D) if j not in cat}
    C = np.column_stack([np.clip(np.round(X[:, j]), 0, B - 1).astype(int) if j in cat else np.searchsorted(edges[j], X[:, j], side = "right") for j in range(D)])

    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())

    def info(p):
        m = p > 0
        return float((p[m] * np.log(p[m] / (p.sum(1, keepdims = True) @ p.sum(0, keepdims = True))[m])).sum())

    marg = np.array([info(np.bincount(C[:, j] * 2 + y, weights = w, minlength = B * 2).reshape(B, 2)) for j in range(D)])
    cond = np.zeros((D, D))

    for l in range(D):
        for j in range(D):
            if j == l:
                continue

            p = np.bincount((C[:, l] * B + C[:, j]) * 2 + y, weights = w, minlength = B * B * 2).reshape(B, B, 2)
            pl = p.sum((1, 2))
            cond[l, j] = sum(pl[a] * info(p[a] / pl[a]) for a in np.flatnonzero(pl > 0))

    return np.maximum(marg, cond.max(0))


def treeshap(X, y, seed):
    X = np.asarray(X, float)

    model = RandomForestClassifier(n_estimators = 200, max_depth = 4, min_samples_leaf = 5, class_weight = "balanced", n_jobs = 1, random_state = seed)
    model.fit(X, y)

    v = shap.TreeExplainer(model, feature_perturbation = "tree_path_dependent").shap_values(X, check_additivity = False)
    v = v[1] if isinstance(v, list) else (v[:, :, 1] if v.ndim == 3 else v)

    return np.abs(v).mean(0)


def references(d):
    Xc, yc, s = d["Xc"], np.asarray(d["yc"], int), d["model_seed"]

    return dict(anova = anova(Xc, yc), mi = mi(Xc, yc, set(CAT)), treeshap_cw = treeshap(Xc, yc, s),
                rf_shap = fit_explain("rf", Xc, yc, s), mlp_perm = fit_explain("mlp", Xc, yc, s))


def job(cid, seed):
    d = realization(cid, seed)
    gt = ground_truth(d["mech"], d["prev"])
    rel = relevant(d["mech"])
    rows = []

    for name, v in references(d).items():
        v = np.asarray(v, float)
        rk = rankdata(-v, method = "min")

        rows.append(dict(setting = cid, seed = seed, estimator = name, tau = tau_b(gt[rel], v[rel]), tv = tv_distance(v, gt),
                         **{f"rank_{FEATURES[j]}": int(rk[j]) for j in rel}))

    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type = int, default = 8)
    a = ap.parse_args()

    rows = [r for rr in Parallel(n_jobs = a.n_jobs)(delayed(job)(c, s) for c in SETTINGS for s in SEEDS) for r in rr]
    os.makedirs(OUT, exist_ok = True)
    pd.DataFrame(rows).to_csv(RESULTS, index = False)

    df = pd.read_csv(RESULTS)
    out = []

    for cid in SETTINGS:
        for e in ESTIMATORS:
            s = df[(df.setting == cid) & (df.estimator == e)]
            t, tlo, thi = ci(s.tau)
            v, vlo, vhi = ci(s.tv)
            ranks = {c: s[c].mean() for c in s.columns if c.startswith("rank_") and s[c].notna().all()}

            out.append(dict(setting = cid, estimator = e, tau = t, tau_low = tlo, tau_high = thi, tv = v, tv_low = vlo,
                            tv_high = vhi, **ranks))

    print(pd.DataFrame(out).round(2).to_csv(index = False))