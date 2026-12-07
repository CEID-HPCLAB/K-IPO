import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CURRENT = Path(__file__).parent.resolve()
ROOT = CURRENT.parent.parent

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(CURRENT))

from sklearn.feature_selection import f_classif

from scipy.stats import kendalltau

import utils

R_RELABEL = 1000
SEED = 0
TAU0 = 0.7
MAX_EVALS = 300
ARMS = ["anova", "fstar", "fdagger"]

DATASETS = ["abalone", "airlines", "bank-customer-churn-prediction", "bank-marketing", "churn",
            "online-shoppers-purchasing-intention", "rl", "seismic-bumps"]

SEEDS = {1: 183405566, 2: 1883811371, 3: 1298399694, 4: 1790148177, 5: 1221940915,
         6: 1770288617, 7: 1830452911, 8: 618625900, 9: 1955182419, 10: 100428057}


def nominal_columns(ds, X):
    out = []

    for e in utils.load_config(ds).get("cat_cols") or []:
        name = list(e.keys())[0]

        if e.get("order") is None and name in X.columns and X[name].nunique() > 2:
            out.append(name)

    return out


def kendall_tau(a, b):
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        common = a.index.intersection(b.index)
        a, b = a[common], b[common]

    a = np.asarray(a, dtype = float)
    b = np.asarray(b, dtype = float)

    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return np.nan

    tau = kendalltau(a, b, variant = "b").statistic

    return float(tau) if np.isfinite(tau) else np.nan


def get_num_topk_features(dataset):
    name = Path(dataset).stem if Path(dataset).suffix == ".csv" else dataset

    config_path = Path(__file__).parent / "topk_features_old.yml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config.get(name)


def _rank(scores):
    return pd.Series(scores).rank(ascending = False, method = "min").astype(int).to_numpy()


def _topk(scores, k):
    return set(np.argsort(-np.asarray(scores), kind = "stable")[:k])


def diagnose():
    rng = np.random.default_rng(SEED)
    ds_rows, ft_rows = [], []

    for ds in DATASETS:
        _, X, y, _, _ = utils.prepared(ds)
        
        Xv = X.to_numpy(float)
        yv = y.to_numpy().ravel().astype(int)
        
        nom = nominal_columns(ds, X)
        
        J = [list(X.columns).index(c) for c in nom]
        k = get_num_topk_features(ds)

        f0 = np.nan_to_num(f_classif(Xv, yv)[0])
        top0 = _topk(f0, k)
        rank0 = _rank(f0)
        
        levels = {j: np.unique(Xv[:, j]) for j in J}
        taus, same_top, ranks = [], [], {j: [] for j in J}

        for _ in range(R_RELABEL):
            Xr = Xv.copy()

            for j in J:
                v = levels[j]
                Xr[:, j] = v[rng.permutation(len(v))][np.searchsorted(v, Xv[:, j])]

            f = f0.copy(); f[J] = np.nan_to_num(f_classif(Xr[:, J], yv)[0])    
            
            taus.append(float(kendall_tau(f0, f)))
            same_top.append(_topk(f, k) == top0)
            
            rk = _rank(f)

            for j in J:
                ranks[j].append(rk[j])

        taus = np.asarray(taus)
        ds_rows.append(dict(dataset = ds, k = k, tau_min = round(taus.min(), 2), tau_median = round(np.median(taus), 2),
                            tau_ge_tau0 = round(float((taus >= TAU0).mean()), 2),
                            topk_kept = round(float(np.mean(same_top)), 2)))

        for j, c in zip(J, nom):
            ft_rows.append(dict(dataset = ds, feature = c, categories = len(levels[j]), rank_published = int(rank0[j]),
                                rank_min = int(min(ranks[j])), rank_max = int(max(ranks[j]))))

    print(pd.DataFrame(ds_rows).to_string(index = False)); print(); print(pd.DataFrame(ft_rows).to_string(index = False))


if __name__ == "__main__":
    diagnose()