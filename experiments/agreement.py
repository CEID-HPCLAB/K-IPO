import os
import sys
import warnings

import numpy as np
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier

import shap

from kipo.importance import compute_importance
from kipo.utils import encode_target, extract_target_var, load_data, preprocessing

CURRENT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CURRENT, ".."))

warnings.filterwarnings("ignore")

DATASETS = {"ai4i2020": 3, "abalone": 6, "airlines": 5, "seismic-bumps": 10, "bank-customer-churn-prediction": 4,
            "churn": 7, "bank-marketing": 5, "rl": 5, "online-shoppers-purchasing-intention": 6, "car-eval-4": 4,
            "mammography": 3, "ur3-cobot-ops": 12, "nhanes": 4, "magic-gamma-telescope": 4, "fried": 3, "bank32nh": 3,
            "wilt": 3, "lines-overload-50": 110, "japanese-vowels": 6, "pen-digits": 9}
SEED = 256


def overlap(a, b, k):
    return len(set(list(a)[:k]) & set(list(b)[:k])) / k


def data(ds):
    conf = yaml.safe_load(open(os.path.join(ROOT, "datasets", "config", f"{ds}.yml")))
    X, y = extract_target_var(load_data(os.path.join(ROOT, "datasets", "data", f"{ds}.csv"), conf), conf)
    X, _ = preprocessing(X, conf)

    return X, np.asarray(encode_target(y, conf)).ravel().astype(int)


def check(ds, k):
    X, y = data(ds)
    
    model = RandomForestClassifier(n_estimators = 200, max_depth = 4, min_samples_leaf = 5, class_weight = "balanced", n_jobs = 1, random_state = SEED)
    model.fit(X, np.asarray(y, dtype = int).ravel())

    explainer = shap.TreeExplainer(model, feature_perturbation = "tree_path_dependent")
    vals = explainer.shap_values(X, check_additivity = False)

    imp = np.abs(vals[1] if isinstance(vals, list) else (vals[:, :, 1] if vals.ndim == 3 else vals)).mean(0)

    anova = compute_importance(score = "f-score_ANOVA", X_train = X, y_train = y).index
    shap_vals = pd.Series(imp, index = X.columns)
    rank = shap_vals.sort_values(ascending = False, kind = "stable").index

    panel = pd.read_csv(os.path.join(ROOT, "ground_truth", "data", f"{ds}_old.csv"))
    P = {m: panel[m].dropna().tolist() for m in panel.columns}

    A1 = np.mean([overlap(anova, P[m], k) for m in P])
    B1 = float(np.median([np.mean([overlap(P[m], P[o], k) for o in P if o != m]) for m in P]))
    A2 = overlap(anova, rank, k)
    B2 = float(np.median([overlap(P[m], rank, k) for m in P]))

    return dict(dataset = ds, k = k, A1 = A1, B1 = B1, A2 = A2, B2 = B2)


if __name__ == "__main__":
    print(pd.DataFrame([check(ds, k) for ds, k in DATASETS.items()]).round(2).to_csv(index = False))