import argparse
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors

from utils import list_datasets, list_methods, list_runs, load_original, load_synthetic

warnings.filterwarnings("ignore")

CURRENT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(CURRENT, "minority_coverage")

K = 5
B = 5
TYPES = ["safe", "borderline", "rare", "outlier"]


def nn_type(n_min):
    t = np.empty(len(n_min), dtype = object)
    t[n_min >= 4] = "safe"
    t[(n_min >= 2) & (n_min <= 3)] = "borderline"
    t[n_min == 1] = "rare"
    t[n_min == 0] = "outlier"

    return t


def loo_kneighbors(nn, X, self_idx, k):
    d, idx = nn.kneighbors(X, k + 1)
    keep = idx != np.asarray(self_idx)[:, None]
    keep[keep.all(1), -1] = False

    return d[keep].reshape(len(X), k), idx[keep].reshape(len(X), k)


def reference(ds):
    o = load_original(ds)
    Z = o["Ztr"].to_numpy(float)
    y = o["ytr"]
    R = Z[y == 1]

    nn_R = NearestNeighbors().fit(R)
    dR, _ = loo_kneighbors(nn_R, R, np.arange(len(R)), K)

    nn_all = NearestNeighbors().fit(Z)
    _, iR = loo_kneighbors(nn_all, R, np.flatnonzero(y == 1), K)

    lw = LedoitWolf().fit(R)

    ref = dict(R = R, y = y, nn_R = nn_R, nn_all = nn_all, radii = dR[:, K - 1], R_type = nn_type(y[iR].sum(1)),
               scale = float(np.median(dR[:, 0])) or float(np.mean(dR[:, 0])) or 1.0, mu = lw.location_, P = lw.precision_)
    ref["R_maha"] = np.sort(maha(ref, R))

    return ref


def maha(ref, X):
    D = X - ref["mu"]

    return np.sqrt(np.einsum("ij,jk,ik->i", D, ref["P"], D).clip(min = 0))


def diagnose(ref, ds, method, run):
    S = load_synthetic(ds, method, run)
    R = ref["R"]
    row = dict(dataset = ds, method = method, run = run)

    d, _ = ref["nn_R"].kneighbors(S, 1)
    dcr = (d[:, 0] / ref["scale"]).astype(np.float32)

    for q in (10, 50, 90):
        row[f"dcr_p{q}"] = float(np.percentile(dcr, q))

    _, idx = ref["nn_all"].kneighbors(S, K)
    S_type = nn_type(ref["y"][idx].sum(1))

    for t in TYPES:
        row[f"share_{t}"] = float(np.mean(S_type == t))

    pit = np.searchsorted(ref["R_maha"], maha(ref, S), side = "right") / len(ref["R_maha"])
    row["pit"] = float(pit.mean())

    rng = np.random.default_rng(1000 + run)
    cov = np.zeros((B, len(R)), bool)

    for b in range(B):
        sub = S[rng.choice(len(S), size = min(len(S), len(R)), replace = False)]
        dist, _ = NearestNeighbors().fit(sub).kneighbors(R, 1)
        cov[b] = dist[:, 0] < ref["radii"]

    row["cov_all"] = float(cov.mean())

    for t in TYPES:
        m = ref["R_type"] == t
        row[f"cov_{t}"] = float(cov[:, m].mean()) if m.any() else np.nan

    return row


def run_dataset(ds):
    ref = reference(ds)
    rows = []

    for m in list_methods(ds):
        for r in list_runs(ds, m):
            try:
                rows.append(diagnose(ref, ds, m, r))
            except Exception as e:
                print(f"skipped {ds} {m} {r}: {type(e).__name__}: {e}", flush = True)

    print(f"{ds} done", flush = True)

    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs = "*", default = None)
    ap.add_argument("--n_jobs", type = int, default = max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    res = Parallel(n_jobs = a.n_jobs)(delayed(run_dataset)(ds) for ds in a.datasets or list_datasets())

    os.makedirs(OUT, exist_ok = True)
    pd.DataFrame([r for rows in res for r in rows]).to_csv(os.path.join(OUT, "results.csv"), index = False)