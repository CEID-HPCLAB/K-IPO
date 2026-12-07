import argparse
import os

import numpy as np
import pandas as pd

from utils import D, OUT, ROWS, SEEDS, ground_truth, realization, score

RESULTS = os.path.join(OUT, "raw.csv")


def job(cid, seed):
    d = realization(cid, seed)
    gt = ground_truth(d["mech"], d["prev"])

    return [dict(condition = cid, model = model, seed = seed, **score(d, model, np.empty((0, D)), gt)) for c, model in ROWS if c == cid]


if __name__ == "__main__":
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type = int, default = 8)
    a = ap.parse_args()

    jobs = [(c, s) for s in SEEDS for c in sorted({c for c, _ in ROWS})]
    rows = [r for rr in Parallel(n_jobs = a.n_jobs)(delayed(job)(*j) for j in jobs) for r in rr]

    os.makedirs(OUT, exist_ok = True)
    pd.DataFrame(rows).to_csv(RESULTS, index = False)