import argparse
import glob
import os

from joblib import Parallel, delayed

import pandas as pd

from utils import GENERATORS, OUT, POOL_N, POOLS, ROWS, SEEDS, ci, generator_seed, ground_truth, kipo, realization, score

PARTS = os.path.join(OUT, "comparison")
RESULTS = os.path.join(OUT, "comparison.csv")

TAU_ROWS = [("tabddpm", "xor_0.01", "rf"), ("tabddpm", "xor_0.05", "rf"), ("tabddpm", "categorical_0.01", "mlp"),
            ("tabddpm", "minority_specific_0.01", "rf"), ("ctgan", "categorical_0.01", "mlp"),
            ("ctgan", "minority_specific_0.01", "rf"), ("smotewb", "rare_subgroup_0.05", "mlp"),
            ("tvae", "minority_specific_0.01", "rf"), ("smotenc", "xor_0.01", "rf"), ("smotenc", "xor_0.05", "rf"),
            ("smotenc", "categorical_0.01", "mlp"), ("smotenc", "minority_specific_0.01", "rf"),
            ("smotenc", "rare_subgroup_0.05", "mlp"), ("gaussian_copula", "xor_0.01", "rf"),
            ("gaussian_copula", "xor_0.05", "rf"), ("gaussian_copula", "categorical_0.01", "mlp"),
            ("gaussian_copula", "minority_specific_0.01", "rf"), ("gaussian_copula", "rare_subgroup_0.05", "mlp")]

TV_ROWS = [("tabddpm", "xor_0.01", "rf"), ("tabddpm", "xor_0.05", "rf"), ("tabddpm", "minority_specific_0.01", "rf"),
           ("ctgan", "xor_0.05", "rf"), ("ctgan", "minority_specific_0.01", "rf"), ("ctgan", "categorical_0.01", "mlp"),
           ("smotenc", "categorical_0.01", "mlp"), ("smotenc", "minority_specific_0.01", "rf"),
           ("smotewb", "rare_subgroup_0.05", "mlp"), ("gaussian_copula", "xor_0.01", "rf"),
           ("gaussian_copula", "xor_0.05", "rf"), ("gaussian_copula", "categorical_0.01", "mlp"),
           ("gaussian_copula", "minority_specific_0.01", "rf"), ("gaussian_copula", "rare_subgroup_0.05", "mlp"),
           ("gaussian_copula", "rare_subgroup_0.05", "rf"), ("tvae", "xor_0.01", "rf"), ("tvae", "xor_0.05", "rf"),
           ("tvae", "categorical_0.01", "mlp"), ("tvae", "minority_specific_0.01", "rf"),
           ("tvae", "rare_subgroup_0.05", "mlp"), ("tvae", "rare_subgroup_0.05", "rf")]


def job(cid, seed):
    d = realization(cid, seed)
    gt = ground_truth(d["mech"], d["prev"])
    rows = []

    for g in GENERATORS:
        P = POOLS[g](d, POOL_N, generator_seed(cid, seed, g))

        for model in [m for c, m in ROWS if c == cid]:
            ii = kipo(d, model, gt, P, cid)

            for arm, Xadd in (("unconstrained", P[:d["N"]]), ("kipo", P[ii])):
                rows.append(dict(condition = cid, model = model, seed = seed, generator = g, arm = arm,
                                 **score(d, model, Xadd, gt)))

    pd.DataFrame(rows).to_csv(os.path.join(PARTS, f"{cid}_{seed}.csv"), index = False)


def run(n_jobs):
    os.makedirs(PARTS, exist_ok = True)
    jobs = [(c, s) for s in SEEDS for c in sorted({c for c, _ in ROWS}) if not os.path.exists(os.path.join(PARTS, f"{c}_{s}.csv"))]
    Parallel(n_jobs = n_jobs, verbose = 5)(delayed(job)(*j) for j in jobs)

    pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PARTS, "*.csv")))]).to_csv(RESULTS, index = False)


def table(df, rows, metric, sign):
    out = []

    for g, cid, model in rows:
        s = df[(df.generator == g) & (df.condition == cid) & (df.model == model)]
        p = s.pivot(index = "seed", columns = "arm", values = metric)
        m, lo, hi = ci(sign * (p.kipo - p.unconstrained))

        out.append(dict(generator = g, scenario = cid, model = model, unconstrained = p.unconstrained.mean(),
                        kipo = p.kipo.mean(), diff = m, ci_low = lo, ci_high = hi))

    print(pd.DataFrame(out).round(3).to_csv(index = False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type = int, default = 8)
    a = ap.parse_args()

    run(a.n_jobs)

    df = pd.read_csv(RESULTS)
    table(df, TAU_ROWS, "tau", 1)
    table(df, TV_ROWS, "tv", -1)