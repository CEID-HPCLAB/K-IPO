import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.integrate import trapezoid
from scipy.special import betaln

CURRENT = Path(__file__).resolve().parent
ROOT = CURRENT.parent.parent

sys.path.insert(0, str(ROOT / "src"))

from sklearn.feature_selection import f_classif, mutual_info_classif

SEED = 20261125
PIS = [0.05, 0.10, 0.25]
NS = [1000, 5000, 20000]
REPS = 200
TOPK = 5

FEATURES = [("N1", "num", None, 0.100), ("C16", "nom", 16, 0.075), ("N2", "num", None, 0.055), ("C3", "nom", 3, 0.040),
            ("N3", "num", None, 0.030), ("C64", "nom", 64, 0.022), ("N4", "num", None, 0.016), ("C8", "nom", 8, 0.011),
            ("N5", "num", None, 0.007), ("N6", "num", None, 0.004),
            ("Z_num", "num", None, 0.0), ("Z16", "nom", 16, 0.0), ("Z64", "nom", 64, 0.0)]


def nominal_f_star(level_index, y):
    level_index = np.asarray(level_index, dtype = int).ravel()
    y = np.asarray(y, dtype = int).ravel()
    n = len(y)
    p = y.mean() if n else 0.0

    if n < 3 or p <= 0.0 or p >= 1.0:
        return 0.0

    n_l = np.bincount(level_index)
    a_l = np.bincount(level_index, weights = y, minlength = len(n_l))
    m = n_l > 0
    eta2 = float((n_l[m] * (a_l[m] / n_l[m] - p) ** 2).sum() / (n * p * (1.0 - p)))

    if eta2 >= 1.0:
        return float(np.finfo(float).max)

    return (n - 2) * eta2 / (1.0 - eta2)


def _betacf(a, b, x, itmax = 100000, eps = 1e-15):
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d

    for m in range(1, itmax + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de

        if abs(de - 1.0) < eps:
            break

    return h


def log_f_sf(x, d1, d2):
    if x <= 0:
        return 0.0

    v = float(stats.f.logsf(x, d1, d2))

    if np.isfinite(v) and v > -600.0:
        return v

    a = d2 / 2.0
    b = d1 / 2.0
    z = d2 / (d2 + d1 * x)

    return float(a * np.log(z) + b * np.log1p(-z) - np.log(a) - betaln(a, b) + np.log(_betacf(a, b, z)))


def f_dagger(f_star, n_levels, n):
    L = int(n_levels)
    n = int(n)

    if L <= 2 or f_star <= 0 or n <= L:
        return float(max(f_star, 0.0))

    eta2 = f_star / (f_star + n - 2.0)
    FL = (eta2 / (L - 1)) / ((1.0 - eta2) / (n - L))
    logp = log_f_sf(FL, L - 1, n - L)

    if logp >= 0.0:
        return 0.0

    g = lambda lx: log_f_sf(np.exp(lx), 1, n - 2) - logp

    hi = np.log(max(1.0, FL * (L - 1)))

    while g(hi) > 0:
        hi += 1.0

    lo = hi - 1.0

    while lo > -60 and g(lo) < 0:
        lo -= 1.0

    return float(np.exp(optimize.brentq(g, lo, hi, xtol = 1e-13, rtol = 1e-13)))


def nominal_f_dagger(level_index, y):
    level_index = np.asarray(level_index, dtype = int).ravel()
    n_levels = np.count_nonzero(np.bincount(level_index))

    return f_dagger(nominal_f_star(level_index, y), n_levels, len(level_index))


def _hb(q):
    q = np.clip(q, 1e-300, 1 - 1e-16)

    return -(q * np.log(q) + (1 - q) * np.log1p(-q))


def _top(v):
    return set(np.argsort(-np.asarray(v), kind = "stable")[:TOPK])


def truth_num(delta, pi):
    x = np.linspace(-12.0, 12.0 + delta, 40001)
    f0 = stats.norm.pdf(x)
    f1 = stats.norm.pdf(x, loc = delta)
    fx = (1 - pi) * f0 + pi * f1
    q = np.where(fx > 0, pi * f1 / np.where(fx > 0, fx, 1), pi)

    return float(_hb(np.array(pi)) - trapezoid(fx * _hb(q), x))


def nominal_probs(s, c):
    p1 = np.exp(s * c)

    return np.full(len(c), 1 / len(c)), p1 / p1.sum()


def truth_nom(s, c, pi):
    p0, p1 = nominal_probs(s, c)
    px = (1 - pi) * p0 + pi * p1
    q = pi * p1 / px

    return float(_hb(np.array(pi)) - (px * _hb(q)).sum())


def patterns():
    rng = np.random.default_rng(SEED)

    return {f: rng.permutation(np.linspace(-1, 1, L)) for f, t, L, u in FEATURES if t == "nom"}


def solve_cell(pi, pats):
    HY = float(_hb(np.array(pi)))
    params, mis = [], []

    for f, t, L, u in FEATURES:
        if u == 0:
            params.append(0.0)
            mis.append(0.0)
            continue

        if t == "num":
            p = optimize.brentq(lambda d: truth_num(d, pi) - u * HY, 1e-6, 15.0, xtol = 1e-12)
            mi = truth_num(p, pi)
        else:
            p = optimize.brentq(lambda s: truth_nom(s, pats[f], pi) - u * HY, 1e-6, 60.0, xtol = 1e-12)
            mi = truth_nom(p, pats[f], pi)

        params.append(p)
        mis.append(mi)

    return np.array(params), np.array(mis)


def draw(pi, n, params, pats, rng):
    m = int(round(pi * n))
    y = np.zeros(n, dtype = int)
    y[:m] = 1
    y = rng.permutation(y)

    X = np.empty((n, len(FEATURES)))
    Ls = []

    for j, ((f, t, L, u), par) in enumerate(zip(FEATURES, params)):
        if t == "num":
            X[:, j] = rng.standard_normal(n) + par * y
            Ls.append(None)
        else:
            p0, p1 = nominal_probs(par, pats[f])
            cat = np.where(y == 1, np.searchsorted(np.cumsum(p1), rng.random(n), side = "right"),
                           np.searchsorted(np.cumsum(p0), rng.random(n), side = "right"))
            cat = np.minimum(cat, L - 1)
            X[:, j] = rng.permutation(L)[cat]
            Ls.append(L)

    return X, y, Ls


def estimate(X, y, Ls):
    n = len(y)
    fa = np.nan_to_num(f_classif(X, y)[0], nan = 0.0, posinf = 0.0)
    fd = fa.copy()

    for j, L in enumerate(Ls):
        if L is not None:
            fd[j] = f_dagger(nominal_f_star(X[:, j].astype(int), y), L, n)

    mi = mutual_info_classif(X, y, discrete_features = np.array([L is not None for L in Ls]), random_state = 0)

    return dict(anova = fa, mi = mi, fdagger = fd)


def one_replicate(pi, n, seed_seq, params, mis, pats):
    rng = np.random.default_rng(seed_seq)
    X, y, Ls = draw(pi, n, params, pats, rng)
    top_true = _top(mis)

    return [dict(pi = pi, n = n, estimator = e, tau = float(stats.kendalltau(v, mis).statistic),
                 topk_exact = float(_top(v) == top_true)) for e, v in estimate(X, y, Ls).items()]


def table(df):
    names = [("anova", "conventional_anova"), ("mi", "mutual_information"), ("fdagger", "type_aware_estimator")]
    rows = []

    for (pi, n), g in df.groupby(["pi", "n"], sort = False):
        g = g.set_index("estimator")
        row = dict(minority_share = f"{pi:.0%}", sample_size = int(n))

        for e, name in names:
            pct = int(np.floor(g.loc[e, "topk_exact"] * 100 + 0.5 + 1e-9))
            row[name] = f"{g.loc[e, 'tau']:.2f} ({pct}%)"

        rows.append(row)

    return pd.DataFrame(rows)


def run(n_jobs):
    from joblib import Parallel, delayed

    pats = patterns()
    truth = {pi: solve_cell(pi, pats) for pi in PIS}
    cells = [(pi, n) for pi in PIS for n in NS]
    jobs = []

    for (pi, n), ss in zip(cells, np.random.SeedSequence(SEED).spawn(len(cells))):
        params, mis = truth[pi]

        for s in ss.spawn(REPS):
            jobs.append(delayed(one_replicate)(pi, n, s, params, mis, pats))

    rows = [row for rows in Parallel(n_jobs = n_jobs, verbose = 5)(jobs) for row in rows]
    df = pd.DataFrame(rows).groupby(["pi", "n", "estimator"], sort = False).mean().reset_index()

    print(table(df).to_csv(index = False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_jobs", type = int, default = 4)
    a = ap.parse_args()

    run(a.n_jobs)