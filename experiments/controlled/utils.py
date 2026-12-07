import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

import torch

from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import kendalltau
from kipo.selector import KIPOSelector

CURRENT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CURRENT, "..", ".."))
OUT = os.path.join(CURRENT, "results")

warnings.filterwarnings("ignore")

FEATURES = ["G"] + [f"x{i}" for i in range(1, 12)]
D = len(FEATURES)
IDX = {f: i for i, f in enumerate(FEATURES)}
CAT = [0]

ENTROPY = 20261123
SEEDS = list(range(10))
RATIO = 0.75

MECHANISMS = {"minority_specific": dict(index = 0, p_G = 0.10, relevant = ["x1", "x2", "x3", "x4"]),
              "xor": dict(index = 2, p_G = 0.10, relevant = ["x1", "x2", "x3", "x4"]),
              "categorical": dict(index = 3, p_G = 0.10, relevant = ["G", "x1", "x2", "x3"]),
              "rare_subgroup": dict(index = 5, p_G = 0.05, relevant = ["G", "x1", "x2", "x4"])}
PREVALENCES = [0.01, 0.05]

N_COLLECTION = 8000
N_REF = 400_000
N_CAL = 2_000_000
N_POS = 420
N_NEG = 560
N_EXPLAIN = 200
N_BG = 50
PERM_REPEATS = 5
TEST_SIZE = 0.2
STREAMS = ["collection", "test", "smotenc", "tabddpm", "oracle", "model", "eval"]

TAU0 = 0.7
BLOCK = 1000
MAX_EVALS = 40
MAX_DRY = 25
POOL_N = 60_000
MAGNITUDE = {("minority_specific_0.01", "rf"): 1.476366247177917}

ROWS = [("xor_0.01", "rf"), ("xor_0.05", "rf"), ("categorical_0.01", "mlp"), ("minority_specific_0.01", "rf"),
        ("rare_subgroup_0.05", "mlp"), ("rare_subgroup_0.05", "rf")]
GENERATORS = ["smotenc", "smotewb", "gaussian_copula", "ctgan", "tvae", "tabddpm"]

EPOCHS = 300
TABDDPM = dict(steps = 1000, lr = 0.001, weight_decay = 1e-05, batch_size = 4096, d_layers = [256, 256], dropout = 0.0,
               num_timesteps = 1000, gaussian_loss_type = "mse", scheduler = "cosine", normalization = "quantile")

N_BOOT = 5000


def condition(cid):
    mech, prev = cid.rsplit("_", 1)

    return mech, float(prev)


def condition_index(cid):
    mech, prev = condition(cid)

    return 2 * MECHANISMS[mech]["index"] + PREVALENCES.index(prev)


def signal(mech, x):
    if mech == "minority_specific":
        return 1.5 * x[:, 1] + 1.0 * x[:, 2] + 1.2 * (x[:, 3] ** 2 - 1) + 0.6 * x[:, 4]

    if mech == "xor":
        return 2.5 * x[:, 1] * x[:, 2] + 0.8 * x[:, 3] + 0.4 * x[:, 4]

    if mech == "categorical":
        return 1.5 * x[:, 1] + 2.0 * x[:, 0] + 1.5 * x[:, 0] * x[:, 2] + 0.5 * x[:, 3]

    return 2.0 * x[:, 1] + 0.8 * x[:, 4] + 3.0 * x[:, 0] * x[:, 2]


def features(mech, n, rng):
    X = np.empty((n, D))
    X[:, 0] = (rng.random(n) < MECHANISMS[mech]["p_G"]).astype(float)
    X[:, 1:] = rng.standard_normal((n, D - 1))

    return X


def draw(mech, b, n, rng):
    X = features(mech, n, rng)

    return X, (rng.random(n) < expit(b + signal(mech, X))).astype(int)


def labelled(X, y, rng):
    pos = rng.choice(np.flatnonzero(y == 1), N_POS, replace = False)
    neg = rng.choice(np.flatnonzero(y == 0), N_NEG, replace = False)
    idx = rng.permutation(np.r_[pos, neg])

    return X[idx], y[idx]


def labelled_fresh(mech, b, rng):
    Xs, ys = [], []

    while sum(int(y.sum()) for y in ys) < N_POS:
        x, y = draw(mech, b, 100_000, rng)
        Xs.append(x)
        ys.append(y)

    return labelled(np.vstack(Xs), np.concatenate(ys), rng)


_CONST = {}


def constants(mech, prev):
    if (mech, prev) not in _CONST:
        i = (MECHANISMS[mech]["index"], PREVALENCES.index(prev))
        s = signal(mech, features(mech, N_CAL, np.random.default_rng(np.random.SeedSequence(ENTROPY, spawn_key = (1000,) + i))))
        b = brentq(lambda v: expit(v + s).mean() - prev, -30, 10, xtol = 1e-10)
        rng = np.random.default_rng(np.random.SeedSequence(ENTROPY, spawn_key = (2000,) + i))
        Xr, yr = draw(mech, b, N_REF, rng)
        _CONST[(mech, prev)] = (b, labelled(Xr, yr, rng))

    return _CONST[(mech, prev)]


def ground_truth(mech, prev):
    _, (Xr, _) = constants(mech, prev)
    s0 = signal(mech, Xr)
    v = np.empty(D)

    for j in range(D):
        Xj = Xr.copy()
        Xj[:, j] = 0.0
        v[j] = np.abs(s0 - signal(mech, Xj)).mean()

    v[v < 1e-12] = 0.0

    return v


def realization(cid, seed):
    mech, prev = condition(cid)
    b, _ = constants(mech, prev)
    ss = np.random.SeedSequence(ENTROPY, spawn_key = (condition_index(cid), seed))
    st = dict(zip(STREAMS, ss.spawn(len(STREAMS))))

    Xc, yc = draw(mech, b, N_COLLECTION, np.random.default_rng(st["collection"]))
    N =int(int((yc == 0).sum()) * RATIO) - int(yc.sum())
    Le = labelled_fresh(mech, b, np.random.default_rng(st["eval"]))

    return dict(mech = mech, prev = prev, b = b, st = st, Xc = Xc, yc = yc, N = N,
                model_seed = int(st["model"].generate_state(1)[0]),
                ev = dict(rf = (Le[0][:N_EXPLAIN], Le[0][N_EXPLAIN:N_EXPLAIN + N_BG]), mlp = Le))


def relevant(mech):
    return [IDX[f] for f in MECHANISMS[mech]["relevant"]]


def to_frame(X):
    df = pd.DataFrame(np.asarray(X, float), columns = FEATURES)
    df["G"] = np.round(df["G"]).astype(np.int64)

    return df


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


def tau_b(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)

    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan

    return kendall_tau(a, b)


def tv_distance(s, gt):
    q = np.clip(np.asarray(s, float), 0, None)
    p = np.asarray(gt, float) / np.sum(gt)

    if q.sum() <= 0:
        return np.nan

    return 0.5 * float(np.abs(p - q / q.sum()).sum())


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = np.random.default_rng(0).choice(x, (N_BOOT, len(x)), replace = True).mean(1)

    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def fit_model(model, X, y, seed):
    if model == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators = 100, random_state = seed, n_jobs = 1).fit(X, y)

    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(early_stopping = False, random_state = seed).fit(to_frame(X), y)


def explain(model, m, cohort):
    if model == "rf":
        import shap

        C, bg = cohort
        s = shap.TreeExplainer(m, data = bg, feature_perturbation = "interventional",
                               model_output = "probability").shap_values(C, check_additivity = False)
        s = s[..., 1] if np.ndim(s) == 3 else s[1]

        return np.abs(np.asarray(s)).mean(0)

    from sklearn.inspection import permutation_importance

    Xl, yl = cohort
    r = permutation_importance(m, to_frame(Xl), np.asarray(yl, int), scoring = "roc_auc", n_repeats = PERM_REPEATS,
                               random_state = 0, n_jobs = 1)

    return np.asarray(r.importances_mean, float)


_CACHE = {}


def _hash(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, float)).tobytes()).hexdigest()


def fit_explain(model, X, y, seed):
    from sklearn.model_selection import train_test_split

    k = (model, _hash(X), _hash(y), seed)

    if k not in _CACHE:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size = TEST_SIZE, stratify = y, random_state = seed % 2**32)
        m = fit_model(model, Xtr, ytr, seed)
        _CACHE[k] = explain(model, m, (Xte[:N_EXPLAIN], Xtr[:N_BG]) if model == "rf" else (Xte, yte))

    return _CACHE[k]


def score(d, model, Xadd, gt):
    X = np.vstack([d["Xc"], Xadd])
    y = np.r_[d["yc"], np.ones(len(Xadd), int)]
    s = explain(model, fit_model(model, X, y, d["model_seed"]), d["ev"][model])
    rel = relevant(d["mech"])

    return dict(tau = tau_b(gt[rel], s[rel]), tv = tv_distance(s, gt))


class XAIScorer:
    def __init__(self, model, reference, seed):
        self.model = model
        self.reference = np.asarray(reference, float)
        self.seed = seed

    def fit_explain(self, X, y):
        return fit_explain(self.model, X, y, self.seed)


def custom_score(X_train, y_train, explainer = None):
    return explainer.fit_explain(X_train, y_train)


def kipo(d, model, gt, pool, cid):
    mag = MAGNITUDE.get((cid, model))
    topk = len(relevant(d["mech"])) if mag else None

    explainer = XAIScorer(model, gt, d["model_seed"])

    sel = KIPOSelector(D, tau_threshold = TAU0, score = custom_score, max_block_size = BLOCK,
                       max_pools = None, max_evals = MAX_EVALS, max_dry_attempts = MAX_DRY,
                       topk_ordering = topk, magnitude_threshold = mag, explainer = explainer)
    Xa, _, _ = sel.select(to_frame(d["Xc"]), pd.DataFrame({"y": d["yc"]}), ratio = RATIO, generator = "smotenc",
                          random_state = None, pool = to_frame(pool))

    lookup = {r.tobytes(): i for i, r in enumerate(np.ascontiguousarray(pool))}

    return np.array([lookup[r.tobytes()] for r in np.ascontiguousarray(Xa.to_numpy(float)[len(d["Xc"]):])], np.int64)


def generator_seed(cid, seed, g):
    return int(np.random.SeedSequence(ENTROPY, spawn_key = (5000, condition_index(cid), seed, sorted(GENERATORS).index(g)))
               .generate_state(1)[0] % (2**31 - 1))


def _frame(X):
    df = pd.DataFrame(np.asarray(X, float), columns = FEATURES)

    for j in CAT:
        df[FEATURES[j]] = np.round(df[FEATURES[j]]).astype(int)

    return df


def pool_smotenc(d, n, seed):
    from imblearn.over_sampling import SMOTENC

    Xc, yc = d["Xc"], d["yc"]
    n_min = int(yc.sum())
    s = SMOTENC(categorical_features = CAT, k_neighbors = min(5, n_min - 1),
                sampling_strategy = {1: n_min + n, 0: int((yc == 0).sum())}, random_state = seed)
    Xa, _ = s.fit_resample(Xc, yc)

    return np.asarray(Xa, float)[len(Xc):]


def pool_smotewb(d, n, seed):
    import logging
    import smote_variants as sv

    logging.getLogger("smote_variants").setLevel(logging.WARNING)
    Xc, yc = d["Xc"], d["yc"]
    Xa, _ = sv.SMOTEWB(proportion = n / ((yc == 0).sum() - yc.sum()), random_state = seed).sample(Xc, yc)
    P = np.asarray(Xa[len(Xc):], float)

    for j in CAT:
        P[:, j] = np.clip(np.round(P[:, j]), 0, 1)

    return P[:n]


def pool_gaussian_copula(d, n, seed):
    from sdv.metadata import Metadata
    from sdv.single_table import GaussianCopulaSynthesizer

    md = Metadata.load_from_dict({"tables": {"t": {"columns": {
        f: {"sdtype": "categorical" if j in CAT else "numerical"} for j, f in enumerate(FEATURES)}}}})
    g = GaussianCopulaSynthesizer(md)
    g.fit(_frame(d["Xc"][d["yc"] == 1]))
    g._set_random_state(seed)

    return g.sample(n)[FEATURES].to_numpy(float)


def _pool_torch(cls, d, n, seed):

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    
    g = cls(epochs = EPOCHS)
    g.set_random_state(seed)
    g.fit(_frame(d["Xc"][d["yc"] == 1]), discrete_columns = [FEATURES[j] for j in CAT])

    return g.sample(n)[FEATURES].to_numpy(float)


def pool_ctgan(d, n, seed):
    from ctgan import CTGAN

    return _pool_torch(CTGAN, d, n, seed)


def pool_tvae(d, n, seed):
    from ctgan import TVAE

    return _pool_torch(TVAE, d, n, seed)


def pool_tabddpm(d, n, seed):
    import contextlib
    import io
    import tempfile

    import sklearn.preprocessing as skp
    import torch

    code = os.path.join(ROOT, "experiments", "tab-ddpm", "code")

    if code not in sys.path:
        sys.path.insert(0, code)

    from sample import sample
    from train import train

    if hasattr(skp.QuantileTransformer, "_parameter_constraints") and not getattr(skp.QuantileTransformer, "_kipo_int_subsample", False):
        class _QT(skp.QuantileTransformer):
            _kipo_int_subsample = True
            _parameter_constraints = skp.QuantileTransformer._parameter_constraints

            def __init__(self, *, n_quantiles = 1000, output_distribution = "uniform", ignore_implicit_zeros = False,
                         subsample = 10_000, random_state = None, copy = True):
                super().__init__(n_quantiles = n_quantiles, output_distribution = output_distribution,
                                 ignore_implicit_zeros = ignore_implicit_zeros, subsample = int(subsample),
                                 random_state = random_state, copy = copy)

        skp.QuantileTransformer = _QT

    num = [j for j in range(D) if j not in CAT]
    Xc, yc = d["Xc"], d["yc"]
    T = dict(seed = 0, normalization = TABDDPM["normalization"], num_nan_policy = None, cat_nan_policy = None,
             cat_min_frequency = None, cat_encoding = None, y_policy = "default")
    mp = dict(num_classes = 2, is_y_cond = True, rtdl_params = dict(d_layers = TABDDPM["d_layers"], dropout = TABDDPM["dropout"]))
    dp = dict(num_timesteps = TABDDPM["num_timesteps"], gaussian_loss_type = TABDDPM["gaussian_loss_type"],
              scheduler = TABDDPM["scheduler"])

    with tempfile.TemporaryDirectory() as tmp:
        for split in ("train", "test"):
            np.save(os.path.join(tmp, f"X_num_{split}.npy"), Xc[:, num].astype(float))
            np.save(os.path.join(tmp, f"X_cat_{split}.npy"), np.round(Xc[:, CAT]).astype(int).astype(str))
            np.save(os.path.join(tmp, f"y_{split}.npy"), yc.astype(int))

        json.dump(dict(task_type = "binclass", n_classes = 2), open(os.path.join(tmp, "info.json"), "w"))

        with contextlib.redirect_stdout(io.StringIO()):
            torch.set_num_threads(1)
            train(parent_dir = tmp, real_data_path = tmp, steps = TABDDPM["steps"], lr = TABDDPM["lr"],
                  weight_decay = TABDDPM["weight_decay"], batch_size = TABDDPM["batch_size"], model_type = "mlp",
                  model_params = dict(mp), T_dict = dict(T), num_numerical_features = len(num),
                  device = torch.device("cpu"), seed = seed, **dp)
            n_maj, n_min = int((yc == 0).sum()), int(yc.sum())
            Xn, Xk, yg = sample(parent_dir = tmp, real_data_path = tmp, num_samples = n, model_type = "mlp",
                                model_params = dict(mp), model_path = os.path.join(tmp, "model.pt"), T_dict = dict(T),
                                num_numerical_features = len(num), device = torch.device("cpu"), seed = seed,
                                balance_ratio = (n_min + n) / n_maj, **dp)

    out = np.empty((len(Xn), D))
    out[:, num] = Xn
    out[:, CAT] = np.asarray(Xk).astype(float)

    if not np.all(np.asarray(yg) == 1):
        raise RuntimeError("TabDDPM returned rows that are not of the minority class")

    return out[np.random.default_rng(seed).permutation(len(out))][:n]


POOLS = dict(smotenc = pool_smotenc, smotewb = pool_smotewb, gaussian_copula = pool_gaussian_copula, ctgan = pool_ctgan,
             tvae = pool_tvae, tabddpm = pool_tabddpm)