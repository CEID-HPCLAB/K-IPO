import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

CURRENT = Path(__file__).parent
EVALUATION = CURRENT / "evaluation"
SELECTION = CURRENT / "selection"

DATASETS = ["ai4i2020", "abalone", "airlines", "seismic-bumps", "bank-customer-churn-prediction", "churn", "bank-marketing",
            "rl", "online-shoppers-purchasing-intention", "car-eval-4", "mammography", "ur3-cobot-ops", "nhanes",
            "magic-gamma-telescope", "fried", "bank32nh", "wilt", "lines-overload-50", "japanese-vowels", "pen-digits"]

GENS = ["SMOTE", "CTGAN", "GaussianCopula", "TVAE", "TabDDPM"]
FIXED = "K-IPO (fixed)"
SPEC = "K-IPO"

METRICS = ["BalancedAcc", "F1", "MCC", "PredictiveScore", "Interpretability", "kendall_tau", "separability(1-N3)", "H"]
T3_METRICS = ["BalancedAcc", "F1", "PR_AUC", "MCC"]
T9_METRICS = ["kendall_tau", "PredictiveScore", "Interpretability", "H"]

EPS = 1e-12


def smote_variant(d):
    return "SMOTENC" if d <= 9 else "SMOTEN" if d == 10 else "SMOTEWB"


def file_name(d, method):
    return smote_variant(d) if method == "SMOTE" else method


def read(path):
    df = pd.read_csv(path)
    df.columns = [re.sub(r"\(\s*(.*?)\s*\)", lambda m: "(" + re.sub(r"\s*-\s*", "-", m.group(1)) + ")", c.strip())
                  for c in df.columns]
    df = df.rename(columns = {"topk_features_overlap": "Interpretability"})

    df["PredictiveScore"] = (df["Accuracy"] + df["PR_AUC"]) / 2.0
    df["H"] = 2.0 * df["PredictiveScore"] * df["Interpretability"] / (df["PredictiveScore"] + df["Interpretability"])

    return df.mean(numeric_only = True).to_dict()


def load_baselines():
    rows = []

    for d, ds in enumerate(DATASETS, 1):
        for m in GENS + [SPEC]:
            rows.append(dict(D = d, Method = m, **read(EVALUATION / ds / "results" / f"{file_name(d, m)}.csv")))

    return pd.DataFrame(rows)


def load_fixed():
    rows = []

    for d, ds in enumerate(DATASETS, 1):
        for g in GENS:
            f = SELECTION / ds / "results" / f"{file_name(d, g)}.csv"
            rows.append(dict(D = d, Generator = g, Completed = f.exists(), **(read(f) if f.exists() else {})))

    return pd.DataFrame(rows)


def signed_test(d):
    d = np.asarray(d, float)

    return wilcoxon(d).pvalue if int((np.abs(d) > EPS).sum()) >= 5 else np.nan


def counts(d):
    return int((d > EPS).sum()), int((d < -EPS).sum())


def holm(ps):
    ps = np.asarray(ps, float)
    adj = np.empty_like(ps)
    run = 0.0

    for k, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run

    return adj


def fmt4(v):
    s = f"{v:.4f}"

    return f"{v:.5f}" if s in ("1.0000", "-1.0000") and abs(v) != 1 else s


def table3(fx):
    done = fx.groupby("Generator").Completed.sum()
    wins = {(m, g): 0 for m in T3_METRICS for g in GENS}
    rows = []

    for d in range(1, 21):
        sub = fx[(fx.D == d) & fx.Completed].set_index("Generator")
        row = dict(dataset = f"D{d}")

        for m in T3_METRICS:
            shown = sub[m].round(4)

            for g in GENS:
                if g not in sub.index:
                    row[f"{m} {g}"] = "NC"
                    continue

                row[f"{m} {g}"] = fmt4(sub.loc[g, m])

                if shown[g] == shown.max():
                    wins[(m, g)] += 1

        rows.append(row)

    rows.append(dict(dataset = "Wins", **{f"{m} {g}": wins[(m, g)] for m in T3_METRICS for g in GENS}))
    rows.append(dict(dataset = "Completed (n)", **{f"{m} {g}": int(done[g]) for m in T3_METRICS for g in GENS}))
    rows.append(dict(dataset = "Non-completed (n)", **{f"{m} {g}": 20 - int(done[g]) for m in T3_METRICS for g in GENS}))

    print(pd.DataFrame(rows).to_csv(index = False))


def table9(fx, base):
    pair = fx[fx.Completed].merge(base.rename(columns = {"Method": "Generator"}), on = ["D", "Generator"],
                                  suffixes = ("_kipo", "_gen"))
    rows = []

    for g in GENS:
        s = pair[pair.Generator == g]
        row = dict(generator = g, n = len(s))

        for m in T9_METRICS:
            d = (s[f"{m}_kipo"] - s[f"{m}_gen"]).to_numpy()
            row[f"{m}_delta"] = d.mean()
            row[f"{m}_plus"], row[f"{m}_minus"] = counts(d)
            row[f"{m}_p"] = signed_test(d)

        rows.append(row)

    print(pd.DataFrame(rows).round(4).to_csv(index = False))
    print(f"mean H over {len(pair)} pairs,without_kipo,{pair.H_gen.mean():.4f},with_kipo,{pair.H_kipo.mean():.4f}\n")


def comparison(values, variant):
    res = {}

    for m in METRICS:
        mat = values[values.Method.isin([variant] + GENS)].pivot(index = "D", columns = "Method", values = m)
        mat = mat[[variant] + GENS].dropna()
        ranks = mat.rank(axis = 1, method = "average", ascending = False).mean()
        best = mat.max(axis = 1)
        wins = mat.apply(lambda c: np.isclose(c, best)).sum()
        bb = ranks[GENS].idxmin()

        res[m] = dict(rank = ranks[variant], best_baseline = bb, best_rank = ranks[bb],
                      friedman_p = friedmanchisquare(*[mat[c] for c in mat.columns]).pvalue, wins = wins)

    return res


def table10(fx, base):
    f = fx[fx.Generator == "SMOTE"].copy()
    f["Method"] = FIXED
    values = pd.concat([base, f[["D", "Method"] + METRICS]], ignore_index = True)

    fixed = comparison(values, FIXED)
    spec = comparison(values, SPEC)
    rows = []

    for m in METRICS:
        row = dict(metric = m)

        for name, r in [("fixed", fixed[m]), ("specific", spec[m])]:
            row.update({f"{name}_kipo": r["rank"], f"{name}_best_baseline": r["best_baseline"],
                        f"{name}_best_rank": r["best_rank"], f"{name}_friedman_p": r["friedman_p"]})

        rows.append(row)

    print(pd.DataFrame(rows).round(4).to_csv(index = False))

    wins = pd.DataFrame({f"{name} {m}": r[m]["wins"] for name, r in [("fixed", fixed), ("specific", spec)] for m in METRICS})
    print(wins.to_csv())

    mat = values.pivot(index = "D", columns = "Method", values = "H")
    rows = []

    for g in GENS:
        d = (mat[FIXED] - mat[g]).dropna().to_numpy()
        higher, lower = counts(d)
        rows.append(dict(baseline = g, n = len(d), mean_diff = d.mean(), higher = higher, lower = lower, p = signed_test(d)))

    hw = pd.DataFrame(rows)
    hw["p_holm"] = holm(hw.p.fillna(1.0))
    print(hw.round(4).to_csv(index = False))

    rows = []

    for name, d in [("fixed - SMOTE", mat[FIXED] - mat["SMOTE"]), ("specific - SMOTE", mat[SPEC] - mat["SMOTE"]),
                    ("specific - fixed", mat[SPEC] - mat[FIXED])]:
        higher, lower = counts(d)
        rows.append(dict(contrast = name, mean = d.mean(), higher = higher, lower = lower, p = signed_test(d)))

    print(pd.DataFrame(rows).round(4).to_csv(index = False))


def noncompletion(fx, base):
    tau = base.set_index(["D", "Method"])["kendall_tau"]
    rows = []

    for g in GENS:
        s = fx[fx.Generator == g].copy()
        s["tau"] = [tau[(d, g)] for d in s.D]
        c = s[s.Completed]
        f = s[~s.Completed]

        rows.append(dict(generator = g, completed = len(c), failed = len(f), failed_on = " ".join(f"D{d}" for d in f.D),
                         tau_completed = c.tau.mean(), tau_failed_mean = f.tau.mean() if len(f) else np.nan,
                         tau_failed_max = f.tau.max() if len(f) else np.nan))

    print(pd.DataFrame(rows).round(2).to_csv(index = False))


if __name__ == "__main__":
    base = load_baselines()
    fx = load_fixed()

    table3(fx)
    table9(fx, base)
    table10(fx, base)
    noncompletion(fx, base)