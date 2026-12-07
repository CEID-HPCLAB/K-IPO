import os
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CURRENT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(CURRENT, "minority_coverage")
FIG = os.path.join(OUT, "figures")

TYPES = ["safe", "borderline", "rare", "outlier"]

SMOTE_FAMILY = ["SMOTENC", "SMOTEN", "SMOTEWB"]
METHODS = ["K-IPO", "SMOTE-x", "CTGAN", "TVAE", "GaussianCopula", "TabDDPM"]

LABELS = {"SMOTE-x": "SMOTE", "GaussianCopula": "Gaussian Copula"}
COL = {"K-IPO": "#2a78d6", "SMOTE-x": "#eb6834", "CTGAN": "#1baf7a", "TVAE": "#eda100", "GaussianCopula": "#e87ba4",
       "TabDDPM": "#008300"}

ORDER = ["ai4i2020", "abalone", "airlines", "seismic-bumps", "bank-customer-churn-prediction", "churn", "bank-marketing",
         "rl", "online-shoppers-purchasing-intention", "car-eval-4", "mammography", "ur3-cobot-ops", "nhanes",
         "magic-gamma-telescope", "fried", "bank32nh", "wilt", "lines-overload-50", "japanese-vowels", "pen-digits"]

INK = "#0b0b0b"
MUTED = "#52514e"

plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif", "ps.fonttype": 42,
                     "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})


def order_key(ds):
    return ORDER.index(ds) if ds in ORDER else 99


def median_ci(x, n_boot = 5000, seed = 0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = np.median(np.random.default_rng(seed).choice(x, size = (n_boot, len(x)), replace = True), axis = 1)

    return np.median(x), *np.percentile(b, [2.5, 97.5])


def paired_rows(ax, rows, xlabel):
    rng = np.random.default_rng(0)
    y = np.arange(len(rows))[::-1]

    for yi, (lab, v) in zip(y, rows):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        med, lo, hi = median_ci(v)

        ax.scatter(v, yi + rng.uniform(-0.18, 0.18, len(v)), s = 9, color = COL["K-IPO"], alpha = 0.35, lw = 0, zorder = 2)
        ax.plot([lo, hi], [yi, yi], color = INK, lw = 1.8, zorder = 3, solid_capstyle = "round")
        ax.scatter(med, yi, s = 30, color = INK, zorder = 4, edgecolor = "white", lw = 0.8)

    ax.axvline(0, color = MUTED, lw = 1, ls = "--", zorder = 1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel(xlabel)
    ax.grid(axis = "y", visible = False)


def load():
    df = pd.read_csv(os.path.join(OUT, "results.csv"))
    df["method"] = df["method"].replace({m: "SMOTE-x" for m in SMOTE_FAMILY})
    dm = df.groupby(["dataset", "method"]).mean(numeric_only = True).drop(columns = "run").reset_index()

    a = dm[dm.method == "K-IPO"].drop(columns = "method").set_index("dataset")
    b = dm[dm.method == "SMOTE-x"].drop(columns = "method").set_index("dataset")
    dss = sorted(set(a.index) & set(b.index), key = order_key)

    return dm, a.loc[dss] - b.loc[dss]


def figure(dm, diff):
    fig, axs = plt.subplots(1, 3, figsize = (7.4, 3.3), gridspec_kw = dict(width_ratios = [1.5, 1, 1]))

    ax = axs[0]
    cats = ["all"] + TYPES

    for i, m in enumerate(METHODS):
        sub = dm[dm.method == m]

        for j, t in enumerate(cats):
            v = sub[f"cov_{t}"].dropna().to_numpy()
            boot = np.random.default_rng(i * 10 + j).choice(v, size = (5000, len(v)), replace = True).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            xp = j + (i - 2.5) * 0.13

            ax.plot([xp, xp], [lo, hi], color = COL[m], lw = 1.4)
            ax.scatter(xp, v.mean(), s = 16, color = COL[m], edgecolor = "white", lw = 0.5, zorder = 3,
                       label = LABELS.get(m, m) if j == 0 else None)

    ax.set_xticks(range(len(cats)), [c.capitalize() for c in cats], fontsize = 8.5, rotation = 30, ha = "right",
                  rotation_mode = "anchor")
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Fraction of observations covered")
    ax.set_xlabel("Real minority observations")
    ax.grid(axis = "x", visible = False)
    handles, labels = ax.get_legend_handles_labels()

    paired_rows(axs[1], [(t.capitalize(), diff[f"share_{t}"]) for t in TYPES] + [("Centrality", diff["pit"])],
                "Difference in proportion or\npercentile (K-IPO minus SMOTE)")
    paired_rows(axs[2], [(f"P{q}", diff[f"dcr_p{q}"]) for q in (10, 50, 90)],
                "Difference in normalized\ndistance (K-IPO minus SMOTE)")

    for ax in axs:
        ax.xaxis.label.set_size(9.5)

    fig.tight_layout(w_pad = 3.2, rect = (0, 0, 1, 0.85))
    leg = axs[0].legend(handles, labels, ncol = 3, loc = "lower center", bbox_to_anchor = (0.5, 1.03), frameon = False,
                        fontsize = 8.5, handletextpad = 0.1, columnspacing = 0.7, handlelength = 1.2, borderaxespad = 0,
                        markerscale = 1.2)

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    y_cap = min(ax.get_tightbbox(fig.canvas.get_renderer()).transformed(inv).y0 for ax in axs) - 0.03
    caps = ["(a) Coverage of real minority observations", "(b) Region proportions and centrality",
            "(c) Nearest-neighbor distances"]
    texts = [fig.text((p.x0 + p.x1) / 2, y_cap, cap, ha = "center", va = "top", fontsize = 8.5, color = INK,
                      fontfamily = "Times New Roman") for p, cap in zip([ax.get_position() for ax in axs], caps)]

    os.makedirs(FIG, exist_ok = True)
    extra = [leg, *texts, *[ax.xaxis.label for ax in axs], *[ax.yaxis.label for ax in axs]]

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"minority_distribution.{ext}"), bbox_extra_artists = extra)

    plt.close(fig)


def report(dm, diff):
    cov = dm.groupby("method")[[f"cov_{t}" for t in ["all"] + TYPES]].mean().reindex(METHODS)
    print(cov.round(3).to_csv())

    rows = []

    for c in [f"share_{t}" for t in TYPES] + ["pit"] + [f"dcr_p{q}" for q in (10, 50, 90)]:
        med, lo, hi = median_ci(diff[c])
        rows.append(dict(measure = c, median = med, ci_low = lo, ci_high = hi, negative = int((diff[c] < 0).sum()),
                         zero = int((diff[c] == 0).sum()), positive = int((diff[c] > 0).sum())))

    print(pd.DataFrame(rows).round(4).to_csv(index = False))


if __name__ == "__main__":
    dm, diff = load()
    figure(dm, diff)
    report(dm, diff)