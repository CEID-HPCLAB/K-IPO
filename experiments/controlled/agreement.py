import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from utils import OUT, ci

GEN = {"smotenc": ("SMOTE-NC", "#2a78d6", "o"), "smotewb": ("SMOTEWB", "#eb6834", "s"),
       "gaussian_copula": ("Gaussian Copula", "#1baf7a", "D"), "ctgan": ("CTGAN", "#eda100", "^"),
       "tvae": ("TVAE", "#e87ba4", "v"), "tabddpm": ("TabDDPM", "#008300", "X")}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
SHADE = "#f0efea"
LABEL = {1: "towards", 0: "no clear change", -1: "away"}

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})


def summarise():
    key = ["condition", "model", "seed"]
    ev = pd.read_csv(os.path.join(OUT, "comparison.csv"))
    orig = pd.read_csv(os.path.join(OUT, "raw.csv")).rename(columns = {"tau": "tau_original", "tv": "tv_original"})

    w = ev.pivot_table(index = key + ["generator"], columns = "arm", values = ["tau", "tv"]).reset_index()
    w.columns = ["_".join(c for c in col if c) for col in w.columns]
    w = w.merge(orig, on = key, validate = "many_to_one")

    rows = []

    for (c, m, g), s in w.groupby(["condition", "model", "generator"]):
        r = dict(condition = c, model = m, generator = g)

        for name, d in (("tv_unc_vs_orig", s.tv_original - s.tv_unconstrained), ("tv_kipo_vs_orig", s.tv_original - s.tv_kipo),
                        ("tv_kipo_vs_unc", s.tv_unconstrained - s.tv_kipo),
                        ("tau_unc_vs_orig", s.tau_unconstrained - s.tau_original),
                        ("tau_kipo_vs_orig", s.tau_kipo - s.tau_original), ("tau_kipo_vs_unc", s.tau_kipo - s.tau_unconstrained)):
            mm, lo, hi = ci(d)
            r.update({name: mm, f"{name}_lo": lo, f"{name}_dir": 1 if lo > 0 else -1 if hi < 0 else 0})

        r["tau_identical"] = bool((s.tau_kipo == s.tau_unconstrained).all())
        rows.append(r)

    return pd.DataFrame(rows)


def report(o):
    for meas in ("tv", "tau"):
        print(f"{meas}: unconstrained vs none,combinations,K-IPO vs none")

        for d in (1, 0, -1):
            s = o[o[f"{meas}_unc_vs_orig_dir"] == d]
            k = s[f"{meas}_kipo_vs_orig_dir"].map(LABEL).value_counts()
            print(f"{LABEL[d]},{len(s)}," + "; ".join(f"{v} {n}" for n, v in k.items()))

        print()

    away = o[o.tv_unc_vs_orig_dir == -1]
    print(f"tv away from the truth,{len(away)},kipo lower tv,{int((away.tv_kipo_vs_unc > 0).sum())},"
          f"ci excludes 0,{int((away.tv_kipo_vs_unc_lo > 0).sum())}")

    rest = o[o.tau_kipo_vs_unc_dir == 0]
    print(f"kipo vs unconstrained,tv better,{int((o.tv_kipo_vs_unc_dir == 1).sum())},tv worse,{int((o.tv_kipo_vs_unc_dir == -1).sum())},"
          f"tau better,{int((o.tau_kipo_vs_unc_dir == 1).sum())},tau worse,{int((o.tau_kipo_vs_unc_dir == -1).sum())},"
          f"tau identical,{int(rest.tau_identical.sum())},tau inconclusive,{int((~rest.tau_identical).sum())}")


def panel(ax, o, m, lim, ticks, title, quantity):
    x, y, d = f"{m}_unc_vs_orig", f"{m}_kipo_vs_orig", f"{m}_kipo_vs_unc_dir"
    lo, hi = lim
    r = hi - lo
    t = np.array([lo, hi])

    ax.fill_between(t, t, hi, color = SHADE, zorder = 0, lw = 0)
    ax.plot(t, t, ls = (0, (4, 3)), lw = 0.9, color = INK2, zorder = 1)
    ax.axhline(0, lw = 0.6, color = GRID, zorder = 1)
    ax.axvline(0, lw = 0.6, color = GRID, zorder = 1)

    for g, (lab, col, mk) in GEN.items():
        s = o[o.generator == g]
        clear = s[d] != 0
        ax.scatter(s.loc[clear, x], s.loc[clear, y], s = 30, marker = mk, color = col, edgecolor = "white", linewidth = 0.7,
                   zorder = 4)
        ax.scatter(s.loc[~clear, x], s.loc[~clear, y], s = 26, marker = mk, facecolor = "white", edgecolor = col,
                   linewidth = 1.1, zorder = 3)

    ax.text(lo + 0.03 * r, hi - 0.03 * r, "K-IPO closer to the ground truth\nthan unconstrained oversampling", fontsize = 8,
            color = INK2, va = "top")
    ax.text(hi - 0.02 * r, lo + 0.03 * r, "K-IPO further from the ground truth\nthan unconstrained oversampling",
            fontsize = 8, color = INK2, ha = "right", va = "bottom")
    ax.text(0.5, -0.235, title, transform = ax.transAxes, ha = "center", va = "top", fontsize = 12, color = INK,
            fontfamily = "DejaVu Sans")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Unconstrained oversampling:\n{quantity}", color = INK)
    ax.set_ylabel(f"K-IPO: {quantity}", color = INK)
    ax.tick_params(colors = INK2, length = 2.5, width = 0.6)

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
        ax.spines[sp].set_linewidth(0.8)


def figure(o):
    fig, axes = plt.subplots(1, 2, figsize = (7.2, 4.2))

    panel(axes[0], o, "tv", (-0.42, 0.08), np.arange(-0.4, 0.05, 0.1), "(a) Importance weights", "reduction in TV distance")
    panel(axes[1], o, "tau", (-0.56, 0.28), np.arange(-0.5, 0.25, 0.1), "(b) Importance ranking", r"change in Kendall's $\tau$")

    h = [Line2D([], [], ls = "", marker = mk, color = col, markeredgecolor = "white", markersize = 6.5, label = lab)
         for lab, col, mk in GEN.values()]
    h += [Line2D([], [], ls = "", marker = "o", color = INK2, markersize = 6, label = "K-IPO vs unconstrained: 95% CI excludes 0"),
          Line2D([], [], ls = "", marker = "o", markerfacecolor = "white", markeredgecolor = INK2, markeredgewidth = 1.1,
                 markersize = 5.5, label = "K-IPO vs unconstrained: 95% CI includes 0")]

    fig.legend(handles = h, loc = "upper center", bbox_to_anchor = (0.5, 1.0), ncol = 4, frameon = False, fontsize = 8.5,
               handletextpad = 0.3, columnspacing = 1.4, borderaxespad = 0.2)
    fig.subplots_adjust(left = 0.08, right = 0.99, top = 0.925, bottom = 0.15, wspace = 0.3)
    
    for ext in ("pdf", "png"):
        path = os.path.join(OUT, "figures", ext)
        os.makedirs(path, exist_ok = True)

        fig.savefig(os.path.join(path, f"comparison.{ext}"), dpi = 300, facecolor = "white", bbox_inches = "tight", pad_inches = 0.03)


if __name__ == "__main__":
    o = summarise()
    report(o)
    figure(o)