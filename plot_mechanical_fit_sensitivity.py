"""How each objective term depends on each fitted parameter (v3 mechanical fit).

    python plot_mechanical_fit_sensitivity.py
    python plot_mechanical_fit_sensitivity.py --tag "" --out somewhere/fig

PANEL A -- a sensitivity heatmap. Rows are the six stage terms (roundness,
ablation area, shrinkage; E17.5 and P0), columns the three fitted parameters
(alpha_HC, gamma_SC, R_gamma = gamma_HC / gamma_SC). Each cell is the share of
the variance of log10(chi^2) across the COARSE grid that the parameter explains
on its own (first-order main effect). Beneath it, in small type, the TOTAL effect
(1 - the variance that remains when the parameter is averaged out): a total much
larger than the main effect means the parameter acts through an interaction.

The coarse grid is a full 5 x 5 x 5 factorial, so both indices are exact (no
sampling). gamma_SC is entered as its fractional level (1/3 ... 5/3 of the
pattern's gamma_SC_bar, the grid's own axis), because the absolute gamma_SC values
differ between (alpha_HC, R_gamma) cells. The variance is taken on log10(chi^2):
chi^2 spans six orders of magnitude (a rejected shrinkage is scored 1e6) and the
raw variance would simply report where the worst points are.

PANEL B -- profiles. One panel per (term, parameter): every simulated grid point,
coarse and fine, as a faint dot (chi^2 of that term, log axis), the PROFILE (the
lowest chi^2 reachable at each value of the parameter, whatever the other two do)
as a line, and the best (E17.5, P0) pair as a ring. A sharp minimum is a profile
that dips and rises again; a flat valley is a profile that stays low over a range.
The dotted line is chi^2 = 1, the model one SEM from the experiment.

Both panels read ``grid_fit_mechanics_v3_scores<tag>.json`` (per-point chi^2 per
term) and the coarse-grid record beside it. ``--tag`` picks the fit: "_gn" (default, dimensionless Gamma~) or "_ssnear"
(default) or "" (the first, whole-sheet ablation rule).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

MECH_FIT_DIR = r"D:\Kasirer\model_results\mechanical_parameters_fit"
STAGES = ("E17.5", "P0")
TERMS = [("roundness_ratio", "Roundness ratio"),
         ("ablation_ratio", "Ablation area ratio"),
         ("shrinkage", "Shrinkage")]
PARAMS = [("alphaHC", r"$\tilde\alpha_{HC}$"),
          ("gammaSC", r"$\tilde\Gamma_{SC}$"),
          ("R_gamma", r"$R_\Gamma=\tilde\Gamma_{HC}/\tilde\Gamma_{SC}$")]
# Parameter columns in the order of the terms, so the dominant cells of panel A
# lie on the diagonal: roundness <- R_gamma, ablation area <- alpha_HC,
# shrinkage <- gamma_SC (indices into PARAMS / the factorial's axes).
COLUMN_ORDER = [2, 0, 1]
DIAGONAL = list(zip(range(3), COLUMN_ORDER))     # (term index, PARAMS index)
# one colour AND one marker per stage, so the stages never rest on colour alone
STAGE_STYLE = {"E17.5": dict(colour="#1b9e77", marker="o"),
               "P0": dict(colour="#d95f02", marker="^")}
CHI2_FLOOR = 1e-4          # display floor of the log axis
N_BINS = 14                # bins for the continuous gamma_SC profile


def _parse(key):
    """alphaHC, the stiffness value and R_gamma of a point key. The value is
    gamma_SC in the raw-units fits (key ``gSC=``) and Gamma~_SC in the
    dimensionless one (``gT=``); both are kept under ``gammaSC``."""
    a, g, r = (float(x.split("=")[1]) for x in key.split("|"))
    return dict(alphaHC=a, gammaSC=g, R_gamma=r)


def _node(a, g, r):
    return (round(a, 6), round(g, 8), round(r, 6))


def load(tag, results_dir=MECH_FIT_DIR):
    with open(os.path.join(results_dir,
                           "grid_fit_mechanics_v3_scores%s.json" % tag)) as fh:
        scores = json.load(fh)
    out = {}
    for stage in STAGES:
        with open(os.path.join(results_dir, "grid_fit_mechanics_v3_grid_%s%s.json"
                               % (stage, tag))) as fh:
            grid = json.load(fh)
        # the reference each fractional level multiplies, per (alpha_HC, R_gamma)
        refs = {(b["alphaHC"], b["R_gamma"]):
                b.get("gammaTilde_ref", b.get("gammaSC_bar"))
                for b in grid["bars"]}
        fractions = np.array(grid["fractions"])
        pts = []
        for key, rec in scores["per_stage"][stage].items():
            p = _parse(key)
            p["key"] = key
            p.update({t: rec["terms"][t] for t, _ in TERMS})
            pts.append(p)
        coarse_nodes = {_node(q["alphaHC"], q.get("gammaTilde", q.get("gammaSC")),
                              q["R_gamma"]) for q in grid["points"]}
        coarse = [p for p in pts
                  if _node(p["alphaHC"], p["gammaSC"], p["R_gamma"]) in coarse_nodes]
        for p in coarse:
            # the grid's own fraction of the reference (the value is rounded, so
            # snap to the nearest level rather than compare floats)
            ratio = p["gammaSC"] / refs[(p["alphaHC"], p["R_gamma"])]
            p["level"] = float(fractions[np.argmin(np.abs(fractions - ratio))])
        out[stage] = dict(points=pts, coarse=coarse, refs=refs)
    best = scores["ranked_pairs"][0]
    return out, best


def factorial(coarse, term):
    """log10(chi^2) of the coarse grid as a 5 x 5 x 5 array [alpha, gamma, R]."""
    a_vals = sorted({p["alphaHC"] for p in coarse})
    r_vals = sorted({p["R_gamma"] for p in coarse})
    g_levels = sorted({round(p["level"], 4) for p in coarse})
    y = np.full((len(a_vals), len(g_levels), len(r_vals)), np.nan)
    for p in coarse:
        y[a_vals.index(p["alphaHC"]), g_levels.index(round(p["level"], 4)),
          r_vals.index(p["R_gamma"])] = np.log10(max(p[term], CHI2_FLOOR))
    if np.isnan(y).any():
        raise SystemExit("the coarse grid is not a full factorial (%d holes)"
                         % np.isnan(y).sum())
    return y


def sensitivity(y):
    """Exact first-order and total variance fractions of a full factorial."""
    total = y.var()
    out = []
    for axis in range(3):
        others = tuple(i for i in range(3) if i != axis)
        main = y.mean(axis=others).var() / total          # Var(E[y | x_i])
        # E[y | x_-i]: average over axis i only; its variance is what the
        # other two parameters explain, so the rest is parameter i's total
        tot = 1.0 - y.mean(axis=axis).var() / total
        out.append((main, tot))
    return out


def profile(xs, ys, continuous):
    """Lowest value at each parameter value (binned if the axis is continuous)."""
    xs, ys = np.asarray(xs), np.asarray(ys)
    if continuous:
        edges = np.linspace(xs.min(), xs.max(), N_BINS + 1)
        which = np.clip(np.digitize(xs, edges) - 1, 0, N_BINS - 1)
    else:
        vals = np.unique(np.round(xs, 6))
        which = np.searchsorted(vals, np.round(xs, 6))
    px, py = [], []
    for b in np.unique(which):
        m = which == b
        px.append(xs[m][np.argmin(ys[m])] if continuous else xs[m].mean())
        py.append(ys[m].min())
    order = np.argsort(px)
    return np.array(px)[order], np.array(py)[order]


def panel_a(ax, data):
    rows, labels = [], []
    for stage in STAGES:
        for term, tname in TERMS:
            rows.append(sensitivity(factorial(data[stage]["coarse"], term)))
            labels.append("%s  %s" % (tname, stage))
    main = np.array([[m for m, _ in r] for r in rows])[:, COLUMN_ORDER]
    total = np.array([[t for _, t in r] for r in rows])[:, COLUMN_ORDER]
    im = ax.imshow(main, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(main.shape[0]):
        for j in range(main.shape[1]):
            dark = main[i, j] > 0.55
            ax.text(j, i - 0.12, "%.2f" % main[i, j], ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if dark else "#222222")
            ax.text(j, i + 0.27, "total %.2f" % total[i, j], ha="center",
                    va="center", fontsize=7.5,
                    color="white" if dark else "#555555")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels([PARAMS[k][1] for k in COLUMN_ORDER], fontsize=11)
    ax.xaxis.tick_top()
    ax.axhline(2.5, color="white", linewidth=4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im, main, total, labels


def panel_b(fig, gs, data, best):
    """Profiles on the diagonal only: each term against the parameter that
    drives it (roundness - R_gamma, ablation area - alpha_HC, shrinkage -
    gamma_SC), one panel each."""
    axes = []
    for k, (ti, pi) in enumerate(DIAGONAL):
        term, tname = TERMS[ti]
        par, plabel = PARAMS[pi]
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if k else None)
        axes.append(ax)
        for stage in STAGES:
            st = STAGE_STYLE[stage]
            pts = data[stage]["points"]
            xs = [p[par] for p in pts]
            ys = [max(p[term], CHI2_FLOOR) for p in pts]
            ax.scatter(xs, ys, s=7, color=st["colour"], alpha=0.22,
                       marker=st["marker"], linewidths=0, zorder=2)
            # the line is the COARSE grid only: the fine grid exists just
            # around the best point, so profiling over it would compare
            # different sets of points at different parameter values
            cp = data[stage]["coarse"]
            px, py = profile([p[par] for p in cp],
                             [max(p[term], CHI2_FLOOR) for p in cp],
                             continuous=(par == "gammaSC"))
            ax.plot(px, py, color=st["colour"], linewidth=1.8, zorder=3,
                    marker=st["marker"], markersize=4, label=stage)
            bp = _parse(best[stage])
            bv = max(next(p[term] for p in pts if p["key"] == best[stage]),
                     CHI2_FLOOR)
            ax.scatter([bp[par]], [bv], s=90, facecolors="none",
                       edgecolors="black", linewidths=1.4, zorder=4)
        ax.axhline(1.0, color="0.45", linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_ylim(CHI2_FLOOR * 0.6, 3e6)
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.tick_params(labelsize=9)
        ax.set_title(tname, fontsize=11)
        ax.set_xlabel(plabel, fontsize=11)
        if k == 0:
            ax.set_ylabel(r"$\chi^2$ of the term", fontsize=10)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    return axes


DELTA_LEVELS = (1.0, 4.0)      # chi^2 above a term's own minimum


def valley_fractions(coarse, term):
    """Fraction of the coarse grid within each DELTA of the term's best value."""
    c = np.array([p[term] for p in coarse])
    return [float(np.mean(c <= c.min() + d)) for d in DELTA_LEVELS], float(c.min())


def panel_c(fig, gs, data):
    """Valley width: a bar per (term, stage) and the cumulative curve behind it."""
    ax = fig.add_subplot(gs[0, 0])
    x0 = np.arange(len(TERMS))
    for k, stage in enumerate(STAGES):
        st = STAGE_STYLE[stage]
        for m, (d, alpha) in enumerate(zip(DELTA_LEVELS, (1.0, 0.45))):
            vals = [valley_fractions(data[stage]["coarse"], t)[0][m]
                    for t, _ in TERMS]
            xs = x0 + (k - 0.5) * 0.38
            ax.bar(xs, vals, width=0.34, color=st["colour"], alpha=alpha,
                   edgecolor=st["colour"], linewidth=0.8, zorder=3 - m,
                   label=r"%s, $\Delta\chi^2\leq%g$" % (stage, d))
    ax.set_xticks(x0)
    ax.set_xticklabels([n.replace(" ratio", "\nratio") for _, n in TERMS], fontsize=8.5)
    ax.set_ylabel("fraction of the coarse grid\nwithin " r"$\Delta\chi^2$ of the best",
                  fontsize=9)
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    for i, (term, tname) in enumerate(TERMS):
        axc = fig.add_subplot(gs[0, i + 1], sharey=ax)
        for stage in STAGES:
            st = STAGE_STYLE[stage]
            c = np.sort([p[term] for p in data[stage]["coarse"]])
            axc.step(np.maximum(c - c[0], 1e-3), np.arange(1, len(c) + 1) / len(c),
                     where="post", color=st["colour"], linewidth=1.8)
        axc.set_xscale("log")
        axc.set_xlim(1e-2, 1e5)
        axc.set_xticks([1e-2, 1, 1e2, 1e4])
        for d in DELTA_LEVELS:
            axc.axvline(d, color="0.6", linestyle=":", linewidth=1)
        axc.set_title(tname, fontsize=9.5)
        axc.set_xlabel(r"$\Delta\chi^2$ above the best", fontsize=8.5)
        axc.tick_params(labelsize=8.5)
        plt.setp(axc.get_yticklabels(), visible=False)
        for s in ("top", "right"):
            axc.spines[s].set_visible(False)


def main():
    ap =argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="_gn",
                    help='which v3 fit: "_gn" (default, dimensionless Gamma~), "_ssnear" or ""')
    ap.add_argument("--out", default=None,
                    help="output stem; both .png and .svg are written")
    a = ap.parse_args()

    data, best = load(a.tag)
    for stage in STAGES:
        print("%s: %d points (%d coarse); best %s" % (
            stage, len(data[stage]["points"]), len(data[stage]["coarse"]),
            best[stage]))

    def save(fig, letter):
        stem = os.path.splitext(a.out or os.path.join(
            MECH_FIT_DIR, "figures", "sensitivity_panel%s" % letter,
            "mechanical_fit_sensitivity%s" % a.tag))[0]
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        for ext in ("png", "svg"):
            fig.savefig("%s_panel%s.%s" % (stem, letter, ext), dpi=200,
                        bbox_inches="tight")
            print("wrote %s_panel%s.%s" % (stem, letter, ext))
        plt.close(fig)

    # --- panel A ---------------------------------------------------------
    fig = plt.figure(figsize=(8.5, 6.6))
    ax_a = fig.add_subplot(111)
    _im, main, total, labels = panel_a(ax_a, data)
    ax_a.set_title("Share of the variance of log10 $\\chi^2$ explained by each "
                   "parameter alone\n(coarse grid; total effect beneath)",
                   fontsize=10, pad=34)
    save(fig, "A")

    # --- panel B ---------------------------------------------------------
    fig = plt.figure(figsize=(10.5, 4.3))
    gs = fig.add_gridspec(1, 3, wspace=0.06, left=0.08, right=0.98,
                          top=0.76, bottom=0.2)
    axes_b = panel_b(fig, gs, data, best)
    h, l = axes_b[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.98, 1.02))
    fig.text(0.08, 0.975, r"Best $\chi^2$ reachable at each parameter value "
             "(line: coarse grid); all simulated points (dots);\n"
             r"best pair (ring); dotted line: $\chi^2=1$",
             fontsize=8.5, va="top")
    save(fig, "B")

    # --- panel C ---------------------------------------------------------
    fig = plt.figure(figsize=(10.5, 3.9))
    gs = fig.add_gridspec(1, 4, wspace=0.12, width_ratios=[1.25, 1, 1, 1],
                          left=0.08, right=0.98, top=0.86, bottom=0.2)
    panel_c(fig, gs, data)
    h, l = fig.axes[1].get_legend_handles_labels()
    fig.suptitle("Valley width: share of the coarse grid within "
                 r"$\Delta\chi^2$ of each term's best (left); cumulative curves (right)",
                 fontsize=9.5, x=0.08, ha="left", y=0.99)
    save(fig, "C")

    print("\nvalley width: fraction of the coarse grid within d chi^2 of the best")
    for stage in STAGES:
        for t, _n in TERMS:
            f, mn = valley_fractions(data[stage]["coarse"], t)
            print("  %-5s %-16s min %.3g  <=1: %.2f  <=4: %.2f"
                  % (stage, t, mn, f[0], f[1]))
    print("\nmain effects, columns = %s (rows: %s)"
          % (", ".join(PARAMS[k][0] for k in COLUMN_ORDER), ", ".join(labels)))
    print(np.round(main, 2))
    print("total effects")
    print(np.round(total, 2))


if __name__ == "__main__":
    main()
