"""The three mechanical fit observables at the best-fitting parameters (v3 fit).

    python plot_mechanics_fit_violin.py
    python plot_mechanics_fit_violin.py --tag "" --zero-baseline --out somewhere/fig

Three panels, one per term the mechanical fit was scored on, sharing an x axis of
model and experiment side by side for each stage. Styling follows
plot_neighbor_pairs.py: the star is the mean and the whisker the SEM, models are
violins, and an experiment is a bar unless it has at least VIOLIN_MIN_N repeats --
the two ratios rest on 2-3 movies, too few for a kernel density to mean anything,
while shrinkage has 14 cut discs and gets a violin like the models.

WHICH MODEL. The v3 grid fit (grid_fit_mechanics_v3.py) writes
``grid_fit_mechanics_v3_scores<tag>.json``; its top-ranked (E17.5, P0) pair is
the best fit, and each stage's violin is that point's own simulations -- one per
initial array. ``--tag`` picks the fit: "_gn" (default; dimensionless Gamma~ fit; ablation judged near
the ablated cells) or "" (the first, whole-sheet rule).

SHRINKAGE is drawn as a percentage, 100 * (1 - lambda), the way the experiment
reports it, with lambda = sqrt(lambda^2) per simulation (Eq. 31). A simulation
with lambda^2 <= 0 has no shrinkage minimum and is left out of the violin; the
fit scores such a point worst-case, so none occurs at a best point.

THE AXES START AT THE DATA, NOT AT ZERO. Two of the three terms are HC-over-SC
ratios, where the meaningful reference is 1 (hair cells and support cells
behaving alike), not 0. --zero-baseline restores a zero origin.

A NOTE ON THE ERROR BARS. The fit's chi^2 divides by the experimental SEM AND the
model SEM added in quadrature (mechanics_scoring.chi2); the whiskers drawn here are
each group's own SEM over its arrays or repeats.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MultipleLocator
import numpy as np
import pandas as pd

from plot_neighbor_pairs import (STYLE, STYLE_LABEL, POINT_SIZE, POINT_COLOUR,
                                 MEAN_MARKERSIZE, HATCH, STAGE_STYLE, _mean_sem, _draw,
                                 _x, _tight_limits)

# (term, model column in mechanics_runs, y label, y tick step) top to bottom
TERMS = [("roundness_ratio", "roundness_ratio_mean",
          "HC : SC roundness ratio", [1.2, 1.3, 1.4]),
         ("ablation_ratio", "ablation_ratio_mean",
          "HC : SC area change ratio\nnear the ablation", 0.1),
         ("shrinkage", "shrinkage",
          "linear shrinkage of a cut disc (%)", [5, 10, 15, 20])]
# (stage, kind, label) left to right; _x adds BLOCK_GAP to the P0 pair
SOURCES = [("E17.5", "model", "model\nE17.5"),
           ("E17.5", "exp", "experiment\nE17.5"),
           ("P0", "model", "model\nP0"),
           ("P0", "exp", "experiment\nP0")]
# an experimental group this size or larger is drawn as a violin rather than a
# bar: below it the kernel density would be drawing a curve through noise
VIOLIN_MIN_N = 10
# Extra headroom above the data, as a fraction of the already padded range.
# _tight_limits pads both ends equally, which with hspace=0 leaves the tallest
# point of a panel almost touching the frame it shares with the panel above.
TOP_PAD = 0.15


MECH_FIT_DIR = r"D:\Kasirer\model_results\mechanical_parameters_fit"
# one folder per figure, holding every version of it
FIGURE_DIR = os.path.join(MECH_FIT_DIR, "figures", "mechanics_fit_violin")


def _experiment_values(stage):
    """The per-repeat experimental values of each term (as the fit averages them);
    shrinkage in percent."""
    from post_processing import load_experimental_results
    from mechanics_scoring import _EXPERIMENTAL_TYPE
    out = {}
    for term, exp_type in _EXPERIMENTAL_TYPE.items():
        arrays = [np.asarray(a, float)
                  for a in load_experimental_results(stage, exp_type)]
        out[term] = np.array([a[np.isfinite(a)].mean() for a in arrays
                              if np.isfinite(a).any()])
    out["shrinkage"] = np.array(
        [float(np.asarray(a, float).mean())
         for a in load_experimental_results(stage, "cut shrinkage")])
    return out


def _model_values(sims):
    """Per-array values of the three terms from a point's simulations."""
    ok = [r for r in sims if not r.get("failed")]
    lam_sq = np.array([r["lambda_squared"] if r.get("lambda_squared") is not None
                       else np.nan for r in ok], float)
    return {"roundness_ratio": np.array([r["roundness_ratio"] for r in ok
                                         if r.get("roundness_ratio") is not None]),
            "ablation_ratio": np.array([r["ablation_ratio"] for r in ok
                                        if r.get("ablation_ratio") is not None]),
            "shrinkage": 100 * (1 - np.sqrt(lam_sq[lam_sq > 0]))}


def gather(tag="_gn", results_dir=MECH_FIT_DIR):
    with open(os.path.join(results_dir,
                           "grid_fit_mechanics_v3_scores%s.json" % tag)) as fh:
        scores = json.load(fh)
    best = scores["ranked_pairs"][0]
    chosen = {}
    for stage in ("E17.5", "P0"):
        key = best[stage]
        chosen[stage] = (key, scores["simulations"][stage][key],
                         dict(zip(("terms", "J"), (best["terms_" + stage],
                                                   best["J_" + stage]))))
    exp = {s: _experiment_values(s) for s in chosen}

    out = []
    for i, (stage, kind, label) in enumerate(SOURCES):
        key, sims, _score = chosen[stage]
        model = _model_values(sims)
        for term, _col, _ylabel, _step in TERMS:
            v = exp[stage][term] if kind == "exp" else model[term]
            m, s = _mean_sem(v)
            face, edge = STAGE_STYLE[stage]
            hatch = HATCH["mech"] if kind == "model" else HATCH["exp"]
            # The shrinkage experiment has 14 cut discs -- enough for a density,
            # unlike the 2-3 movies behind the two ratios -- so it is drawn like
            # a model, violin and small points.
            violin = kind == "model" or len(v) >= VIOLIN_MIN_N
            out.append(dict(index=i, stage=stage, kind=kind, label=label,
                            pair=term, face=face, edge=edge, mean=m, sem=s,
                            per_unit=v, per_run=v, n_units=len(v), hatch=hatch,
                            as_violin=violin,
                            point_size=POINT_SIZE["model"],
                            unit="movies/repeats" if kind == "exp" else "arrays",
                            n_runs=len(v)))
    return out, chosen, best


_stress_limits = (0, 1)


def _draw_stress(ax, best, chosen, points="run", seed=0, mean_markersize=MEAN_MARKERSIZE):
    """The stress term: E17.5 stress over the P0 MEAN stress, which is what the
    fit scores (the absolute stress is only known over an unknown viscosity).
    Each model array / experimental disc of E17.5 is divided by its own
    source's P0 mean, so the violin is the spread of the numerator. The star is
    the ratio of stage means and the whisker its propagated SEM (as in the fit,
    not the SEM of the individual ratios)."""
    global _stress_limits
    import pandas as pd
    from mechanics_scoring import (ratio_sem, record_stress, STRESS_COLUMN)
    from post_processing import resolve_circular_ablation_file
    with open(os.path.join(MECH_FIT_DIR, "grid_fit_mechanics_v3_scores%s.json"
                           % _stress_tag)) as fh:
        sc = json.load(fh)

    def model(stage):
        return np.array([record_stress(r) for r in chosen[stage][1]
                         if not r.get("failed") and r.get("stress") is not None])
    table = pd.read_excel(resolve_circular_ablation_file(),
                          sheet_name="Overall data")

    def exp(stage):
        return pd.to_numeric(table[table["Stage"] == stage][STRESS_COLUMN],
                             errors="coerce").dropna().to_numpy(float)
    rows = []
    for i, (kind, label, get) in enumerate([("model", "model", model),
                                            ("exp", "experiment", exp)]):
        e, p = get("E17.5"), get("P0")
        (m, s) = ratio_sem(e.mean(), e.std(ddof=1) / np.sqrt(len(e)),
                           p.mean(), p.std(ddof=1) / np.sqrt(len(p)))
        v = e / p.mean()
        face, edge = "white", "black"
        rows.append(dict(index=i, stage="E17.5", kind=kind, label=label,
                         pair="stress", face=face, edge=edge, mean=m, sem=s,
                         per_unit=v, per_run=v, n_units=len(v), as_violin=True,
                         hatch=HATCH["mech"] if kind == "model" else HATCH["exp"],
                         point_size=POINT_SIZE["model"], n_runs=len(v),
                         unit="arrays" if kind == "model" else "discs"))
        print("  stress ratio E17.5/P0  %-10s %.3f +- %.3f  (n=%d E17.5, %d P0)"
              % (label, m, s, len(e), len(p)))
    _draw(ax, rows, "stress", points, np.random.default_rng(seed),
          mean_markersize=mean_markersize)
    ax.set_xticks([_x(i, "E17.5") for i in (0, 1)])
    ax.set_xticklabels(["model", "experiment"], fontsize=9.5)
    ax.set_xlim(_x(0, "E17.5") - 0.75, _x(1, "E17.5") + 0.75)
    ax.set_ylabel("stress, E17.5 / P0 mean", fontsize=10)
    lo, hi = _tight_limits(rows, "stress")
    _stress_limits = (lo, hi + 0.1 * (hi - lo))


_stress_tag = "_gn"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zero-baseline", action="store_true",
                    help="start each panel at 0 instead of at its data")
    ap.add_argument("--points", choices=("run", "array", "none"), default="run",
                    help="one point per run; for this figure a run IS an array")
    ap.add_argument("--exp-no-bar", dest="exp_no_bar", action="store_true",
                    help="draw the experiment as star + SEM + points only, with no bar behind them")
    ap.add_argument("--bare", action="store_true",
                    help="no title, legend, axis labels or x tick labels")
    ap.add_argument("--mean-markersize", type=float, default=MEAN_MARKERSIZE)
    ap.add_argument("--top-pad", type=float, default=TOP_PAD,
                    help="extra space above the data in each panel, as a"
                         " fraction of its range (default %g)" % TOP_PAD)
    ap.add_argument("--out", default=None,
                    help="output path; the extension is ignored, both .png and"
                         " .svg are written")
    ap.add_argument("--tag", default="_gn",
                    help='which v3 fit: "_gn" (default), "_ssnear" or ""')
    ap.add_argument("--seed", type=int, default=0, help="jitter seed")
    a = ap.parse_args()

    global _stress_tag
    _stress_tag = a.tag
    data, chosen, best = gather(a.tag)
    if a.exp_no_bar:
        # only the rows that would be BARS lose their shape; the shrinkage
        # experiment has 14 repeats and keeps its violin
        for d in data:
            if d["kind"] == "exp" and not d.get("as_violin", False):
                d["draw_shape"] = False

    for stage, (key, sims, score) in chosen.items():
        print("  %s best point %s: J = %.3f = %s  (%d simulation(s))"
              % (stage, key, score["J"],
                 " + ".join("%.3f" % score["terms"][t] for t, _c, _l, _s in TERMS),
                 len(sims)))
    print("  chi^2 of the stress term: %.3f; J_mech = %.3f"
          % (best["chi2_stress"], best["J_mech"]))
    print("\n  %-22s %-6s %-11s %8s %8s %5s"
          % ("term", "stage", "source", "mean", "SEM", "n"))
    for d in data:
        print("  %-22s %-6s %-11s %8.3f %8.3f %5d"
              % (d["pair"], d["stage"], d["kind"], d["mean"], d["sem"],
                 d["n_units"]))

    # three stacked panels sharing the model/experiment x axis, then a gap and
    # the stress panel, which has an x axis of its own (one ratio, not per stage)
    fig = plt.figure(figsize=(8.5, 11.5))
    gs = fig.add_gridspec(5, 1, hspace=0, height_ratios=[1, 1, 1, 0.32, 0.8])
    axes = [fig.add_subplot(gs[0])]
    axes += [fig.add_subplot(gs[i], sharex=axes[0]) for i in (1, 2)]
    ax_stress = fig.add_subplot(gs[4])
    for ax, (term, _col, ylabel, step) in zip(axes, TERMS):
        _draw(ax, data, term, a.points, np.random.default_rng(a.seed),
              mean_markersize=a.mean_markersize)
        ax.set_ylabel(ylabel, fontsize=10)
        # one tick per TERMS step, so the three panels are not each labelled at
        # whatever resolution matplotlib picked for their very different ranges
        ax.yaxis.set_major_locator(FixedLocator(step) if isinstance(step, list)
                                   else MultipleLocator(step))
        lo, hi = _tight_limits(data, term)
        hi += a.top_pad * (hi - lo)
        ax.set_ylim(0 if a.zero_baseline else lo, hi)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", bottom=False)

    axis = axes[-1]
    axis.set_xticks([_x(i, s[0]) for i, s in enumerate(SOURCES)])
    axis.set_xticklabels([s[2] for s in SOURCES], fontsize=9.5)
    axis.set_xlim(_x(0, SOURCES[0][0]) - 0.75,
                  _x(len(SOURCES) - 1, SOURCES[-1][0]) + 0.75)

    _draw_stress(ax_stress, best, chosen, a.points, a.seed, a.mean_markersize)
    ax_stress.set_ylim(*_stress_limits)

    # colour = stage, hatch = source (experiment blank, mechanics-only model '|')
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=STAGE_STYLE[s][0],
                             edgecolor=STAGE_STYLE[s][1], linewidth=1.6)
               for s in ("E17.5", "P0")]
    names = ["E17.5", "P0"]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white",
                              edgecolor="black", linewidth=1.2),
                plt.Rectangle((0, 0), 1, 1, facecolor="white",
                              edgecolor="black", linewidth=1.2,
                              hatch=HATCH["mech"] * 2)]
    names += ["experiment", "model (mechanics only)"]
    if a.points != "none":
        handles.append(plt.Line2D([], [], marker=".", linestyle="none",
                                  color=POINT_COLOUR, alpha=0.8,
                                  markersize=np.sqrt(POINT_SIZE["model"]) * 1.8))
        names.append("one array / repeat")
    if a.bare:
        # no title, legend, axis labels or x tick labels: the numeric y ticks
        # and the data only, for labelling in a layout program
        for ax in list(axes) + [ax_stress]:
            ax.set_ylabel("")
            ax.set_xticklabels([])
        fig.subplots_adjust(left=0.08, right=0.98, top=0.99, bottom=0.02)
    else:
        fig.legend(handles, names, frameon=False, fontsize=9, ncol=3,
                   loc="lower center", bbox_to_anchor=(0.5, 0.005))
        fig.suptitle("Mechanical fit at the best-fitting parameters"
                     "  (star = mean, whisker = SEM)", fontsize=11.5, y=0.985)
        fig.subplots_adjust(left=0.145, right=0.98, top=0.96, bottom=0.12)

    suffix = ("_nobar" if a.exp_no_bar else "") + ("_bare" if a.bare else "")
    stem = os.path.splitext(a.out or os.path.join(
        FIGURE_DIR, "mechanics_fit_violin_v3%s%s" % (a.tag, suffix)))[0]
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig("%s.%s" % (stem, ext), dpi=200)
        print("\nwrote %s.%s" % (stem, ext))


if __name__ == "__main__":
    main()
