"""The pT range from the pT = 0 runs: dimensionless stress by cell class.

    python pt_stress_by_class.py                       # pT = 0, all arrays
    python pt_stress_by_class.py --every 0.5 --tag _x  # finer sampling, tagged fit

The mechanosensitive gate multiplies Delta production by an increasing Hill
function of the cell's DIMENSIONLESS face stress (sum T l / (alpha_SC L0^4)),
half-max at pT, exponent ``HILL_EXPONENT`` -- so cells BELOW pT are the ones
held down. The aim (decided 2026-11-30) is a pT that depresses Delta in
support cells with NO hair-cell neighbour only. This reads the pT = 0 runs'
compact records over each run's scoring window [t0, t0 + 40] and splits every
cell of every sampled cycle into four classes:

    SC0   support cell, no HC neighbour
    SC1   support cell, one HC neighbour
    SC2+  support cell, two or more HC neighbours
    HC    hair cell

(HC = delta_level > pD, the threshold the scoring uses; neighbours from the
contact table.) It reports each class's stress percentiles per stage and
pooled, whether the classes are ordered SC0 < SC1 < SC2+ < HC, and proposes
the COARSE grid: ``N_COARSE`` equally spaced pT from SC0's 10th percentile
(SC0 barely touched) to SC1's median (SC1 half held down), pooled over both
stages since one pT serves both. For every grid value it tabulates the mean
gate -- the fraction of Delta production a class keeps -- so the range can be
approved before any pT run.

At pT = 0 the gate is off but the stress is still computed and recorded every
cycle (run() always sets the stress effectors), so the pT = 0 runs carry it.
Writes ``pt_stress_by_class<tag>.json`` and a figure beside it.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import cycle_record
from history_io import RESULTS_DIR
from lateral_inhibition_model import HILL_EXPONENT
from post_processing import DIFFERENTIATION_WINDOW
import pt_fit_v3 as pf

CLASSES = ("SC0", "SC1", "SC2+", "HC")
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)
N_COARSE = 10
#: alpha_SC of every run: run() fixes the SC area elasticity at 1 (the unit).
ALPHA_SC = 1.0


def classify_frame(cells, contacts, threshold):
    """Class label per cell of one frame (aligned with ``cells`` rows)."""
    hc = cells["delta_level"].to_numpy() > threshold
    is_hc = pd.Series(hc, index=cells["id"].to_numpy())
    c = contacts[contacts["length"] > 0]
    # each contact is listed from both sides: count HC partners per cell
    partner_hc = is_hc.reindex(c["id_b"].to_numpy()).to_numpy(dtype=bool)
    n_hc = (pd.Series(partner_hc.astype(int), index=c["id_a"].to_numpy())
            .groupby(level=0).sum())
    n = n_hc.reindex(cells["id"].to_numpy()).fillna(0).to_numpy(int)
    label = np.where(n == 0, "SC0", np.where(n == 1, "SC1", "SC2+"))
    return np.where(hc, "HC", label)


def run_stress_by_class(name, t0, threshold, length_unit, every=1.0,
                        window=DIFFERENTIATION_WINDOW, results_dir=None):
    """{class: dimensionless stresses} over the sampled cycles of
    [t0, t0 + window] of one run."""
    path = os.path.join(results_dir or RESULTS_DIR, name, cycle_record.CYCLES_FILE)
    lo, hi = float(t0) - 1e-6, float(t0) + float(window) + 1e-6
    with pd.HDFStore(path, "r") as store:
        cells = store.select("cells", where="time >= %r & time <= %r" % (lo, hi))
        contacts = store.select("contacts", where="time >= %r & time <= %r" % (lo, hi))
    times = np.unique(cells["time"].to_numpy())
    # the cycles at t0, t0 + every, t0 + 2 every, ... (by time, not by row:
    # cycle times carry float noise and a record need not hold every cycle)
    k = (times - float(t0)) / float(every)
    sampled = times[np.abs(k - np.round(k)) < 1e-6 * np.maximum(1.0, np.abs(k))]
    scale = ALPHA_SC * float(length_unit) ** 4
    out = {k: [] for k in CLASSES}
    by_t_contacts = dict(tuple(contacts.groupby("time")))
    for t, frame in cells[cells["time"].isin(sampled)].groupby("time"):
        labels = classify_frame(frame, by_t_contacts.get(t, contacts.iloc[:0]), threshold)
        stress = frame["face_stress"].to_numpy(float) / scale
        for k in CLASSES:
            out[k].append(stress[labels == k])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def gate(stress, pt, m=HILL_EXPONENT):
    """The fraction of Delta production kept: increasing Hill of the stress,
    half-max at pT (the run's gate, shift K = 0)."""
    x = np.maximum(np.asarray(stress, float), 0.0)
    return x ** m / (x ** m + float(pt) ** m)


def summarise(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0}
    return dict(n=int(v.size), mean=float(v.mean()),
                **{"p%d" % p: float(np.percentile(v, p)) for p in PERCENTILES})


def proposed_grid(pooled, n=N_COARSE):
    """SC0's 10th percentile to SC1's median, ``n`` equal steps."""
    start, stop = pooled["SC0"]["p10"], pooled["SC1"]["p50"]
    if not stop > start:
        return None
    return pf.pt_grid(start, stop, n)


def collect(scores_path, pt=0.0, every=1.0, stages=pf.STAGES,
            indices=range(pf.N_ARRAYS)):
    """Stresses by class per stage, from the runs pT ``pt`` was scored on
    (and the t0 each was scored from)."""
    from run_model import _recorded_L0
    with open(scores_path) as fh:
        sc = json.load(fh)
    li = sc["li"]
    entry = sc["scores"]["%.5f" % float(pt)]
    by_stage = {}
    for stage in stages:
        res = entry.get(stage)
        if not res:
            raise SystemExit("pT %g has no %s scores in %s" % (pt, stage, scores_path))
        acc = {k: [] for k in CLASSES}
        for i in indices:
            arr = res["per_array"].get(str(i))
            if arr is None:
                continue
            for name in arr["runs"]:
                L0 = _recorded_L0(name)
                if L0 is None:
                    raise SystemExit("%s has no recorded L0" % name)
                vals = run_stress_by_class(name, res["per_run"][name]["t0"],
                                           li["pD"], L0, every=every)
                for k in CLASSES:
                    acc[k].append(vals[k])
        by_stage[stage] = {k: np.concatenate(v) if v else np.zeros(0)
                           for k, v in acc.items()}
    return by_stage, li


def report(by_stage, grid=None):
    out = {"stages": {}, "pooled": {}}
    pooled = {k: np.concatenate([by_stage[s][k] for s in by_stage]) for k in CLASSES}
    for stage, vals in list(by_stage.items()) + [("pooled", pooled)]:
        summ = {k: summarise(vals[k]) for k in CLASSES}
        meds = [summ[k].get("p50", np.nan) for k in CLASSES]
        summ["ordered"] = bool(np.all(np.diff(meds) > 0))
        total = sum(summ[k]["n"] for k in CLASSES)
        summ["fractions"] = {k: summ[k]["n"] / total if total else float("nan")
                             for k in CLASSES}
        if stage == "pooled":
            out["pooled"] = summ
        else:
            out["stages"][stage] = summ
    grid = grid or proposed_grid(out["pooled"])
    out["proposed_grid"] = grid
    out["gate_mean"] = {}
    if grid:
        for stage, vals in list(by_stage.items()) + [("pooled", pooled)]:
            out["gate_mean"][stage] = {"%.10g" % p: {k: float(np.mean(gate(vals[k], p)))
                                                     if vals[k].size else float("nan")
                                                     for k in CLASSES}
                                       for p in grid}
    return out


def print_report(out):
    for stage, summ in list(out["stages"].items()) + [("pooled", out["pooled"])]:
        print("\n%s  (classes ordered SC0 < SC1 < SC2+ < HC: %s)"
              % (stage, "yes" if summ["ordered"] else "NO"))
        print("  %-5s %9s %6s " % ("class", "n", "frac") +
              " ".join("%9s" % ("p%d" % p) for p in PERCENTILES))
        for k in CLASSES:
            s = summ[k]
            if not s["n"]:
                print("  %-5s %9d" % (k, 0))
                continue
            print("  %-5s %9d %6.3f " % (k, s["n"], summ["fractions"][k]) +
                  " ".join("%9.4g" % s["p%d" % p] for p in PERCENTILES))
    grid = out["proposed_grid"]
    if not grid:
        print("\nNO GRID: SC1's median is not above SC0's 10th percentile")
        return
    print("\nproposed coarse grid (pooled SC0 p10 -> SC1 p50, %d equal steps):" % len(grid))
    print("  " + " ".join("%.5g" % p for p in grid))
    for stage, table in out["gate_mean"].items():
        print("\nmean gate (fraction of Delta production kept), %s" % stage)
        print("  %10s " % "pT" + " ".join("%7s" % k for k in CLASSES))
        for p, row in table.items():
            print("  %10s " % p + " ".join("%7.3f" % row[k] for k in CLASSES))


def plot(by_stage, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(by_stage), figsize=(6 * len(by_stage), 4),
                             squeeze=False)
    allv = np.concatenate([v for s in by_stage.values() for v in s.values() if v.size])
    hi = np.percentile(allv, 99.5) if allv.size else 1.0
    bins = np.linspace(0, hi, 80)
    for ax, (stage, vals) in zip(axes[0], by_stage.items()):
        for k in CLASSES:
            if vals[k].size:
                ax.hist(vals[k], bins=bins, density=True, histtype="step", label=k)
        for p in out["proposed_grid"] or []:
            ax.axvline(p, color="0.6", lw=0.6, ls=":")
        ax.set_title(stage)
        ax.set_xlabel("dimensionless stress  sum T l / (alpha_SC L0^4)")
        ax.set_ylabel("density")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.clf()
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", type=float, default=0.0)
    ap.add_argument("--every", type=float, default=1.0,
                    help="sample a cycle every this much signalling time")
    ap.add_argument("--stage", nargs="+", default=list(pf.STAGES), choices=list(pf.STAGES))
    ap.add_argument("--indices", type=int, nargs="+", default=list(range(pf.N_ARRAYS)))
    ap.add_argument("--tag", default="", help="the scores file's tag")
    ap.add_argument("--grid", type=float, nargs="+",
                    help="tabulate the gate on these pT instead of the proposal")
    a = ap.parse_args(argv)
    scores_path = os.path.join(RESULTS_DIR, pf.SCORES % a.tag)
    by_stage, li = collect(scores_path, a.pt, a.every, a.stage, a.indices)
    out = report(by_stage, grid=a.grid)
    out.update(li=li, pt=a.pt, every=a.every, hill_exponent=HILL_EXPONENT,
               window=DIFFERENTIATION_WINDOW, scores_file=scores_path)
    print_report(out)
    base = os.path.join(RESULTS_DIR, "pt_stress_by_class%s" % a.tag)
    with open(base + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    plot(by_stage, out, base + ".png")
    print("\nwrote %s.json and .png" % base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
