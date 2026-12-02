"""Distance distributions of the differentiation events after an HC ablation, and
of the EXCESS over the control, pT = 0 against the best pT.

    python analyse_ablation_hybrid.py --results /data/ablation --out ablation_analysis
    # -> ablation_analysis.json, ablation_analysis_bins.csv, ablation_analysis_excess.csv

Reads the ``tables/<run>.pkl`` files ablate_hybrid.py wrote (``events``,
``cells``, ``runs``). Everything is per (pT, direction), direction forward
(SC -> HC) or reverse (HC -> SC), by the END-POINT rule of the fit.

  excess      a cell that has the event with ablation and not in the control; its
              distance is measured on the pre-ablation frame from the ablated
              cell, in L0 (the original initial array's mean perimeter).
  null        the control's events measured from the SAME site: what the
              distribution would be without the ablation.
  per-bin     the probability that a cell at that distance has the event,
              events over cells at risk (SCs for forward, HCs for reverse), for the
              ablation and for the control, and their difference. Cells at larger r
              are more numerous, so a raw histogram of distances would mostly say
              how many cells there are.

Uncertainty is a CLUSTER bootstrap: arrays are resampled with replacement, then the
ablations within each array. A two-sample test (Kolmogorov-Smirnov, and the
Wasserstein distance) compares the excess distances of two pTs.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

DIRECTIONS = ("forward", "reverse")
DEFAULT_EDGES = np.arange(0.0, 5.0 + 1e-9, 0.5)          # L0
N_BOOT = 2000


def load_tables(results_dir):
    """Concatenated (events, cells, runs) of every run that has its tables."""
    parts = {"events": [], "cells": [], "runs": []}
    for path in sorted(glob.glob(os.path.join(results_dir, "tables", "*.pkl"))):
        t = pd.read_pickle(path)
        for k in parts:
            if len(t[k]):
                parts[k].append(t[k])
    return tuple(pd.concat(parts[k], ignore_index=True) if parts[k] else pd.DataFrame()
                 for k in ("events", "cells", "runs"))


def at_risk_state(direction):
    """The start state of the cells that CAN have the event: SCs for forward."""
    return direction == "reverse"


def excess_events(events, pt, direction):
    e = events[(events["event_kind"] == "ablation") & events["is_excess"]
               & (events["direction"] == direction) & (events["pT"] == pt)]
    return e


def binned(cells, events_dir, direction, edges, kind):
    """Per bin: events and cells at risk, for one run type ('ablation'/'control')."""
    c = cells[(cells["run_type"] == kind)
              & (cells["start_hc"] == at_risk_state(direction))]
    d = c["distance_L0"].to_numpy(float)
    ev = c["outcome"].to_numpy() == direction
    n, _ = np.histogram(d, edges)
    k, _ = np.histogram(d[ev], edges)
    return k, n


def cluster_bootstrap(runs, stat, n_boot=N_BOOT, seed=1):
    """``stat(sub_runs)`` over resamples: arrays with replacement, then each
    chosen array's ablations with replacement. ``runs`` has ``array`` and
    ``run_name``; ``stat`` receives a list of run names (with repeats)."""
    rng = np.random.RandomState(seed)
    by_array = {a: list(g["run_name"]) for a, g in runs.groupby("array")}
    arrays = list(by_array)
    out = []
    for _ in range(n_boot):
        names = []
        for a in rng.choice(arrays, size=len(arrays), replace=True):
            pool = by_array[a]
            names += list(rng.choice(pool, size=len(pool), replace=True))
        out.append(stat(names))
    return np.asarray(out, float)


def _ci(x):
    x = x[np.isfinite(x)]
    return (float("nan"),) * 2 if not x.size else tuple(np.percentile(x, [2.5, 97.5]))


def summarise(events, cells, runs, pt, direction, edges=DEFAULT_EDGES,
              n_boot=N_BOOT, seed=1):
    r = runs[runs["pT"] == pt]
    names = list(r["run_name"])
    c = cells[cells["run_name"].isin(names)]
    ev_a = events[(events["event_kind"] == "ablation") & (events["direction"] == direction)
                  & events["run_name"].isin(names)]
    ev_c = events[(events["event_kind"] == "control") & (events["direction"] == direction)
                  & events["run_name"].isin(names)]
    ex = ev_a[ev_a["is_excess"]]
    lost = events[(events["event_kind"] == "ablation_lost") & (events["direction"] == direction)
                  & events["run_name"].isin(names)]
    k_a, n_a = binned(c, ev_a, direction, edges, "ablation")
    k_c, n_c = binned(c, ev_c, direction, edges, "control")
    p_a = np.divide(k_a, n_a, out=np.full(len(n_a), np.nan), where=n_a > 0)
    p_c = np.divide(k_c, n_c, out=np.full(len(n_c), np.nan), where=n_c > 0)
    exc = r[["run_name", "excess_%s" % direction, "lost_%s" % direction]].set_index("run_name")
    per_run = ex.groupby("run_name").size().reindex(names, fill_value=0)

    def excess_per_ablation(sub):
        return float(np.mean([per_run[n] for n in sub])) if len(sub) else float("nan")

    ex_by_run = {n: ex.loc[ex["run_name"] == n, "distance_L0"].to_numpy(float) for n in names}

    def mean_excess_distance(sub):
        d = np.concatenate([ex_by_run[n] for n in sub]) if len(sub) else np.array([])
        return float(d.mean()) if d.size else float("nan")

    boot_cnt = cluster_bootstrap(r, excess_per_ablation, n_boot, seed)
    boot_dist = cluster_bootstrap(r, mean_excess_distance, n_boot, seed + 1)
    n_runs = len(names)
    return {
        "pT": pt, "direction": direction, "n_runs": n_runs,
        "n_arrays": int(r["array"].nunique()),
        "events_ablation": int(len(ev_a)), "events_control": int(len(ev_c)),
        "excess_events": int(len(ex)), "lost_events": int(len(lost)),
        "excess_per_ablation": float(len(ex) / n_runs) if n_runs else float("nan"),
        "excess_per_ablation_ci": _ci(boot_cnt),
        "lost_per_ablation": float(len(lost) / n_runs) if n_runs else float("nan"),
        "excess_mean_distance_L0": float(ex["distance_L0"].mean()) if len(ex) else float("nan"),
        "excess_mean_distance_L0_ci": _ci(boot_dist),
        "excess_median_distance_L0": float(ex["distance_L0"].median()) if len(ex) else float("nan"),
        "excess_mean_hops": float(ex["hop_distance"].mean()) if len(ex) else float("nan"),
        "transients_ablation": int(r["ablation_transient"].sum()),
        "transients_control": int(r["control_transient"].sum()),
        "bins": {"edges_L0": list(map(float, edges)),
                 "events_ablation": k_a.tolist(), "at_risk_ablation": n_a.tolist(),
                 "events_control": k_c.tolist(), "at_risk_control": n_c.tolist(),
                 "p_ablation": p_a.tolist(), "p_control": p_c.tolist(),
                 "p_difference": (p_a - p_c).tolist()},
    }


def compare(events, runs, pts, direction):
    """Excess distances of two pTs: KS and Wasserstein."""
    from scipy.stats import ks_2samp, wasserstein_distance
    d = [excess_events(events, p, direction)["distance_L0"].to_numpy(float) for p in pts]
    if any(len(x) == 0 for x in d):
        return {"pts": list(pts), "n": [len(x) for x in d], "ks_p": float("nan"),
                "wasserstein": float("nan")}
    return {"pts": list(pts), "n": [len(x) for x in d],
            "ks_p": float(ks_2samp(d[0], d[1]).pvalue),
            "wasserstein": float(wasserstein_distance(d[0], d[1]))}


def analyse(results_dir, edges=DEFAULT_EDGES, n_boot=N_BOOT):
    events, cells, runs = load_tables(results_dir)
    if runs.empty:
        raise SystemExit("no tables in %s" % os.path.join(results_dir, "tables"))
    pts = sorted(runs["pT"].unique())
    out = {"results": results_dir, "edges_L0": list(map(float, edges)),
           "n_runs": int(len(runs)), "pts": [float(p) for p in pts], "summary": [],
           "comparison": []}
    for d in DIRECTIONS:
        for p in pts:
            out["summary"].append(summarise(events, cells, runs, p, d, edges, n_boot))
        if len(pts) == 2:
            out["comparison"].append(dict(compare(events, runs, pts, d), direction=d))
    return out, events, cells, runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="ablation_analysis")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    out, events, cells, runs = analyse(a.results, n_boot=a.boot)
    with open(a.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    rows = []
    for s in out["summary"]:
        b = s["bins"]
        for i in range(len(b["p_ablation"])):
            rows.append({"pT": s["pT"], "direction": s["direction"],
                         "bin_lo_L0": b["edges_L0"][i], "bin_hi_L0": b["edges_L0"][i + 1],
                         **{k: b[k][i] for k in ("events_ablation", "at_risk_ablation",
                                                 "events_control", "at_risk_control",
                                                 "p_ablation", "p_control", "p_difference")}})
    pd.DataFrame(rows).to_csv(a.out + "_bins.csv", index=False)
    events[(events["event_kind"] == "ablation") & events["is_excess"]].to_csv(
        a.out + "_excess.csv", index=False)
    for s in out["summary"]:
        print("pT %-6g %-8s runs %3d  events %4d (control %4d)  excess %4d (%.2f/ablation, CI %.2f-%.2f)"
              "  lost %3d  mean excess distance %.2f L0"
              % (s["pT"], s["direction"], s["n_runs"], s["events_ablation"], s["events_control"],
                 s["excess_events"], s["excess_per_ablation"], *s["excess_per_ablation_ci"],
                 s["lost_events"], s["excess_mean_distance_L0"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
