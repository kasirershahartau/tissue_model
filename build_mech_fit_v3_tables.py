"""Excel tables of the v3 mechanical grid fit, laid out like the phase-1 tables.

    python build_mech_fit_v3_tables.py                    # writes mechanics_tables_v3.xlsx
    python build_mech_fit_v3_tables.py --dir <fit dir> --out <file.xlsx>

Reads only what the fit left in its directory (grid_fit_mechanics_v3_*.jsonl and
_scores.json, the grid files) plus the experimental data for the experiment
sheets; it never touches a run folder.

SHEETS (the phase-1 ones, "mechanics_tables (figure E6)", plus two):
  info              what this workbook is: the fit's tag, ablation rule, code
                    commit, counts and best pair
  runs              one row per simulation (pattern x grid point x stage): its
                    parameters and every measured term. *_sem here is the spread
                    over CELLS within that run.
  points            one row per grid point and stage: the pooled model mean,
                    its SEM over runs, the signed n-sigma, chi^2 against the
                    experiment, and the stage J. *_sem here is the spread over
                    RUNS (the one in the score).
  pairs             the best ranked (E17.5, P0) pairs, with J_mech and the stress.
  hc_roundness, sc_roundness, hc_ablation, sc_ablation
                    per-CELL values of the runs of the BEST PAIR only (all runs
                    would exceed Excel's row limit). A run's record keeps the
                    cell values but not their face ids, so there is a cell
                    index (the position in the run's list) instead of face_id,
                    and no area columns.
  experiment, experiment_summary
                    the experimental targets the score is measured against
                    (shrinkage is lambda = 1 - cut shrinkage / 100).

DIFFERENCES FROM PHASE 1: alphaHC replaces R_alpha; A0 is per cell, not a
parameter; t_final, steady_state and the per-run quasi_static_threshold are not
in the records, so they are left out.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

MECH_FIT_DIR = r"D:\Kasirer\model_results\mechanical_parameters_fit"
STAGES = ("E17.5", "P0")
TERMS = ("roundness_ratio", "ablation_ratio", "shrinkage")


def point_key(a, g, r):
    """Fits before 2026-11-29 keyed the raw gammaSC (``gSC=``), later ones the
    dimensionless Gamma~ (``gT=``, grid_fit_mechanics_v3.point_key)."""
    return "aHC=%.4f|gSC=%.5f|Rg=%.4f" % (a, g, r)


def grid_point_key(p):
    if "gammaTilde" in p:
        return "aHC=%.4f|gT=%.8f|Rg=%.4f" % (p["alphaHC"], p["gammaTilde"],
                                              p["R_gamma"])
    return point_key(p["alphaHC"], p["gammaSC"], p["R_gamma"])


def sem(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


TAG = ""


def load_records(d, stage):
    out = []
    with open(os.path.join(d, "grid_fit_mechanics_v3_%s%s.jsonl" % (stage, TAG))) as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def runs_row(r):
    raw = r.get("raw") or {}
    hc, sc = raw.get("hc_roundness") or [], raw.get("sc_roundness") or []
    hca, sca = raw.get("hc_area_change"), raw.get("sc_area_change")
    row = {"run_folder": r.get("base_run"), "ablation_folder": r.get("ablation_run"),
           "stage": r["stage"], "initial_array": r["initial"],
           "point": r["point"], "failed": bool(r["failed"]),
           "gammaTilde": r.get("gammaTilde"),
           "gammaSC": r["gammaSC"], "gammaHC": r["gammaHC"], "alphaSC": 1,
           "alphaHC": r["alphaHC"], "R_gamma": r["R_gamma"], "A0": "per cell",
           "p_D": r.get("threshold"),
           "ablation_rule": r.get("ablation_rule")}
    if r["failed"]:
        return row
    n_hc, n_sc = len(hc), len(sc)
    mean_sc = float(np.mean(sc)) if n_sc else float("nan")
    rr = np.asarray(hc, float) / mean_sc if n_sc else np.array([])
    row.update({
        "n_HC": n_hc, "n_SC": n_sc,
        "hc_fraction": n_hc / (n_hc + n_sc) if n_hc + n_sc else None,
        "hc_roundness_mean": float(np.mean(hc)) if n_hc else None,
        "hc_roundness_sem": sem(hc) if n_hc else None,
        "sc_roundness_mean": mean_sc if n_sc else None,
        "sc_roundness_sem": sem(sc) if n_sc else None,
        "roundness_ratio_mean": r.get("roundness_ratio"),
        "roundness_ratio_sem": sem(rr) if len(rr) else None,
        "n_HC_near_ablation": r.get("n_hc_neighbours"),
        "n_SC_near_ablation": r.get("n_sc_neighbours")})
    if hca is not None and sca is not None and len(sca):
        ar = np.asarray(hca, float) / float(np.mean(sca))
        row.update({"hc_area_change_mean": float(np.mean(hca)) if len(hca) else None,
                    "hc_area_change_sem": sem(hca) if len(hca) else None,
                    "sc_area_change_mean": float(np.mean(sca)),
                    "sc_area_change_sem": sem(sca),
                    "ablation_ratio_mean": r.get("ablation_ratio"),
                    "ablation_ratio_sem": sem(ar) if len(ar) else None})
    lam2 = r.get("lambda_squared")
    row.update({"lambda_squared": lam2,
                "lambda_linear": float(np.sqrt(lam2)) if lam2 and lam2 > 0 else None,
                "shrinkage_pct": (100.0 * (1.0 - float(np.sqrt(lam2)))
                                  if lam2 and lam2 > 0 else None),
                "stress": r.get("stress"),
                "length_unit_L0": r.get("length_unit"),
                "stress_per_L0_squared": (r["stress"] / r["length_unit"] ** 2
                                          if r.get("stress") is not None and r.get("length_unit")
                                          else None),
                "ablated_removed": r.get("ablated_removed"),
                "ablation_choice": r.get("ablation_choice"),
                "ablated_cells": ";".join(str(i) for i in (r.get("ablated_ids") or [])),
                "n_ablated_cells": len(r.get("ablated_ids") or []),
                "base_seed": r.get("base_seed"), "ablation_seed": r.get("ablation_seed")})
    return row


def points_table(d, scores):
    rows = []
    targets = scores["targets"]
    for stage in STAGES:
        grid = json.load(open(os.path.join(d, "grid_fit_mechanics_v3_grid_%s%s.json" % (stage, TAG))))
        coarse = {grid_point_key(p) for p in grid["points"]}
        raw_gsc = {}
        for r in load_records(d, stage):
            if r.get("gammaSC") is not None:
                raw_gsc.setdefault(r["point"], []).append(r["gammaSC"])
        for key, summ in scores["summaries"][stage].items():
            parts = dict(x.split("=") for x in key.split("|"))
            row = {"scan": "coarse" if key in coarse else "fine", "stage": stage,
                   "alphaHC": float(parts["aHC"]), "R_gamma": float(parts["Rg"]),
                   "gammaTilde": float(parts["gT"]) if "gT" in parts else None,
                   "gammaSC": (float(np.mean(raw_gsc[key])) if key in raw_gsc
                               else float(parts["gSC"]) if "gSC" in parts else None),
                   "A0": "per cell",
                   "n_sheets": summ.get("n_simulations")}
            terms = scores["per_stage"][stage][key]["terms"]
            for t in TERMS:
                m, s, n = summ[t]
                em, es = targets[stage][t][0], targets[stage][t][1]
                row.update({t + "_model_mean": m, t + "_model_sem": s, t + "_n": n,
                            t + "_nsigma": ((m - em) / np.hypot(s, es)
                                            if m is not None and np.isfinite(m) else None),
                            t + "_chi2": terms[t], t + "_exp_mean": em, t + "_exp_sem": es})
            row["stress_model_mean"], row["stress_model_sem"], row["stress_n"] = summ["stress"]
            row["total_chi2"] = scores["per_stage"][stage][key]["J"]
            rows.append(row)
    return pd.DataFrame(rows)


def experiment_tables(scores):
    from post_processing import load_experimental_results
    unit_rows, summ_rows = [], []
    for stage in STAGES:
        for term, exp_type in (("roundness_ratio", "HC to SC roundness ratio"),
                               ("ablation_ratio", "HC to SC area change ratio after ablation")):
            arrays = [np.asarray(a, float) for a in load_experimental_results(stage, exp_type)]
            for i, a in enumerate(arrays, 1):
                a = a[np.isfinite(a)]
                unit_rows.append({"stage": stage, "term": term, "used_by": "fit term",
                                  "unit": "experiment %d" % i,
                                  "value": float(a.mean()) if a.size else None,
                                  "n": int(a.size), "n_units": "cells"})
        pct = [float(np.asarray(a, float).mean())
               for a in load_experimental_results(stage, "cut shrinkage")]
        for i, p in enumerate(pct, 1):
            unit_rows.append({"stage": stage, "term": "shrinkage", "used_by": "fit term",
                              "unit": "circular ablation %d" % i, "value": 1.0 - p / 100.0,
                              "n": 1, "n_units": "lambda = 1 - shrinkage/100"})
        for t in TERMS + ("stress",):
            m, s, n = scores["targets"][stage][t]
            summ_rows.append({"stage": stage, "term": t,
                              "used_by": "fit term" if t != "stress" else "stage coupling",
                              "n_experiments": n, "mean": m, "sem": s})
    return pd.DataFrame(unit_rows), pd.DataFrame(summ_rows)


def info_table(d, scores, runs_df):
    """A key/value sheet saying what this workbook is, so it cannot be mixed up
    with the table of another fit."""
    commit = ""
    for name in ("CODE_COMMIT%s" % TAG, "CODE_COMMIT"):
        path = os.path.join(d, name)
        if os.path.isfile(path):
            commit = open(path).read().strip()
            break
    b = scores["ranked_pairs"][0]
    rules = sorted(set(runs_df["ablation_rule"].dropna())) if "ablation_rule" in runs_df else []
    rows = [("fit tag", TAG or "(none)"),
            ("ablation rule(s) in the runs sheet", ", ".join(rules) or "(not recorded: the removal-stop fit)"),
            ("code commit", commit),
            ("simulations (runs sheet)", len(runs_df)),
            ("failed simulations", int(runs_df["failed"].sum())),
            ("simulations with an ablation ratio",
             int(runs_df["ablation_ratio_mean"].notna().sum()) if "ablation_ratio_mean" in runs_df else 0),
            ("best pair J_mech", b["J_mech"]),
            ("best E17.5 point", b["E17.5"]), ("best E17.5 J", b["J_E17.5"]),
            ("best P0 point", b["P0"]), ("best P0 J", b["J_P0"]),
            ("best pair stress chi2", b["chi2_stress"]),
            ("n-sigma", "(model mean - experiment mean) / sqrt(SEM_model^2 + SEM_exp^2); SEM_model over runs"),
            ("shrinkage", "lambda = 1 - cut shrinkage / 100"),
            ("per-cell sheets", "the runs of the best pair only (Excel's row limit); cell_index replaces face_id")]
    return pd.DataFrame(rows, columns=["item", "value"])


def best_pair_cells(runs, best):
    hc_r, sc_r, hc_a, sc_a = [], [], [], []
    for r in runs:
        if r["failed"] or r["point"] != best[r["stage"]]:
            continue
        raw = r["raw"]
        base = {"run_folder": r["base_run"], "stage": r["stage"],
                "initial_array": r["initial"], "gammaTilde": r.get("gammaTilde"),
                "gammaSC": r["gammaSC"],
                "gammaHC_ratio": r["R_gamma"], "alphaHC": r["alphaHC"], "A0": "per cell"}
        for i, v in enumerate(raw.get("hc_roundness") or []):
            hc_r.append({**base, "cell_index": i, "cell_type": "HC", "roundness": v})
        for i, v in enumerate(raw.get("sc_roundness") or []):
            sc_r.append({**base, "cell_index": i, "cell_type": "SC", "roundness": v})
        ab = {**base, "ablation_folder": r.get("ablation_run"),
              "ablated_cells": ";".join(str(x) for x in (r.get("ablated_ids") or []))}
        for i, v in enumerate(raw.get("hc_area_change") or []):
            hc_a.append({**ab, "cell_index": i, "cell_type": "HC", "area_ratio": v})
        for i, v in enumerate(raw.get("sc_area_change") or []):
            sc_a.append({**ab, "cell_index": i, "cell_type": "SC", "area_ratio": v})
    return (pd.DataFrame(hc_r), pd.DataFrame(sc_r), pd.DataFrame(hc_a), pd.DataFrame(sc_a))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.environ.get("TISSUE_RESULTS_DIR", MECH_FIT_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--top-pairs", type=int, default=200)
    ap.add_argument("--tag", default="",
                    help="the fit's --tag (e.g. _ssnear): reads its records, "
                         "grids and scores, writes mechanics_tables_v3<tag>.xlsx")
    a = ap.parse_args(argv)
    global TAG
    TAG = a.tag
    d = a.dir
    out = a.out or os.path.join(d, "mechanics_tables_v3%s.xlsx" % TAG)
    scores = json.load(open(os.path.join(d, "grid_fit_mechanics_v3_scores%s.json" % TAG)))
    best = scores["ranked_pairs"][0]
    recs = {s: load_records(d, s) for s in STAGES}
    runs = pd.DataFrame([runs_row(r) for s in STAGES for r in recs[s]])
    points = points_table(d, scores)
    pairs = pd.DataFrame(scores["ranked_pairs"][:a.top_pairs])
    cells = best_pair_cells([r for s in STAGES for r in recs[s]], best)
    exp_units, exp_summary = experiment_tables(scores)
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        info_table(d, scores, runs).to_excel(xw, sheet_name="info", index=False)
        runs.to_excel(xw, sheet_name="runs", index=False)
        points.to_excel(xw, sheet_name="points", index=False)
        pairs.to_excel(xw, sheet_name="pairs", index=False)
        for name, df in zip(("hc_roundness", "sc_roundness", "hc_ablation", "sc_ablation"), cells):
            df.to_excel(xw, sheet_name=name, index=False)
        exp_units.to_excel(xw, sheet_name="experiment", index=False)
        exp_summary.to_excel(xw, sheet_name="experiment_summary", index=False)
    print("wrote %s: runs %d, points %d, pairs %d, best-pair cells %s"
          % (out, len(runs), len(points), len(pairs), [len(c) for c in cells]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
