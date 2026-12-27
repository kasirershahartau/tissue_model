"""The data behind the two phase-1 hybrid stress figures, as one workbook.

    face stress over time by cell group   plot_face_stress_groups.py
    interface (edge) stress violins       plot_edge_stress_violin.py

Read from the post-fix tables in this root, which were measured on the local
archives (pT = 0 and pT = 0.08556) by the c4c23d8 code. Every summary written
here is recomputed from the rows beneath it and checked against the stored one.
"""
import os
import numpy as np
import pandas as pd

R = r"D:\kasirer\model_results\phase1_hybrid_postfix"
OUT = os.path.join(R, "submission", "hybrid_model_stress_figures_data.xlsx")
PTS = (0.0, 0.08556)
EFF = "contractility"          # the set the Hill gate reads; both figures' default
T_MIN = 2.0                    # plot_face_stress_groups --t-min default
FRAMES = ("t0", "initial")     # plot_edge_stress_violin --frame choices


def pkl(name):
    f = pd.read_pickle(os.path.join(R, name))
    return f.rename(columns={c: c.replace("psigma", "pT") for c in f.columns})


def sem(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else np.nan


runs = pkl("fullmodel_runs.pkl")
runs = runs[runs["pT"].round(5).isin(PTS)]
meta = runs[["model_name", "stage", "pT", "initial_array", "repeat", "collapsed", "t0"]]

# ---------------------------------------------------------------- face stress
curves = pkl("fullmodel_face_stress.pkl")
curves = curves[(curves["effectors"] == EFF) & curves["pT"].round(5).isin(PTS)].copy()
full = curves.groupby(["pT", "stage"])["n_arrays"].transform("max")
curves["drawn_as"] = np.where(curves["time"] < T_MIN, "not drawn (t < 2)",
                     np.where(curves["n_arrays"] >= full, "line + SEM band",
                              "faded marker (not every array)"))
curves = curves.drop(columns=["plotted", "effectors"]).sort_values(
    ["pT", "stage", "group", "time"]).reset_index(drop=True)

per_array = []
for pt, tag in ((0.0, "ps0"), (0.08556, "ps0.08556")):
    f = pkl("face_stress_%s_per_array.pkl" % tag)
    f = f[f["effectors"] == EFF].drop(columns=["effectors"])
    f.insert(0, "pT", pt)
    per_array.append(f)
per_array = pd.concat(per_array, ignore_index=True).sort_values(
    ["pT", "stage", "group", "initial_array", "time"]).reset_index(drop=True)

# check: each curve point is the mean +- SEM over the per-array curves
chk = (per_array.groupby(["pT", "stage", "group", "time"])["mean_stress"]
       .agg(mean="mean", sem=sem, n_arrays="count").reset_index())
m = curves.merge(chk, on=["pT", "stage", "group", "time"], suffixes=("", "_re"))
assert len(m) == len(curves), (len(m), len(curves))
assert np.allclose(m["mean"], m["mean_re"]) and (m["n_arrays"] == m["n_arrays_re"]).all()
assert np.allclose(m["sem"], m["sem_re"], equal_nan=True)
print("face stress: %d curve points recomputed from %d per-array rows - OK"
      % (len(curves), len(per_array)))

# ---------------------------------------------------------------- edge stress
detail = pd.read_pickle(os.path.join(R, "fullmodel_edge_stress.pkl"))
detail = detail[(detail["effectors"] == EFF) & detail["frame"].isin(FRAMES)]
pairs = detail.merge(meta, on="model_name", how="inner")
assert not pairs["collapsed"].any()           # the builder skips collapsed runs
pairs = pairs[["pT", "stage", "initial_array", "repeat", "model_name", "frame",
               "time", "t0", "edge_class", "face_a", "face_b", "stress",
               "stress_weighted", "stress_raw", "contact_length", "n_edges", "L0"]]
pairs = pairs.sort_values(["pT", "stage", "frame", "edge_class", "initial_array",
                           "repeat", "face_a", "face_b"]).reset_index(drop=True)

# RUNS FIRST (user decision 2026-12-22): mean over each run's pairs, then over
# the array's repeats, then mean and SEM over arrays -- the hierarchy of the
# stored table and of the edge_stress sheet in the hybrid workbook
run_mean = (pairs.groupby(["pT", "stage", "frame", "edge_class", "initial_array",
                           "model_name"])
            .agg(stress_mean=("stress", "mean"), n_pairs=("stress", "size"))
            .reset_index())
arr = (run_mean.groupby(["pT", "stage", "frame", "edge_class", "initial_array"])
       .agg(stress_mean=("stress_mean", "mean"), n_runs=("model_name", "nunique"),
            n_pairs=("n_pairs", "sum")).reset_index())
summ = (arr.groupby(["pT", "stage", "frame", "edge_class"])
        .agg(stress_mean=("stress_mean", "mean"), stress_sem=("stress_mean", sem),
             n_arrays=("initial_array", "nunique"), n_runs=("n_runs", "sum"),
             n_pairs=("n_pairs", "sum")).reset_index())
summ["in_figure"] = np.where(summ["edge_class"] == "HC:HC", "no (left out at request)",
                             "yes")
stored = pkl("fullmodel_edge_stress_summary.pkl")
stored = stored[stored["effectors"] == EFF]
m = summ.merge(stored, on=["pT", "stage", "frame", "edge_class"], suffixes=("", "_st"))
assert len(m) == len(summ) == len(stored), (len(m), len(summ), len(stored))
assert np.allclose(m["stress_mean"], m["stress_mean_st"])
assert np.allclose(m["stress_sem"], m["stress_sem_st"], equal_nan=True)
assert (m["n_pairs"] == m["n_pairs_total"]).all() and (m["n_arrays"] == m["n_arrays_st"]).all()
assert (m["n_runs"] == m["n_runs_st"]).all()
print("edge stress: %d summary rows recomputed (runs first) from %d pairs - match the"
      " stored table" % (len(summ), len(pairs)))

readme = pd.DataFrame({"item": [
    "Source",
    "pT values",
    "Stress unit",
    "Effector set",
    "face_stress_curves",
    "face_stress_curves: drawn_as",
    "face_stress_per_array",
    "edge_stress_pairs",
    "edge_stress_pairs: stress columns",
    "edge_stress_per_array",
    "edge_stress_summary",
    "Collapsed runs",
], "description": [
    "Phase-1 hybrid model after the edge-tension fix (tension T = Gamma_n P_n + Gamma_m P_m), "
    "measured on the archived runs with the code at commit c4c23d8. pT = 0.08556 uses the "
    "archived re-runs throughout (same as hybrid_model_results(figure 6 + E6).xlsx).",
    "0 (stress gate off) and 0.08556 (fitted). 3 repeats x 10 arrays per stage and pT.",
    "Face stress = sum over the cell's edges of edge tension x edge length, divided by L0 "
    "(the run's mean initial cell perimeter): the quantity the stress gate reads.",
    "contractility (ContractilityPerimeterElasticity), the set the stress gate acts on.",
    "The face-stress figure: one curve per (pT, stage, group). mean = mean over arrays of "
    "(mean over that array's repeats of the mean stress over the group's cells); "
    "sem = SD over arrays / sqrt(n_arrays). Groups are reassigned at every sampled frame "
    "(every 0.5 time units). The summary is cut at the last time every array contributes.",
    "As plot_face_stress_groups.py draws it: points with t >= 2 where every array "
    "contributes are the line and SEM band; points with fewer arrays are faded markers; "
    "t < 2 (settling) is not drawn. On the pT > 0 panels a dashed line marks stress = pT.",
    "The per-array curves the means and SEMs above are computed from (n_repeats = repeats "
    "averaged, n_cells = cells in the group summed over those repeats).",
    "The edge-stress violins: one row per neighbour pair (two cells sharing an interface), "
    "pooled over runs. frame t0 = the fitted initial frame (figure default); frame initial "
    "= t = 0, where every cell is an SC so only SC:SC exists.",
    "stress = sum(edge tension x length) over the shared mesh edges / L0 (plotted); "
    "stress_weighted = the same without / L0; stress_raw = sum(edge tension).",
    "Per array: the mean over each run's pairs, then the mean over that array's repeats "
    "(n_runs repeats, n_pairs pairs in total).",
    "Mean and SEM over arrays of the per-array means (runs averaged first, then the "
    "array's repeats, then over arrays): the star and whisker on each violin. Same values "
    "as the edge_stress sheet of hybrid_model_results(figure 6 + E6).xlsx. HC:HC is "
    "tabulated but not drawn in the figure.",
    "Excluded from both figures (5 E17.5 runs at pT = 0.08556, flagged in the runs sheet "
    "of the hybrid workbook): a collapsed run has no HCs and would cut the common window.",
]})

with pd.ExcelWriter(OUT) as w:
    readme.to_excel(w, sheet_name="README", index=False)
    curves.to_excel(w, sheet_name="face_stress_curves", index=False)
    per_array.to_excel(w, sheet_name="face_stress_per_array", index=False)
    summ.to_excel(w, sheet_name="edge_stress_summary", index=False)
    arr.to_excel(w, sheet_name="edge_stress_per_array", index=False)
    pairs.to_excel(w, sheet_name="edge_stress_pairs", index=False)
print("wrote", OUT)
for s, f in (("face_stress_curves", curves), ("face_stress_per_array", per_array),
             ("edge_stress_summary", summ), ("edge_stress_per_array", arr),
             ("edge_stress_pairs", pairs)):
    print("  %-22s %7d rows" % (s, len(f)))
