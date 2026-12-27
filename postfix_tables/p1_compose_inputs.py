"""Step 1: the post-fix inputs the table builders start from, in the local root.

fullmodel_runs.pkl  := the post-fix sweep table (fullmodel_runs_ps0.08667.pkl,
                       960 rows, pT 0.06-0.12, built 2026-10-30 after the
                       edge-tension fix d04930e) + the pT = 0 rows of the
                       pre-fix table (gate off at pT = 0, so those runs and
                       their non-stress measures are unaffected by the fix).
fullmodel_events.pkl := its pT = 0 rows only (every pT > 0 row there is pre-fix);
                       add_fullmodel_events.py adds the chosen pT afterwards.
The originals are kept beside them as *.prefix_backup.
"""
import os, shutil, sys
import numpy as np
import pandas as pd

R = os.environ["TISSUE_RESULTS_DIR"]


def keep(name):
    p = os.path.join(R, name)
    b = p + ".prefix_backup"
    if not os.path.isfile(b):
        shutil.copy2(p, b)
    return pd.read_pickle(b)


old = keep("fullmodel_runs.pkl")
sweep = pd.read_pickle(os.path.join(R, "fullmodel_runs_ps0.08667.pkl"))
pt0 = old[old["pT"] == 0].copy()
assert len(pt0) == 60 and set(pt0["repeat"]) == {1, 2, 3}, pt0.groupby("repeat").size()
assert not (sweep["pT"] == 0).any()
extra = sorted(set(pt0.columns) - set(sweep.columns))
missing = sorted(set(sweep.columns) - set(pt0.columns))
print("pT=0 columns not in the sweep table (dropped; recomputed later):", extra)
print("sweep columns not in the pT=0 rows:", missing)
assert not missing
runs = pd.concat([pt0[list(sweep.columns)], sweep], ignore_index=True)
runs = runs.sort_values(["pT", "stage", "initial_array", "repeat"]).reset_index(drop=True)
assert not runs["model_name"].duplicated().any()
runs.to_pickle(os.path.join(R, "fullmodel_runs.pkl"))
print("fullmodel_runs.pkl: %d rows, pT %s" % (len(runs), sorted(runs["pT"].unique())))
print(runs.groupby(["pT", "stage"]).size().unstack().loc[[0.0, 0.08556]])

ev = keep("fullmodel_events.pkl")
evc = "pT" if "pT" in ev.columns else "psigma"
ev0 = ev[ev[evc] == 0].copy()
assert set(ev0["model_name"]) <= set(pt0["model_name"]), "pT=0 events of unknown runs"
ev0.to_pickle(os.path.join(R, "fullmodel_events.pkl"))
print("fullmodel_events.pkl: %d pT=0 rows from %d runs (of %d rows before)"
      % (len(ev0), ev0["model_name"].nunique(), len(ev)))
