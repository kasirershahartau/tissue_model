"""Drop the events of pT = 0.08556 runs that have none at their re-run t0.

add_fullmodel_events.py replaces the rows of a run only when the new pass
produces events for it, so a run whose t0 moved (cloud -> archived re-run) and
that now has NO event keeps its old rows. In the 2026-12-20 rebuild that was one
row: v2r3 array 2 P0, an event at t 16.65 measured from the cloud t0 16.49; the
re-run's t0 is 16.65 and it has no event after it. Run after p1_rerun_t0.cmd.
"""
import os
import numpy as np
import pandas as pd

R = r"D:\kasirer\model_results\phase1_hybrid_postfix"
p = os.path.join(R, "fullmodel_events.pkl")
ev = pd.read_pickle(p)
c = "pT" if "pT" in ev.columns else "psigma"
loc = pd.read_pickle(os.path.join(R, "rebuild_scripts", "remeasure_0.08556.pkl"))
zero = {n for n, e in zip(loc["model_name"], loc["_events"]) if len(e) == 0}
stale = np.isclose(ev[c].astype(float), 0.08556) & ev["model_name"].isin(zero)
print("stale rows:", int(stale.sum()))
print(ev.loc[stale, ["model_name", "cell_id", "t_differentiated", "t0"]].to_string())
ev = ev[~stale].reset_index(drop=True)
ev.to_pickle(p)
ev.to_csv(os.path.join(R, "fullmodel_events.csv"), index=False)
print("events:", len(ev))
