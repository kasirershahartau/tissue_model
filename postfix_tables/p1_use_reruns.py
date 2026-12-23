"""User decision 2026-12-20: every pT = 0.08556 number comes from the archived
re-runs (1 Nov), not the lost cloud runs. Replace the 60 rows of the runs table
with the re-measurement (build_fullmodel_table.one_run, same code), rebuild the
per-pT table, and drop the 0.08556 rows from the reverse-event caches so
count_reverse_events re-measures them at the new t0. Events and edge stress are
then re-run by the launcher (both read t0 from the runs table)."""
import os
import numpy as np
import pandas as pd

from post_processing import RESULTS_DIR as R
from build_experimental_tables import read_table, to_output_names
from build_fullmodel_table import psigma_table, _prune_for_output

PT = 0.08556
S = r"D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts"

runs = read_table(os.path.join(R, "fullmodel_runs.pkl"))
p = os.path.join(R, "fullmodel_runs.pkl.cloud_0.08556")
if not os.path.isfile(p):
    to_output_names(runs).to_pickle(p)
loc = pd.read_pickle(os.path.join(S, "remeasure_0.08556.pkl")).drop(columns=["_events"])
loc, _ = _prune_for_output(loc, pd.DataFrame(columns=["x_undefined_terms"]))
base_cols = [c for c in runs.columns if c not in ("n_reverse_events", "reverse_per_100_events")]
assert set(loc.columns) == set(base_cols), (set(loc.columns) ^ set(base_cols))
assert len(loc) == 60 and np.allclose(loc["psigma"], PT)
old = runs[np.isclose(runs["psigma"], PT)]
assert set(old["model_name"]) == set(loc["model_name"])
new = pd.concat([runs.loc[~np.isclose(runs["psigma"], PT), base_cols], loc[base_cols]],
                ignore_index=True)
new = new.sort_values(["psigma", "stage", "initial_array", "repeat"]).reset_index(drop=True)
to_output_names(new).to_pickle(os.path.join(R, "fullmodel_runs.pkl"))
print("runs: %d rows; 0.08556 rows replaced by the archive measurement" % len(new))

pdf = psigma_table(new, drop_collapsed=False)
to_output_names(pdf).to_pickle(os.path.join(R, "fullmodel_psigma.pkl"))
print(pdf[np.isclose(pdf["psigma"], PT)][["stage", "n_runs", "score1", "score2",
                                          "score1_plus_score2"]].to_string())

names = set(loc["model_name"])
for stem in ("fullmodel_reverse_runs", "fullmodel_reverse_events"):
    path = os.path.join(R, stem + ".csv")
    f = pd.read_csv(path)
    f[~f["model_name"].isin(names)].to_csv(path, index=False)
    print("%s.csv: dropped %d row(s) of the 0.08556 runs" % (stem, int(f["model_name"].isin(names).sum())))
