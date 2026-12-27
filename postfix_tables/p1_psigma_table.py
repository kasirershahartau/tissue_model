"""Step 2: the per-pT table from the composed runs table, exactly as
build_submission_tables.fullmodel() computes it (collapsed runs kept: the
published objective was computed with them). count_reverse_events then merges
its aggregates into this file. Also clears the reverse-event caches so every
run with a local archive is measured afresh by the c4c23d8 code."""
import os
from post_processing import RESULTS_DIR
from build_experimental_tables import read_table, to_output_names
from build_fullmodel_table import psigma_table

runs = read_table(os.path.join(RESULTS_DIR, "fullmodel_runs.pkl"))
pdf = psigma_table(runs, drop_collapsed=False)
to_output_names(pdf).to_pickle(os.path.join(RESULTS_DIR, "fullmodel_psigma.pkl"))
print("fullmodel_psigma.pkl: %d rows" % len(pdf))
print(pdf[pdf["psigma"].isin([0.0, 0.08556])][["stage", "psigma", "n_runs", "score1",
                                                "score2", "score1_plus_score2"]])
for stem in ("fullmodel_reverse_runs", "fullmodel_reverse_events"):
    for ext in (".csv", ".pkl"):
        p = os.path.join(RESULTS_DIR, stem + ext)
        if os.path.isfile(p):
            os.replace(p, p + ".prefix_backup")
            print("moved aside", os.path.basename(p))
