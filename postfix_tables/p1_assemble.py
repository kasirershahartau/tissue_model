"""Last step: the two deliverable workbooks, after the edge-tension fix, with
the same sheets in the same order as the pre-fix versions in the paper's Raw
Data folder. Written to <root>/submission/; nothing in Raw Data is touched.

hybrid_model_results(figure 6 + E6).xlsx
    runs, pT              every post-fix sweep point (0.06-0.12) + pT = 0
    events, face_stress,  pT = 0 and pT = 0.08556 (the values with archives)
    edge_stress(_runs),
    reverse_events
    experiment(_summary)  rebuilt from the experimental data
model_ablation_tables (figure 6).xlsx
    every sheet at pT = 0 and pT = 0.08556 (the pre-fix file had 0 and 0.162)
"""
import os
import numpy as np
import pandas as pd

from post_processing import RESULTS_DIR
from build_experimental_tables import to_output_names

OUT = os.path.join(RESULTS_DIR, "submission")
os.makedirs(OUT, exist_ok=True)
PTS = (0.0, 0.08556)


def load(stem):
    return to_output_names(pd.read_pickle(os.path.join(RESULTS_DIR, stem + ".pkl")))


def only(frame, pts=PTS):
    col = next(c for c in ("pT", "psigma") if c in frame.columns)
    keep = np.zeros(len(frame), bool)
    for p in pts:
        keep |= np.isclose(frame[col].astype(float), p)
    return frame[keep]


def write(name, sheets):
    path = os.path.join(OUT, name)
    with pd.ExcelWriter(path) as w:
        for sheet, frame in sheets:
            bad = [c for c in frame.columns if "psigma" in str(c).lower()]
            assert not bad, (sheet, bad)
            frame.to_excel(w, sheet_name=sheet, index=False)
            col = next((c for c in ("pT",) if c in frame.columns), None)
            print("  %-28s %6d rows  pT %s" % (
                sheet, len(frame),
                sorted(set(np.round(frame[col].astype(float), 5))) if col else "-"))
    print("wrote", path)


hybrid = [("runs", load("fullmodel_runs")),
          # _prune_for_output drops the *_undefined_terms flags from the saved
          # per-point table; the pre-fix workbook has none
          ("pT", load("fullmodel_psigma").pipe(
              lambda f: f.drop(columns=[c for c in f.columns
                                        if c.endswith("_undefined_terms")]))),
          ("events", only(load("fullmodel_events"))),
          ("experiment", load("fullmodel_experiment")),
          ("experiment_summary", load("fullmodel_experiment_summary")),
          ("face_stress", only(load("fullmodel_face_stress"))),
          ("edge_stress", only(load("fullmodel_edge_stress_summary"))),
          ("edge_stress_runs", only(load("fullmodel_edge_stress_runs"))),
          ("reverse_events", None)]
runs = hybrid[0][1]
rev = load("fullmodel_reverse_events")
names = set(only(runs)["model_name"])
hybrid[-1] = ("reverse_events", rev[rev["model_name"].isin(names)])
write("hybrid_model_results(figure 6 + E6).xlsx", hybrid)

ablation = [("overall", only(load("ablation_overall"))),
            ("runs", only(load("ablation_runs"))),
            ("events", only(load("ablation_events"))),
            ("distance_vs_experiment", only(load("ablation_distance_vs_experiment"))),
            ("distance_vs_experiment_runs",
             only(load("ablation_distance_vs_experiment_runs"))),
            ("distance_vs_experiment_exp", load("ablation_distance_vs_experiment_exp"))]
write("model_ablation_tables (figure 6).xlsx", ablation)
