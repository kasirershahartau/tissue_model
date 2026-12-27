"""Re-measure the 60 local pT = 0.08556 archives with build_fullmodel_table.one_run
(the same code that measured the cloud rows) and score them, writing ONLY to the
scratchpad, so the cloud-measured and archive-measured versions can be compared."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

import build_fullmodel_table as bft
from build_experimental_tables import read_table

R = os.environ["TISSUE_RESULTS_DIR"]
OUT = r"D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\remeasure_0.08556.pkl"

if __name__ == "__main__":
    runs = read_table(os.path.join(R, "fullmodel_runs.pkl"))
    names = sorted(runs.loc[np.isclose(runs.psigma, 0.08556), "model_name"])
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(bft.one_run, [(n, bft.THRESHOLD) for n in names]))
    rows = [r[0] if isinstance(r, tuple) else r for r in res]
    df = pd.DataFrame(rows)
    df.to_pickle(OUT)
    print("measured", len(df), "errors:", int((df.get("error", "").fillna("") != "").sum()))
