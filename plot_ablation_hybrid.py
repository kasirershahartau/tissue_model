"""Figure of the HC-ablation analysis (analyse_ablation_hybrid.py's output).

    python plot_ablation_hybrid.py ablation_analysis --out ablation_hybrid.png

One row per direction (forward SC -> HC, reverse HC -> SC), three columns:
  1. excess events (with ablation, not in the control) per ablation, by distance
     from the ablated HC, in L0, for each pT;
  2. the probability that a cell at that distance has the event, with ablation
     (solid) and in the control measured from the same site (dashed);
  3. the difference of the two: what the ablation added, cell for cell.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402

COLORS = ["#4C566A", "#D08770", "#5E81AC", "#A3BE8C"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", help="the prefix analyse_ablation_hybrid wrote (no .json)")
    ap.add_argument("--out", default="ablation_hybrid.png")
    a = ap.parse_args(argv)
    res = json.load(open(a.analysis + ".json"))
    pts = res["pts"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for row, direction in enumerate(("forward", "reverse")):
        for j, pt in enumerate(pts):
            s = next(x for x in res["summary"] if x["direction"] == direction and x["pT"] == pt)
            b = s["bins"]
            edges = np.asarray(b["edges_L0"], float)
            mid = 0.5 * (edges[:-1] + edges[1:])
            width = edges[1] - edges[0]
            col = COLORS[j % len(COLORS)]
            label = "pT = %g (%d excess in %d runs)" % (pt, s["excess_events"], s["n_runs"])
            ex = np.asarray(b["events_ablation"], float) - np.asarray(b["events_control"], float)
            axes[row, 0].bar(mid + (j - (len(pts) - 1) / 2) * width * 0.4,
                             ex / max(s["n_runs"], 1), width=width * 0.4, color=col, label=label)
            axes[row, 1].plot(mid, b["p_ablation"], "-o", color=col, ms=3, label="pT = %g, ablation" % pt)
            axes[row, 1].plot(mid, b["p_control"], "--", color=col, label="pT = %g, control" % pt)
            axes[row, 2].plot(mid, b["p_difference"], "-o", color=col, ms=3, label="pT = %g" % pt)
        axes[row, 0].set_ylabel("%s\nevents per ablation, ablation - control" % direction)
        axes[row, 1].set_ylabel("P(event | cell at distance)")
        axes[row, 2].set_ylabel("difference of the probabilities")
        axes[row, 2].axhline(0, color="0.6", lw=0.8)
        for col in range(3):
            axes[row, col].spines[["top", "right"]].set_visible(False)
            axes[row, col].legend(frameon=False, fontsize=8)
    for col in range(3):
        axes[1, col].set_xlabel("distance from the ablated HC (L0)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
