"""analyse_ablation_hybrid on synthetic tables written the way ablate_hybrid writes them."""
import os

import numpy as np
import pandas as pd
import pytest

import ablation_tables as at
import analyse_ablation_hybrid as an
from test_ablation_tables import (HI, LO, N, T0, THR, WINDOW, Pre, flat, write_cycles)


def make_run(tmp, name, pt, array, k, extra_forward):
    """Ten cells on a row, cell 0 the ablated HC. The control has one forward event
    (cell 9, far); the ablation also has ``extra_forward`` (list of near cells)."""
    ctrl = {i: flat(LO) for i in range(10)}
    ctrl[0] = flat(HI)
    ctrl[9] = [LO] * 5 + [HI] * 4
    abl = {i: list(v) for i, v in ctrl.items()}
    for c in extra_forward:
        abl[c] = [LO] * 4 + [HI] * 5
    c_ab = write_cycles(tmp / (name + "_a.h5"), abl)
    c_ct = write_cycles(tmp / (name + "_c.h5"), ctrl)
    pre = Pre(list(range(10)), [HI] + [LO] * 9, list(range(10)), Lx=20.0)
    ev, cells, runs = at.run_tables(
        pre, c_ab, c_ct, T0, WINDOW, THR, 2.0,
        {"run_name": name, "stage": "P0", "array": array, "pT": pt, "k": k}, 0)
    d = tmp / "res" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"events": ev, "cells": cells, "runs": runs}, str(d / (name + ".pkl")))


@pytest.fixture
def results(tmp_path):
    n = 0
    for pt, extra in ((0.0, [1]), (0.01, [2, 3])):       # pT 0: one excess, 0.01: two
        for array in (0, 1, 2):
            for k in (1, 2):
                n += 1
                make_run(tmp_path, "r%d" % n, pt, array, k, extra)
    return str(tmp_path / "res")


def test_it_counts_the_excess(results):
    out, events, cells, runs = an.analyse(results, n_boot=50)
    s = {(x["pT"], x["direction"]): x for x in out["summary"]}
    f0, f1 = s[(0.0, "forward")], s[(0.01, "forward")]
    assert f0["n_runs"] == f1["n_runs"] == 6 and f0["n_arrays"] == 3
    assert f0["excess_events"] == 6 and f1["excess_events"] == 12     # 1 and 2 per run
    assert f0["excess_per_ablation"] == pytest.approx(1.0)
    assert f1["excess_per_ablation"] == pytest.approx(2.0)
    # the control's own event (cell 9) is in both runs of the pair and is not excess
    assert f0["events_ablation"] == 12 and f0["events_control"] == 6
    assert f0["lost_events"] == 0
    assert s[(0.0, "reverse")]["excess_events"] == 0


def test_the_excess_distance_is_in_L0(results):
    out, *_ = an.analyse(results, n_boot=50)
    s = {(x["pT"], x["direction"]): x for x in out["summary"]}
    # cell 1 is 1 lattice unit from the ablated cell; L0 = 2 -> 0.5. pT 0.01 has
    # cells 2 and 3: (2 + 3) / 2 / 2 = 1.25
    assert s[(0.0, "forward")]["excess_mean_distance_L0"] == pytest.approx(0.5)
    assert s[(0.01, "forward")]["excess_mean_distance_L0"] == pytest.approx(1.25)
    assert s[(0.0, "forward")]["excess_mean_hops"] == pytest.approx(1.0)


def test_bins_are_probabilities_over_cells_at_risk(results):
    out, *_ = an.analyse(results, n_boot=50)
    b = {(x["pT"], x["direction"]): x for x in out["summary"]}[(0.0, "forward")]["bins"]
    k, n = np.array(b["events_ablation"]), np.array(b["at_risk_ablation"])
    # 6 runs; the 9 cells that are not the ablated HC are all SCs at risk
    assert k.sum() == 12 and n.sum() == 6 * 9
    p = np.array(b["p_ablation"], float)
    assert np.all((p[np.isfinite(p)] >= 0) & (p[np.isfinite(p)] <= 1))
    d = np.array(b["p_difference"], float)
    assert np.nanmax(np.abs(d)) > 0                   # the ablation changed something


def test_the_comparison_and_the_bootstrap(results):
    out, *_ = an.analyse(results, n_boot=50)
    c = [x for x in out["comparison"] if x["direction"] == "forward"][0]
    assert c["n"] == [6, 12] and 0.0 <= c["ks_p"] <= 1.0 and c["wasserstein"] > 0
    s = out["summary"][0]
    lo, hi = s["excess_per_ablation_ci"]
    assert lo <= s["excess_per_ablation"] <= hi
    again, *_ = an.analyse(results, n_boot=50)
    assert again["summary"][0]["excess_per_ablation_ci"] == s["excess_per_ablation_ci"]


def test_no_tables_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        an.analyse(str(tmp_path))
