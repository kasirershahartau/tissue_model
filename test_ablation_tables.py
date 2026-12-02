"""ablation_tables: the endpoint rule, the excess against the control, and the
geometry of the distances, on small synthetic runs written as real cycles.h5
files (so CycleHistory and the fit's own calc_endpoint_transitions read them)."""
import numpy as np
import pandas as pd
import pytest

import ablation_tables as at
import cycle_record
from cell_measures import calc_endpoint_transitions

THR = 0.5
T0, WINDOW = 1.0, 4.0
TIMES = np.round(np.arange(1.0, 5.0 + 1e-9, 0.5), 6)      # cycles t0 .. t0 + window


def write_cycles(path, series, face_stress=0.0):
    """``series``: id -> list of delta, one per time in TIMES (NaN = gone).
    Every cell touches its neighbours on a chain, so the contact matrix exists."""
    ids = sorted(series)
    cells, contacts = [], []
    for k, t in enumerate(TIMES):
        present = [i for i in ids if not np.isnan(series[i][k])]
        for i in present:
            cells.append(dict(time=t, id=i, notch_level=0.1, delta_level=series[i][k],
                              repressor_level=0.1, atoh_level=0.0, area=1.0,
                              perimeter=4.0, face_stress=face_stress))
        for a, b in zip(present[:-1], present[1:]):
            contacts += [dict(time=t, id_a=a, id_b=b, length=1.0),
                         dict(time=t, id_a=b, id_b=a, length=1.0)]
    with pd.HDFStore(str(path), "w") as store:
        store.append("cells", pd.DataFrame(cells), data_columns=["time"], index=False)
        store.append("contacts", pd.DataFrame(contacts), data_columns=["time"], index=False)
    return cycle_record.CycleHistory(str(path))


class Pre:
    """The pre-ablation full frame: ids on a row along x, 1 apart, on a box of
    ``Lx``; the ablated cell is wherever the test puts it."""

    def __init__(self, ids, delta0, xs, Lx=10.0, Ly=10.0):
        n = len(ids)
        self.Lx, self.Ly = Lx, Ly
        self.face_df = pd.DataFrame({
            "id": ids, "unique_id": np.arange(n), "x": xs, "y": np.zeros(n),
            "delta_level": delta0, "notch_level": 0.1, "repressor_level": 0.1,
            "atoh_level": 0.0, "area": 1.0, "perimeter": 4.0, "num_sides": 6})
        m = np.zeros((n, n))
        for i in range(n - 1):
            m[i, i + 1] = m[i + 1, i] = 1.0
        self._m = m

    def get_contact_matrix(self):
        return self._m


def tables(tmp_path, abl, ctrl, delta0, xs, ablated, Lx=10.0, L0=2.0):
    ids = sorted(ctrl)
    c_ab = write_cycles(tmp_path / "abl.h5", abl)
    c_ct = write_cycles(tmp_path / "ctrl.h5", ctrl)
    pre = Pre(ids, delta0, xs, Lx=Lx)
    ev, cells, runs = at.run_tables(pre, c_ab, c_ct, T0, WINDOW, THR, L0,
                                    {"run_name": "r"}, ablated)
    return ev, cells, runs, c_ct


LO, HI = 0.1, 0.9
N = len(TIMES)


def flat(v):
    return [v] * N


class TestEndpointRule:
    def setup_method(self):
        # id: 0 ablated (HC); 1 SC->HC for good at t=2; 2 SC->HC->SC (transient);
        # 3 stays SC; 4 HC->SC for good (reverse); 5 SC->HC->SC->HC (forward, final
        # run starts at 4.0); 6 gone at the end
        self.ctrl = {
            0: flat(HI),
            1: [LO, LO, LO, HI, HI, HI, HI, HI, HI],
            2: [LO, HI, HI, LO, LO, LO, LO, LO, LO],
            3: flat(LO),
            4: [HI, HI, LO, LO, LO, LO, LO, LO, LO],
            5: [LO, HI, LO, LO, LO, LO, HI, HI, HI],
            6: [LO] * 8 + [np.nan],
        }
        self.delta0 = [HI, LO, LO, LO, HI, LO, LO]
        self.xs = [0, 1, 2, 3, 4, 5, 6]

    def test_the_outcomes(self, tmp_path):
        ev, cells, runs, _ = tables(tmp_path, self.ctrl, self.ctrl, self.delta0,
                                    self.xs, 0)
        out = cells[cells["run_type"] == "ablation"].set_index("id")["outcome"].to_dict()
        assert out == {1: "forward", 2: "transient", 3: "none", 4: "reverse",
                       5: "forward", 6: "removed"}

    def test_the_event_time_is_the_start_of_the_final_run(self, tmp_path):
        ev, *_ = tables(tmp_path, self.ctrl, self.ctrl, self.delta0, self.xs, 0)
        a = ev[ev["event_kind"] == "ablation"].set_index(["id", "direction"])
        assert a.loc[(1, "forward"), "t_event"] == pytest.approx(2.5)
        assert a.loc[(5, "forward"), "t_event"] == pytest.approx(4.0)
        assert a.loc[(4, "reverse"), "t_event"] == pytest.approx(2.0)
        assert a.loc[(5, "forward"), "n_crossings"] == 3
        assert a.loc[(1, "forward"), "n_crossings"] == 1
        # a transient is never an event
        assert 2 not in set(ev["id"])

    def test_it_is_the_fit_rule(self, tmp_path):
        """The control's counts are calc_endpoint_transitions' -- with the ablated
        cell (an HC that does not revert) in neither."""
        ev, cells, runs, ctrl = tables(tmp_path, self.ctrl, self.ctrl, self.delta0,
                                       self.xs, 0)
        ref = calc_endpoint_transitions(ctrl, T0, type_by="delta_level",
                                        threshold=THR, window=WINDOW)
        r = runs.iloc[0]
        assert r["control_forward"] == ref["forward"] == 2
        assert r["control_reverse"] == ref["reverse"] == 1

    def test_without_ablation_there_is_no_excess(self, tmp_path):
        ev, cells, runs, _ = tables(tmp_path, self.ctrl, self.ctrl, self.delta0,
                                    self.xs, 0)
        r = runs.iloc[0]
        assert (r["excess_forward"], r["excess_reverse"]) == (0, 0)
        assert (r["lost_forward"], r["lost_reverse"]) == (0, 0)
        assert not ev["is_excess"].any()


class TestForkFaithfulness:
    def test_the_pre_ablation_frame_is_the_controls_cycle(self, tmp_path):
        ctrl = {0: flat(HI), 1: flat(LO), 2: flat(LO)}
        _, _, runs, _ = tables(tmp_path, ctrl, ctrl, [HI, LO, LO], [0, 1, 2], 0)
        assert runs.iloc[0]["fork_max_abs_delta_diff"] == 0.0
        assert runs.iloc[0]["fork_cells_differ"] == 0

    def test_a_pre_frame_that_is_not_the_controls_is_flagged(self, tmp_path):
        ctrl = {0: flat(HI), 1: flat(LO), 2: flat(LO)}
        _, _, runs, _ = tables(tmp_path, ctrl, ctrl, [HI, 0.3, LO], [0, 1, 2], 0)
        assert runs.iloc[0]["fork_max_abs_delta_diff"] == pytest.approx(0.2)


class TestExcessAgainstTheControl:
    def test_an_extra_event_is_excess_and_a_missing_one_is_lost(self, tmp_path):
        ctrl = {0: flat(HI), 1: [LO] * 5 + [HI] * 4, 2: flat(LO), 3: flat(LO)}
        abl = {0: flat(HI),                       # 0 is ablated: its row is the control's
               1: flat(LO),                       # control event lost under ablation
               2: [LO] * 3 + [HI] * 6,            # extra forward event
               3: flat(LO)}
        ev, cells, runs, _ = tables(tmp_path, abl, ctrl, [HI, LO, LO, LO],
                                    [0, 1, 2, 3], 0)
        r = runs.iloc[0]
        assert r["excess_forward"] == 1 and r["lost_forward"] == 1
        ex = ev[(ev["event_kind"] == "ablation") & ev["is_excess"]]
        assert list(ex["id"]) == [2]
        lost = ev[ev["event_kind"] == "ablation_lost"]
        assert list(lost["id"]) == [1]
        # an event both runs have is not excess
        both = {0: flat(HI), 1: [LO] * 5 + [HI] * 4, 2: flat(LO), 3: flat(LO)}
        ev2, *_ = tables(tmp_path, both, ctrl, [HI, LO, LO, LO], [0, 1, 2, 3], 0)
        assert not ev2["is_excess"].any()

    def test_reverse_excess_is_counted_apart(self, tmp_path):
        ctrl = {0: flat(HI), 1: flat(HI), 2: flat(LO)}
        abl = {0: flat(HI), 1: [HI] * 4 + [LO] * 5, 2: flat(LO)}
        ev, cells, runs, _ = tables(tmp_path, abl, ctrl, [HI, HI, LO], [0, 1, 2], 0)
        r = runs.iloc[0]
        assert r["excess_reverse"] == 1 and r["excess_forward"] == 0


class TestGeometry:
    def test_distance_is_minimum_image(self, tmp_path):
        ctrl = {0: flat(HI), 1: flat(LO), 2: [LO] * 5 + [HI] * 4}
        # box 10: cell 2 at x=9.5 is 0.5 from the ablated cell at x=0.0 through
        # the edge (dx = -0.5), not 9.5; L0 = 2 -> 0.25
        ev, cells, *_ = tables(tmp_path, ctrl, ctrl, [HI, LO, LO], [0.0, 1.0, 9.5], 0)
        e = ev[(ev["event_kind"] == "ablation") & (ev["id"] == 2)].iloc[0]
        assert e["distance_lattice"] == pytest.approx(0.5)
        assert e["dx"] == pytest.approx(-0.5)
        assert e["distance_L0"] == pytest.approx(0.25)

    def test_hops_follow_the_contact_graph(self, tmp_path):
        ctrl = {i: flat(LO) for i in range(5)}
        ctrl[0] = flat(HI)
        ev, cells, *_ = tables(tmp_path, ctrl, ctrl, [HI, LO, LO, LO, LO],
                               [0, 1, 2, 3, 4], 0)
        hops = cells[cells["run_type"] == "ablation"].set_index("id")["hop_distance"]
        assert hops.to_dict() == {1: 1, 2: 2, 3: 3, 4: 4}

    def test_the_ablated_cell_is_no_row(self, tmp_path):
        ctrl = {i: flat(LO) for i in range(3)}
        ctrl[0] = flat(HI)
        ev, cells, runs, _ = tables(tmp_path, ctrl, ctrl, [HI, LO, LO], [0, 1, 2], 0)
        assert 0 not in set(cells["id"])
        assert runs.iloc[0]["ablated_id"] == 0
        assert runs.iloc[0]["n_cells_at_risk"] == 2

    def test_a_run_that_ends_before_the_window_raises(self, tmp_path):
        ctrl = {0: flat(HI), 1: flat(LO)}
        c = write_cycles(tmp_path / "c.h5", ctrl)
        pre = Pre([0, 1], [HI, LO], [0, 1])
        with pytest.raises(ValueError, match="before t0 \\+ window"):
            at.run_tables(pre, c, c, T0, WINDOW + 3.0, THR, 2.0, {}, 0)

    def test_an_ablated_id_that_is_not_in_the_frame_raises(self, tmp_path):
        ctrl = {0: flat(HI), 1: flat(LO)}
        c = write_cycles(tmp_path / "c.h5", ctrl)
        pre = Pre([0, 1], [HI, LO], [0, 1])
        with pytest.raises(ValueError, match="not a face"):
            at.run_tables(pre, c, c, T0, WINDOW, THR, 2.0, {}, 99)
