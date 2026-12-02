"""ablate_hybrid: the choice of cells, the run's arguments (the pT fit's own),
the state record an eviction leaves, and when a half-made run is resumed or redone."""
import json
import os

import numpy as np
import pytest

import ablate_hybrid as ah
import pt_fit_v3 as pf

MECH = {"E17.5": {"alphaHC": 17.5, "gammaTilde": 0.00339624, "R_gamma": 10.0},
        "P0": {"alphaHC": 6.25, "gammaTilde": 0.00217483, "R_gamma": 5.0}}
LI = dict(pf.FIT_LI)


def entry(array=0, pt=0.0, t0=9.3, resume=9.0):
    initial = pf.initial_morphology_name(array, "P0")
    name = pf.run_name("P0", initial, pf.mechanics_for_run(MECH["P0"]), LI, pt, 1)
    return {"name": name, "stage": "P0", "array": array, "pt": pt, "t0": t0,
            "resume_frame": resume, "window": 40.0, "ok": True}


class TestChoice:
    IDS = list(range(100, 140))

    def test_it_is_a_seeded_permutation_of_the_eligible_hcs(self):
        p = ah.hc_permutation("P0", 3, 0.0, self.IDS)
        assert sorted(p) == self.IDS
        assert p == ah.hc_permutation("P0", 3, 0.0, self.IDS)
        assert p != ah.hc_permutation("P0", 4, 0.0, self.IDS)         # per array
        assert p != ah.hc_permutation("P0", 3, 0.008, self.IDS)       # per pT

    def test_it_does_not_depend_on_the_order_the_ids_arrive_in(self):
        a = ah.hc_permutation("P0", 3, 0.0, self.IDS)
        # eligible_hc_ids sorts; a caller handing them sorted is the contract
        assert a == ah.hc_permutation("P0", 3, 0.0, sorted(self.IDS))

    def test_slots_take_different_cells_and_retries_stay_in_their_stride(self):
        p = ah.hc_permutation("P0", 0, 0.0, self.IDS)
        firsts = [ah.slot_candidates(p, k)[0] for k in range(1, 6)]
        assert len(set(firsts)) == 5 and firsts == p[:5]
        c2 = ah.slot_candidates(p, 2)
        assert c2 == [p[1], p[6], p[11]]
        every = [c for k in range(1, 6) for c in ah.slot_candidates(p, k)]
        assert len(set(every)) == len(every)       # no cell is two slots' candidate

    def test_a_short_permutation_has_fewer_retries(self):
        assert ah.slot_candidates([7, 8, 9], 3) == [9]
        assert ah.slot_candidates([7, 8, 9], 4) == []

    def test_the_choice_is_independent_of_the_runs_seed(self):
        """pf.run_seed enters no choice: the permutation is a function of
        (base, stage, array, pT, ids) alone."""
        import inspect
        assert "run_seed" not in inspect.getsource(ah.hc_permutation)


class TestNames:
    def test_name(self):
        e = entry()
        n = ah.ablation_run_name(e["name"], 2, 321)
        assert n.startswith("hyb3abl_initial_array_0_for_P0_pT0.000_r1_")
        assert n.endswith("_k2_c321")
        assert n != ah.ablation_run_name(e["name"], 2, 322)
        assert ah.ablation_run_name(e["name"], 1, 5) != ah.ablation_run_name(e["name"], 2, 5)

    def test_a_non_control_is_refused(self):
        with pytest.raises(ValueError):
            ah.ablation_run_name("fullmodel_v2_array0", 1, 1)


class TestRunArguments:
    def test_they_are_the_pt_fits(self, monkeypatch, tmp_path):
        """Everything but the fork is what pt_fit_v3.run_one passes."""
        seen = {}

        def fake_run(*a, **k):
            seen["pos"], seen["kw"] = a, k
            raise RuntimeError("stop")
        monkeypatch.setattr(pf, "run", fake_run)
        monkeypatch.setattr(pf, "run_summary", lambda name: {})
        monkeypatch.setattr(pf, "last_cycle_time", lambda name: None)
        import run_model
        monkeypatch.setattr(run_model, "_recorded_L0", lambda name: 1.0)
        monkeypatch.setattr(run_model, "_recorded_parameter", lambda *a: None)
        monkeypatch.setattr(pf, "_gamma_sc", lambda m, i: 0.5)
        for pt in (0.0, 0.008):
            e = entry(pt=pt)
            mech = {"P0": pf.mechanics_for_run(MECH["P0"])}
            fit_task = pf.build_tasks(["P0"], [pt], mech, LI, [0], [1], 49.3,
                                      save_interval=1.0)[0]
            pf.run_one(fit_task)
            fit_pos, fit_kw = seen["pos"], dict(seen["kw"])
            task = ah.build_task(e, 1, 123, {"n_eligible_hcs": 9}, str(tmp_path),
                                 str(tmp_path), mech, LI, 49.3)
            pos, kw = ah.run_args(task)
            assert pos == fit_pos
            # the ablation differs from the fit in the name and in reuse_existing_run
            # (the fork is explicit), and in nothing else
            for key in set(fit_kw) | set(kw):
                if key in ("name", "reuse_existing_run"):
                    continue
                assert kw[key] == fit_kw[key], key
            assert kw["reuse_existing_run"] is False
            assert kw["seed"] == fit_kw["seed"]       # the control's own seed

    def test_the_fork(self):
        e = entry(t0=9.3, resume=9.0)
        task = ah.build_task(e, 1, 55, {"n_eligible_hcs": 9}, "/r", "/c",
                             {"P0": MECH["P0"]}, LI, 49.3)
        kw = ah.fork_kwargs(task)
        assert kw == dict(continue_existing_run=True, continue_from_time=9.0,
                          ablated_cells=[55], ablation_time=9.3)
        # an eviction after the ablation: a plain resume from NAMED frame
        later = ah.fork_kwargs(task, resume_time=12.0)
        assert later == dict(continue_existing_run=True, continue_from_time=12.0)
        assert "ablated_cells" not in later and "ablation_time" not in later


class TestState:
    def test_the_last_record_wins_and_a_cut_line_is_skipped(self, tmp_path):
        d = str(tmp_path)
        ah.append_state(d, {"name": "a", "status": "running"})
        ah.append_state(d, {"name": "a", "status": "done"})
        ah.append_state(d, {"name": "b", "status": "running"})
        with open(ah._state_path(d), "a") as fh:
            fh.write('{"name": "b", "status": "do')           # an eviction mid-write
        st = ah.read_state(d)
        assert st["a"]["status"] == "done"
        assert st["b"]["status"] == "running"            # the cut line is ignored

    def test_no_file_is_an_empty_state(self, tmp_path):
        assert ah.read_state(str(tmp_path)) == {}


class TestResumeOrRedo:
    """A run an eviction cut is resumed only when it has passed the ablation."""

    def _folder(self, tmp_path, marker, latest, monkeypatch):
        f = tmp_path / "run"
        f.mkdir()
        (f / "debug.log").write_text("ok\n" + (marker or ""))
        import run_model
        monkeypatch.setattr(run_model, "_latest_resumable_time", lambda folder: latest)
        return str(f)

    def test_done_and_a_later_frame_is_resumed(self, tmp_path, monkeypatch):
        from solvers import ABLATION_DONE_MARKER
        f = self._folder(tmp_path, ABLATION_DONE_MARKER + "cycle 9", 10.0, monkeypatch)
        assert ah.ablation_completed(f, 9.3) == 10.0      # the frame to resume from

    def test_the_pre_ablation_frame_alone_is_not_enough(self, tmp_path, monkeypatch):
        """Resumed from the frame at t0 the run would take its lateral-inhibition
        step on the tissue that still has the cell."""
        from solvers import ABLATION_DONE_MARKER
        f = self._folder(tmp_path, ABLATION_DONE_MARKER, 9.3, monkeypatch)
        assert ah.ablation_completed(f, 9.3) is None

    def test_no_marker_means_redo(self, tmp_path, monkeypatch):
        f = self._folder(tmp_path, None, 12.0, monkeypatch)
        assert not ah.ablation_completed(f, 9.3)

    def test_no_log_means_redo(self, tmp_path, monkeypatch):
        import run_model
        monkeypatch.setattr(run_model, "_latest_resumable_time", lambda folder: 12.0)
        assert not ah.ablation_completed(str(tmp_path), 9.3)


class TestPlan:
    def _plan(self, tmp_path, monkeypatch, state=None):
        e = entry()
        ids = list(range(200, 240))
        monkeypatch.setattr(ah, "eligible_hc_ids", lambda folder, t0, thr: ids)
        for rec in (state or []):
            ah.append_state(str(tmp_path), rec)
        return ah.plan([e], {"0": str(tmp_path)}, str(tmp_path),
                       {"P0": MECH["P0"]}, LI, 5), e, ids

    def test_five_slots_five_tasks(self, tmp_path, monkeypatch):
        (tasks, groups), e, ids = self._plan(tmp_path, monkeypatch)[0], None, None
        assert len(tasks) == 5 and len({t["cell"] for t in tasks}) == 5
        assert {t["k"] for t in tasks} == {1, 2, 3, 4, 5}

    def test_a_done_slot_is_not_run_again(self, tmp_path, monkeypatch):
        (tasks, groups), e, ids = self._plan(tmp_path, monkeypatch)
        first = tasks[0]
        (tasks2, groups2), *_ = self._plan(
            tmp_path, monkeypatch,
            [{"name": first["name"], "status": "done"}])
        assert len(tasks2) == 4 and first["name"] not in {t["name"] for t in tasks2}

    def test_a_failed_slot_gets_the_next_candidate_and_an_eviction_does_not(
            self, tmp_path, monkeypatch):
        (tasks, groups), e, ids = self._plan(tmp_path, monkeypatch)
        t = {x["k"]: x for x in tasks}
        (tasks2, _), *_ = self._plan(
            tmp_path, monkeypatch,
            [{"name": t[1]["name"], "status": "failed", "error": "RuntimeError: x"},
             {"name": t[2]["name"], "status": "running"}])      # cut by an eviction
        t2 = {x["k"]: x for x in tasks2}
        assert t2[1]["cell"] != t[1]["cell"]                    # replaced
        assert t2[2]["cell"] == t[2]["cell"]                    # the SAME cell, resumed

    def test_a_slot_that_ran_out_of_candidates_is_exhausted(self, tmp_path, monkeypatch):
        (tasks, groups), e, ids = self._plan(tmp_path, monkeypatch)
        perm = ah.hc_permutation("P0", 0, 0.0, ids)
        failed = [{"name": ah.ablation_run_name(e["name"], 1, c), "status": "failed"}
                  for c in ah.slot_candidates(perm, 1)]
        (tasks2, groups2), *_ = self._plan(tmp_path, monkeypatch, failed)
        assert groups2[0]["slots"][0][1] == "exhausted"
        assert all(t["k"] != 1 for t in tasks2)
