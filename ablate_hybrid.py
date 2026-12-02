"""HC ablation in the hybrid (time-scale-separated) model: the driver.

    # 1. audit the controls (read-only); it writes verify_controls.json
    python verify_controls.py --mechanics mech_v3.json --pt 0 <BEST> ...
    # 2. fork, ablate, run to t0 + window, write the tables
    export TISSUE_RESULTS_DIR=/data/ablation
    python ablate_hybrid.py --controls verify_controls.json \\
        --control-dir 0=/data/results --control-dir <BEST>=/data/reproduce \\
        --workers 46
    python ablate_hybrid.py ... --dry-run          # the plan and the chosen HCs
    python ablate_hybrid.py ... --tables-only      # rebuild the tables

What one run is. A control is a hybrid run that saved a full frame and its
resume state every time unit. An ablation run is a COPY of that folder resumed
from the last frame before t0: it continues the control's own trajectory (both
RNG streams, event order, adaptive dt) until the cycle at t0 has relaxed, keeps
that pre-ablation frame, removes one HC -- instantly on the signalling clock --
and runs on to t0 + window. ``run(ablation_time=...)`` does the ablation; this
file chooses the cell, prepares the copy, retries what an eviction cut, and
writes the tables (ablation_tables) beside the runs.

Which HC. The HCs at t0 (Delta above the threshold, read from the control's
own record at t0), ordered by their persistent ``id``, in a permutation seeded
by (pT, array): slot k takes element k-1 of it. A slot whose run FAILS (a
recorded exception: the cell was never removed, the topology broke) is retried
with the next element of its own stride, ``k-1 + 5 j``; an EVICTION is never a
failure -- it is resumed (or, when the ablation was not completed, redone from
the copy, which is deterministic).

Evictions. ``ablate_hybrid_state.jsonl`` records ``running`` / ``done`` /
``failed`` per run, append-only, a cut-off last line skipped. A run found
``running`` after a restart is NOT failed: if the ablation had completed and a
frame after t0 was saved, it is resumed from that frame; otherwise its folder is
deleted and the fork prepared again. A fork is prepared in ``<name>.copying`` and
renamed, so a half copy is never mistaken for a run.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cycle_record
import pt_fit_v3 as pf
import run_model
from run_model import RESULTS_DIR

PREFIX = "hyb3abl"
N_ABLATIONS = 5               # slots per (pT, array)
N_RETRIES = 2                 # a failed slot is retried this many times at most
HC_SEED_BASE = 20261203       # the choice of cells; independent of the runs' seeds
STATE = "ablate_hybrid_state%s.jsonl"
TABLES = "tables"
_TOL = 1e-6


# --------------------------------------------------------------------------
# which cell
# --------------------------------------------------------------------------
def eligible_hc_ids(control_folder, t0, threshold):
    """Persistent ids of the HCs at t0, sorted: Delta above the threshold on the
    control's own record of that cycle."""
    h = cycle_record.CycleHistory(os.path.join(control_folder, cycle_record.CYCLES_FILE))
    fd = h.retrieve(t0).face_df
    ids = fd["id"].to_numpy(np.int64)[fd["delta_level"].to_numpy(float) > threshold]
    return sorted(int(i) for i in ids)


def hc_permutation(stage, array, pt, ids, base=HC_SEED_BASE):
    """The seeded order the slots draw their cells from. The seed depends on
    (stage, array, pT) and on nothing else -- not on the run's own seed, which
    stays out of every choice."""
    seed = np.random.SeedSequence(
        [int(base), pf.STAGES.index(stage), int(array),
         int(round(float(pt) * 1e6))]).generate_state(1)[0]
    ids = list(ids)
    return [ids[i] for i in np.random.RandomState(int(seed)).permutation(len(ids))]


def slot_candidates(perm, k, n_slots=N_ABLATIONS, retries=N_RETRIES):
    """Cells slot ``k`` (1-based) may use, in order: its own element, then the
    next ones of its stride."""
    out = []
    for j in range(retries + 1):
        i = (k - 1) + n_slots * j
        if i < len(perm):
            out.append(perm[i])
    return out


def ablation_run_name(control_name, k, cell):
    """``hyb3abl_<control's name after hyb3_>_k<k>_c<id>``: the control's hash
    makes it unique to the array, pT, mechanics and LI values."""
    if not control_name.startswith(pf.PREFIX + "_"):
        raise ValueError("%r is not a %s run" % (control_name, pf.PREFIX))
    return "%s_%s_k%d_c%d" % (PREFIX, control_name[len(pf.PREFIX) + 1:], k, int(cell))


# --------------------------------------------------------------------------
# the run's arguments: the pT fit's, plus the fork
# --------------------------------------------------------------------------
def run_args(task):
    """``(positional, keyword)`` for run_model.run: exactly pt_fit_v3.run_one's
    (test_ablate_hybrid compares them), plus the resume and the ablation."""
    m, li = task["mech"], task["li"]
    pos = (pf._gamma_sc(m, task["initial"]), m["R_gamma"], m["alphaHC"], task["pt"])
    kw = dict(
        initial_sheet_name=task["initial"], name=task["name"],
        stress_dependent=task["pt"] > 0, dimensionless_stress=True,
        li_interval=pf.LI_INTERVAL, t_end=task["t_end"],
        max_relaxation_time=pf.MAX_RELAXATION_TIME,
        quasi_static_threshold=pf.RELAX_THRESHOLD,
        steady_state_statistic=pf.RELAX_STATISTIC,
        save_interval=task["save_interval"], divisions=False,
        line_tension=None, bending=None, shape_index=0.0,
        preferred_area_per_cell=True,
        notch_sensitivity=li["pS"], repressor_sensitivity=li["pR"],
        atoh_sensitivity=li["pD"], randomize_notch_delta_levels=True,
        initial_notch_delta_level=pf.INITIAL_LI_LEVEL,
        reuse_existing_run=False, fit_outputs_only=True,
        seed=int(task["seed"]))
    return pos, kw


def fork_kwargs(task, resume_time=None):
    """What turns the control's run into this ablation's. Before the ablation has
    happened (``resume_time`` None): resume the copy from the last frame before
    t0 and ablate at t0. After it (an eviction cut the run later): a plain resume
    from ``resume_time``, the latest frame the resume sidecar can continue from
    exactly -- named, not "the last frame", which may be one a kill cut short."""
    kw = dict(continue_existing_run=True)
    if resume_time is not None:
        kw["continue_from_time"] = float(resume_time)
    else:
        kw.update(continue_from_time=float(task["resume_frame"]),
                  ablated_cells=[int(task["cell"])], ablation_time=float(task["t0"]))
    return kw


# --------------------------------------------------------------------------
# the state record
# --------------------------------------------------------------------------
def _state_path(results_dir, tag=""):
    return os.path.join(results_dir, STATE % tag)


def append_state(results_dir, rec, tag=""):
    with open(_state_path(results_dir, tag), "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_state(results_dir, tag=""):
    """name -> last record. A line cut short by an eviction is skipped."""
    out = {}
    path = _state_path(results_dir, tag)
    if not os.path.isfile(path):
        return out
    with open(path) as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out[rec.get("name")] = rec
    return out


def ablation_completed(folder, t0):
    """The frame to resume from when the run's log says the cell is gone AND the
    archive holds a frame after t0 that a resume can continue from exactly --
    else None. The pre-ablation frame at t0 is NOT such a frame: resumed from it,
    the run would take its lateral-inhibition step on the intact tissue."""
    log = os.path.join(folder, "debug.log")
    if not os.path.isfile(log):
        return None
    from solvers import ABLATION_DONE_MARKER
    with open(log, errors="replace") as fh:
        if ABLATION_DONE_MARKER not in fh.read():
            return None
    t = run_model._latest_resumable_time(folder)
    return t if t is not None and t > float(t0) + _TOL else None


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------
def _prepare_fork(src, dst):
    tmp = dst + ".copying"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    os.rename(tmp, dst)


def execute(task):
    """Fork, ablate and run one slot to t0 + window. Never raises: a failure is a
    record. ``task`` carries everything (see :func:`build_task`)."""
    res_dir, name = task["results_dir"], task["name"]
    folder = os.path.join(res_dir, name)
    out = {k: task[k] for k in ("name", "k", "cell", "pt", "array", "stage", "t0",
                                "resume_frame", "control")}
    t = time.time()
    try:
        append_state(res_dir, dict(out, status="running", time=time.time()),
                     task.get("tag", ""))
        resume_at = (ablation_completed(folder, task["t0"])
                     if os.path.isdir(folder) else None)
        if resume_at is None:
            if os.path.isdir(folder):
                shutil.rmtree(folder)              # an unfinished ablation: redo it
            _prepare_fork(os.path.join(task["control_dir"], task["control"]), folder)
        pos, kw = run_args(task)
        kw.update(fork_kwargs(task, resume_at))
        run_model.run(*pos, **kw)
        out["status"] = "done"
    except Exception as exc:                                      # noqa: BLE001
        out["status"] = "failed"
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
    out["wall_s"] = round(time.time() - t, 1)
    out["time"] = time.time()
    append_state(res_dir, out, task.get("tag", ""))
    return out


def build_task(entry, k, cell, cell_seed_info, results_dir, control_dir,
               mechanics, li, t_end, tag=""):
    """One slot's task from a verify_controls entry."""
    initial = pf.initial_morphology_name(entry["array"], entry["stage"])
    mech = pf.mechanics_for_run(mechanics[entry["stage"]])
    name = ablation_run_name(entry["name"], k, cell)
    return {"name": name, "control": entry["name"], "control_dir": control_dir,
            "results_dir": results_dir, "stage": entry["stage"],
            "array": int(entry["array"]), "pt": float(entry["pt"]), "k": int(k),
            "cell": int(cell), "t0": float(entry["t0"]),
            "resume_frame": float(entry["resume_frame"]), "initial": initial,
            "mech": dict(mech), "li": dict(li), "t_end": float(t_end),
            "save_interval": float(pf.DENSE_SAVE_INTERVAL),
            "seed": pf.run_seed(entry["stage"], entry["array"], 1),
            "hc_choice": cell_seed_info, "tag": tag}


def plan(entries, control_dirs, results_dir, mechanics, li, n_slots, tag=""):
    """For every control: its eligible HCs, the permutation, and the tasks of
    the slots not yet done -- a failed slot's next candidate included."""
    state = read_state(results_dir, tag)
    tasks, groups = [], []
    for e in entries:
        cdir = control_dirs[_pt_key(e["pt"])]
        cfolder = os.path.join(cdir, e["name"])
        ids = eligible_hc_ids(cfolder, e["t0"], li["pD"])
        perm = hc_permutation(e["stage"], e["array"], e["pt"], ids)
        info = {"n_eligible_hcs": len(ids), "hc_seed_base": HC_SEED_BASE}
        slots = []
        for k in range(1, n_slots + 1):
            cands = slot_candidates(perm, k, n_slots)
            chosen = None
            for cell in cands:
                nm = ablation_run_name(e["name"], k, cell)
                st = state.get(nm, {}).get("status")
                if st == "done":
                    chosen = ("done", cell, nm)
                    break
                if st == "failed":
                    continue                       # try the next candidate
                chosen = ("todo", cell, nm)        # pending or running (an eviction)
                break
            if chosen is None:
                slots.append((k, "exhausted", None, None))
            else:
                slots.append((k,) + chosen)
                if chosen[0] == "todo":
                    tasks.append(build_task(e, k, chosen[1], info, results_dir, cdir,
                                            mechanics, li, e["t0"] + e["window"], tag))
        groups.append({"control": e["name"], "eligible": len(ids), "slots": slots})
    return tasks, groups


def _pt_key(pt):
    return "%g" % float(pt)


def table_path(results_dir, name):
    return os.path.join(results_dir, TABLES, name + ".pkl")


def build_tables(task):
    """The three tables of one finished run, written atomically. Separate from
    the simulation so a failure here costs no simulation."""
    import pandas as pd
    import ablation_tables as at
    from history_io import load_history_file
    res_dir = task["results_dir"]
    folder = os.path.join(res_dir, task["name"])
    ctrl_folder = os.path.join(task["control_dir"], task["control"])
    abl_cycles = cycle_record.CycleHistory(os.path.join(folder, cycle_record.CYCLES_FILE))
    ctl_cycles = cycle_record.CycleHistory(os.path.join(ctrl_folder, cycle_record.CYCLES_FILE))
    hist = load_history_file(folder)
    pre = hist.retrieve(task["t0"])
    pre.arrange_sheet_from_history()
    L0 = float(run_model._recorded_L0(task["control"]))
    meta = {"run_name": task["name"], "control_name": task["control"],
            "stage": task["stage"], "initial_array": task["initial"],
            "array": task["array"], "pT": task["pt"], "k": task["k"],
            "run_seed": task["seed"], "hc_choice_seed": HC_SEED_BASE,
            "li_pS": task["li"]["pS"], "li_pR": task["li"]["pR"],
            "li_pD": task["li"]["pD"], "gamma_tilde": task["mech"].get("gammaTilde"),
            "alphaHC": task["mech"]["alphaHC"], "R_gamma": task["mech"]["R_gamma"],
            "n_eligible_hcs": task["hc_choice"]["n_eligible_hcs"]}
    ev, cells, runs = at.run_tables(pre, abl_cycles, ctl_cycles, task["t0"],
                                    task["t_end"] - task["t0"], task["li"]["pD"],
                                    L0, meta, task["cell"])
    path = table_path(res_dir, task["name"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    pd.to_pickle({"events": ev, "cells": cells, "runs": runs}, tmp)
    os.replace(tmp, path)
    return path


def _build_tables_safe(task):
    try:
        return task["name"], build_tables(task), None
    except Exception as exc:                                      # noqa: BLE001
        return task["name"], None, "%s: %s" % (type(exc).__name__, exc)


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", required=True, help="verify_controls.json")
    ap.add_argument("--control-dir", dest="control_dirs", action="append", default=[],
                    metavar="PT=DIR", help="where the controls of that pT live")
    ap.add_argument("--mechanics", required=True)
    ap.add_argument("--li", type=float, nargs=3, metavar=("pS", "pR", "pD"))
    ap.add_argument("--ablations", type=int, default=N_ABLATIONS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--arrays", type=int, nargs="+")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry-run", dest="dry", action="store_true")
    ap.add_argument("--tables-only", dest="tables_only", action="store_true")
    a = ap.parse_args(argv)

    if os.path.abspath(RESULTS_DIR) != os.path.abspath(
            os.environ.get("TISSUE_RESULTS_DIR", RESULTS_DIR)):
        ap.error("RESULTS_DIR disagrees with TISSUE_RESULTS_DIR")
    report = json.load(open(a.controls))
    bad = [c["name"] for c in report["controls"] if not c["ok"]]
    if bad:
        ap.error("verify_controls.json has failed controls: %s" % bad)
    # where each pT's controls are: what the audit recorded, unless overridden
    control_dirs = {_pt_key(c["pt"]): c["dir"] for c in report["controls"] if c.get("dir")}
    for item in a.control_dirs:
        pt, _, d = item.partition("=")
        control_dirs[_pt_key(float(pt))] = d
    entries = [dict(c, window=report["window"]) for c in report["controls"]
               if a.arrays is None or c["array"] in a.arrays]
    missing = sorted({_pt_key(e["pt"]) for e in entries} - set(control_dirs))
    if missing:
        ap.error("no --control-dir for pT %s" % missing)
    mechanics, _sha = pf.load_mechanics(a.mechanics, [report["stage"]])
    li = dict(pf.FIT_LI) if a.li is None else dict(zip(("pS", "pR", "pD"), a.li))
    if li != report["li"]:
        ap.error("--li %s is not the LI the controls were audited with (%s)"
                 % (li, report["li"]))
    tasks, groups = plan(entries, control_dirs, RESULTS_DIR, mechanics, li,
                         a.ablations, a.tag)
    n_done = sum(1 for g in groups for s in g["slots"] if s[1] == "done")
    print("[ablate] %d control(s), %d slot(s) each; %d done, %d to run; results %s"
          % (len(groups), a.ablations, n_done, len(tasks), RESULTS_DIR))
    for g in groups:
        print("  %s: %d HCs; slots %s" % (g["control"], g["eligible"],
              " ".join("%d:%s%s" % (s[0], s[1], "" if s[2] is None else "(c%d)" % s[2])
                       for s in g["slots"])))
    if a.dry:
        return 0

    def tables_for(names_tasks):
        todo = [t for t in names_tasks if not os.path.isfile(table_path(RESULTS_DIR, t["name"]))]
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
            for name, path, err in pool.map(_build_tables_safe, todo):
                print("[ablate] tables %s %s" % (name, path or "FAILED: %s" % err), flush=True)

    if not a.tables_only:
        rounds = 0
        while tasks and rounds <= N_RETRIES:
            rounds += 1
            print("[ablate] round %d: %d run(s) on %d worker(s)"
                  % (rounds, len(tasks), a.workers), flush=True)
            with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
                for rec in pool.map(execute, tasks):
                    print("[ablate] %-6s %s  %.0f s  %s" % (
                        rec["status"].upper(), rec["name"], rec["wall_s"],
                        rec.get("error", "")), flush=True)
            tasks, groups = plan(entries, control_dirs, RESULTS_DIR, mechanics, li,
                                 a.ablations, a.tag)
    # tables for every run the state calls done
    state = read_state(RESULTS_DIR, a.tag)
    done_tasks = []
    for e in entries:
        cdir = control_dirs[_pt_key(e["pt"])]
        ids = eligible_hc_ids(os.path.join(cdir, e["name"]), e["t0"], li["pD"])
        perm = hc_permutation(e["stage"], e["array"], e["pt"], ids)
        for k in range(1, a.ablations + 1):
            for cell in slot_candidates(perm, k, a.ablations):
                nm = ablation_run_name(e["name"], k, cell)
                if state.get(nm, {}).get("status") == "done":
                    done_tasks.append(build_task(
                        e, k, cell, {"n_eligible_hcs": len(ids)}, RESULTS_DIR,
                        cdir, mechanics, li, e["t0"] + e["window"], a.tag))
                    break
    tables_for(done_tasks)
    open_slots = sum(1 for g in groups for s in g["slots"] if s[1] in ("todo", "exhausted"))
    print("[ablate] %d run(s) done; %d slot(s) still open"
          % (len(done_tasks), open_slots))
    return 0 if not open_slots else 1


if __name__ == "__main__":
    sys.exit(main())
