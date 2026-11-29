"""The mechanosensitivity (pT) fit of the hybrid model, v3.

    python pt_fit_v3.py --pilot --workers 4                  # cost and t0, pT = 0
    python pt_fit_v3.py --pt 0 0.06 0.08 0.10 --workers 6    # simulate
    python pt_fit_v3.py --pt 0 0.06 0.08 0.10 --score-only   # score what exists
    python pt_fit_v3.py --t0-check --pilot                    # t0 vs the window
    # re-run one run from its recorded seed into another results dir
    # (TISSUE_RESULTS_DIR) and compare; --dense also saves every cycle in full
    python pt_fit_v3.py --replay <run name> --from <fit results dir> [--dense]

Two changes from the phase-1 hybrid model (decided 2026-11-25):

1. TIME-SCALE SEPARATION. Mechanical relaxation takes minutes, Notch
   signalling hours. Each cycle relaxes the mechanics, lateral inhibition
   frozen, to the mechanical fit's criterion (median vertex speed < 1e-3 for 4
   steps), then integrates the lateral-inhibition equations for a FIXED
   ``LI_INTERVAL`` on the relaxed geometry (run(li_interval=...)). The clock is
   signalling time; mechanical time does not advance it. Phase 1 instead
   integrated lateral inhibition over the mechanical steps themselves: its
   quasi-static gate compared one step's displacement with 0.03 while the
   solver caps a step at 0.0125, so the gate was always open.

2. A FIXED END AND THE EXPERIMENT'S OBSERVATION WINDOW. Runs go to ``T_END``
   rather than stopping at lateral-inhibition steady state. Scoring picks each
   run's initial frame t0 as before (the frame whose HC:HC / HC:SC pair
   composition best matches the experiments' first frames), but only among
   frames with t0 + DIFFERENTIATION_WINDOW inside the run, and counts
   differentiation events within [t0, t0 + 40]: 48 h of live imaging at
   gamma_R = ln 2 / 0.85 h is 39.1 time units, rounded to 40.

3. A DIMENSIONLESS STRESS GATE (2026-11-29). The gate reads the face stress
   with every length in units of the mean initial perimeter L0, as the SI
   does: sum T l / (alpha_SC L0^4) (``STRESS_UNIT``). pT is therefore in those
   units, and is NOT comparable with a phase-1 pT, which was in lattice units.

THE OBJECTIVE is J_patterns summed over the stages, score1 + score2 of
:func:`post_processing.compare_full_model_differentiation_to_experiments`
(J_initial and J_diff, SI Eq. 45), with each array's repeats averaged before
the statistics (see ``score_psigma_pooled``). Score 3 is recorded, not fitted.

PARAMETERS. The lateral-inhibition values (pS, pR, and the Delta threshold pD,
which is also the Atoh1 half-max that sets each cell's mechanics) are the
E17.5 fit's, used for both stages; the mechanics are each stage's own fit, A0
per cell as in the v3 mechanical fit. Both are inputs (``--li``,
``--mechanics``). The PILOT_* values below are placeholders for the pilot
only -- the phase-1 lateral-inhibition values (fitted at Hill exponent 3 and
the phase-1 rates) and the v2 mechanical fit -- and the scoring refuses to
run on them.

STORAGE. A full frame is ~5 MB (most of it virtual vertices), so a run keeps
one every ``SAVE_INTERVAL`` (and its last) in ``history.hf5`` -- for
inspection and resumes -- while ``cycles.h5`` records every cycle what the
scoring reads (cycle_record): ~70 MB a run instead of ~2.7 GB.

REPRODUCIBILITY. Every run records its seed (parameters.txt), and its inputs
go to ``pt_fit_v3_runs<tag>.jsonl`` as it finishes. An interrupted run is
resumed only from a frame whose resume state was saved, so its continuation is
the original trajectory and the finished run is the one its seed gives.
``--replay`` re-runs a run from its seed and checks the compact record and
every shared full frame bit for bit; ``--dense`` makes the replay save EVERY
cycle in full (the saving cadence does not touch the dynamics -- the replay
checks that too), which is how to get full frames of the chosen pT's runs.
"""
import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import cycle_record
from history_io import RESULTS_DIR, load_history_file
from post_processing import (DIFFERENTIATION_WINDOW, initial_morphology_name,
                             compare_full_model_differentiation_to_experiments)
from run_model import run, _psigma_tag
from lateral_inhibition_model import HILL_EXPONENT, TAU_N, TAU_D, BETA

STAGES = ("E17.5", "P0")

#: Signalling time per cycle: ~7 min at gamma_R = 0.816/h. Longer than a
#: mechanical relaxation (minutes), ten times shorter than the fastest
#: lateral-inhibition rate (the repressor's, 1 in these units).
LI_INTERVAL = 0.1
#: Full frames every 5 units (and the last); every cycle goes to cycles.h5.
SAVE_INTERVAL = 5.0
#: Run end, in signalling time. PROVISIONAL until the pilot has measured
#: where t0 falls: it must exceed the latest t0 by the 40-unit window.
T_END = 60.0
#: The mechanical fit's relaxation criterion.
RELAX_STATISTIC = "median"
RELAX_THRESHOLD = 1e-3
#: Cap on one relaxation, in mechanical time. The FIRST relaxation starts from
#: the initial array and is the mechanical fit's base run (t ~ 27.5 on E17.5
#: array 4); later ones only absorb one cycle's change.
MAX_RELAXATION_TIME = 100.0
#: U(0, x) initial Notch, Delta and repressor levels, SI 5.
INITIAL_LI_LEVEL = 0.01
#: The mechanosensitive gate reads the SI's DIMENSIONLESS face stress, every
#: length in units of the mean initial perimeter L0: sum T l / (alpha_SC L0^4)
#: (run(dimensionless_stress=True)). Phase 1 divided by L0 only, which left
#: it in lattice units -- ~L0^3 = 40x larger, and ~11% larger at E17.5 than
#: at P0 just from the arrays' length scales, which one shared pT cannot absorb.
STRESS_UNIT = "alpha_SC*L0^4"
N_ARRAYS = 10
N_REPEATS = 3
PREFIX = "hyb3"
RUNS = "pt_fit_v3_runs%s.jsonl"
SCORES = "pt_fit_v3_scores%s.json"
OBJECTIVE_TERMS = ("score1", "score2")

#: PILOT ONLY. Phase-1 lateral-inhibition values (fitted at l = 3 with the
#: phase-1 rates), and the v2 mechanical fit (alpha_HC, Gamma_SC, R_gamma).
PILOT_LI = {"pS": 0.1, "pR": 0.3, "pD": 0.355079}
PILOT_MECHANICS = {"E17.5": {"alphaHC": 3.5, "gammaSC": 0.0105, "R_gamma": 6.746},
                   "P0": {"alphaHC": 1.757, "gammaSC": 0.0105, "R_gamma": 3.851}}


def _gamma_sc(mech, initial):
    """The raw lattice-unit gammaSC a pattern runs at. A mechanical fit from
    2026-11-29 on reports the DIMENSIONLESS ``gammaTilde``; each pattern then
    runs at Gamma~ L0^2 (L0 = its mean initial perimeter), exactly as the fit
    did. A plain ``gammaSC`` (earlier fits, the pilot) is used as it is."""
    if mech.get("gammaTilde") is None:
        return mech["gammaSC"]
    from grid_fit_mechanics_v3 import GAMMA_SC_DECIMALS, pattern_length_unit
    return round(float(mech["gammaTilde"]) * pattern_length_unit(initial) ** 2,
                 GAMMA_SC_DECIMALS)


def _canonical(stage, initial, mech, li, pt, repeat):
    """Everything that makes two runs different models or different repeats.
    t_end is NOT in it: a run asked to go further is extended in place."""
    return json.dumps({
        "v": 3, "stage": stage, "initial": initial, "repeat": int(repeat),
        "pt": round(float(pt), 10),
        "mech": {k: round(float(v), 10) for k, v in sorted(mech.items())},
        "li": {k: round(float(v), 10) for k, v in sorted(li.items())},
        "li_interval": LI_INTERVAL, "relax": [RELAX_STATISTIC, RELAX_THRESHOLD,
                                              MAX_RELAXATION_TIME],
        "init_li": INITIAL_LI_LEVEL, "hill": HILL_EXPONENT,
        "rates": [TAU_N, TAU_D, BETA], "a0": "per_cell",
        "stress_unit": STRESS_UNIT,
    }, sort_keys=True)


def run_name(stage, initial, mech, li, pt, repeat):
    """``hyb3_<initial>_pT<pt>_r<repeat>_<hash>``: readable where it is cheap,
    hashed over everything else, so no two models share a folder."""
    digest = hashlib.md5(_canonical(stage, initial, mech, li, pt, repeat)
                         .encode("utf-8")).hexdigest()[:10]
    return "%s_%s_pT%s_r%d_%s" % (PREFIX, initial, _psigma_tag(float(pt)),
                                  int(repeat), digest)


def build_tasks(stages, pts, mechanics, li, indices, repeats, t_end, seeds=None):
    tasks = []
    for stage in stages:
        for pt in pts:
            for i in indices:
                initial = initial_morphology_name(i, stage)
                for r in repeats:
                    name = run_name(stage, initial, mechanics[stage], li, pt, r)
                    tasks.append({"stage": stage, "initial": initial, "index": i,
                                  "pt": float(pt), "repeat": int(r), "name": name,
                                  "mech": dict(mechanics[stage]), "li": dict(li),
                                  "t_end": float(t_end),
                                  "save_interval": SAVE_INTERVAL,
                                  "seed": (seeds or {}).get(name)})
    return tasks


def run_one(task):
    """One hybrid run, start to ``t_end`` (or a resume / extension of it).
    Never raises: a failure is a record, so one bad run cannot stop a pass."""
    m, li = task["mech"], task["li"]
    t = time.time()
    out = {k: task[k] for k in ("stage", "initial", "index", "pt", "repeat",
                                "name", "t_end", "mech", "li", "save_interval")}
    try:
        run(_gamma_sc(m, task["initial"]), m["R_gamma"], m["alphaHC"], task["pt"],
            initial_sheet_name=task["initial"], name=task["name"],
            stress_dependent=task["pt"] > 0,
            dimensionless_stress=True,
            li_interval=LI_INTERVAL, t_end=task["t_end"],
            max_relaxation_time=MAX_RELAXATION_TIME,
            quasi_static_threshold=RELAX_THRESHOLD,
            steady_state_statistic=RELAX_STATISTIC,
            save_interval=task.get("save_interval", SAVE_INTERVAL),
            divisions=False,
            line_tension=None, bending=None, shape_index=0.0,
            preferred_area_per_cell=True,
            notch_sensitivity=li["pS"], repressor_sensitivity=li["pR"],
            atoh_sensitivity=li["pD"],
            randomize_notch_delta_levels=True,
            initial_notch_delta_level=INITIAL_LI_LEVEL,
            reuse_existing_run=True, fit_outputs_only=True,
            **({} if task.get("seed") is None else {"seed": int(task["seed"])}))
        out["ok"] = True
    except Exception as exc:                                    # noqa: BLE001
        out["ok"] = False
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
    out["wall_s"] = round(time.time() - t, 1)
    out.update(run_summary(task["name"]))
    return out


_SUMMARY = re.compile(r"time-scale separation: (\d+) lateral-inhibition cycle\(s\) "
                      r"of [0-9.eE+-]+ to t=([0-9.eE+-]+), ([0-9.eE+-]+) mechanical "
                      r"time in all, (\d+) relaxation\(s\) capped")
_CYCLE = re.compile(r"cycle (\d+): t=[0-9.eE+-]+ relaxed in ([0-9.eE+-]+) "
                    r"mechanical time \((\d+) steps\)")


def run_summary(name):
    """Seed and relaxation statistics of a run, from its own files."""
    from run_model import _recorded_parameter
    folder = os.path.join(RESULTS_DIR, name)
    out = {"seed": _recorded_parameter(folder, "seed")}
    log = os.path.join(folder, "debug.log")
    if not os.path.isfile(log):
        return out
    steps, mech = [], []
    with open(log, errors="replace") as fh:
        for line in fh:
            c = _CYCLE.search(line)
            if c:
                mech.append(float(c.group(2)))
                steps.append(int(c.group(3)))
            s = _SUMMARY.search(line)
            if s:
                out.update(cycles=int(s.group(1)), t_final=float(s.group(2)),
                           mech_time=float(s.group(3)), capped=int(s.group(4)))
    if steps:
        out.update(first_relaxation=mech[0],
                   later_relaxation_median=float(np.median(mech[1:])) if len(mech) > 1 else None,
                   later_relaxation_max=float(np.max(mech[1:])) if len(mech) > 1 else None,
                   total_steps=int(np.sum(steps)))
    return out


def simulate(tasks, workers, tag=""):
    path = os.path.join(RESULTS_DIR, RUNS % tag)
    print("[pT fit] %d run(s) on %d worker(s) -> %s" % (len(tasks), workers, path),
          flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(run_one, tasks):
            results.append(res)
            with open(path, "a") as fh:
                fh.write(json.dumps(res, default=float) + "\n")
            print("[pT fit] %s %s  %.0f s  %s" % (
                "DONE  " if res["ok"] else "FAILED", res["name"], res["wall_s"],
                res.get("error", "")), flush=True)
    return results


def score(stages, pts, mechanics, li, indices, repeats, tag=""):
    """J_patterns per (pT, stage) with the 40-unit window; repeats of an array
    are one data point. Writes ``pt_fit_v3_scores<tag>.json``."""
    out_path = os.path.join(RESULTS_DIR, SCORES % tag)
    scores = {}
    for pt in pts:
        key = "%.5f" % pt
        scores[key] = {}
        total = 0.0
        for stage in stages:
            groups = []
            for i in indices:
                initial = initial_morphology_name(i, stage)
                grp = [n for n in (run_name(stage, initial, mechanics[stage], li, pt, r)
                                   for r in repeats)
                       if os.path.isfile(os.path.join(RESULTS_DIR, n, cycle_record.CYCLES_FILE))]
                if grp:
                    groups.append(grp)
            if not groups:
                scores[key][stage] = None
                total = float("nan")
                continue
            res = compare_full_model_differentiation_to_experiments(
                stage, model_groups=groups, type_by="delta_level",
                threshold=li["pD"], window=DIFFERENTIATION_WINDOW,
                t0_sem_weighted=True, history_loader=load_run)
            res["n_arrays"] = len(groups)
            res["n_runs"] = sum(len(g) for g in groups)
            scores[key][stage] = res
            total += sum(res[t] for t in OBJECTIVE_TERMS)
        scores[key]["objective"] = total
        with open(out_path, "w") as fh:
            json.dump({"window": DIFFERENTIATION_WINDOW, "li_interval": LI_INTERVAL,
                       "objective_terms": list(OBJECTIVE_TERMS), "li": li,
                       "mechanics": mechanics, "scores": scores},
                      fh, indent=1, default=float)
    print("[pT fit] wrote %s" % out_path)
    return scores


def load_run(name):
    """A run as the scoring reads it: its compact per-cycle record, or -- for a
    run made before the record existed, which saved every cycle in full --
    its archive."""
    path = os.path.join(RESULTS_DIR, name, cycle_record.CYCLES_FILE)
    if os.path.isfile(path):
        return cycle_record.CycleHistory(path)
    return load_history_file(name)


def experimental_pair_targets(stage):
    """Mean and SEM over the three experiments of the first frames' HC:HC and
    HC:SC pair percentages -- the J_initial targets (SI Eq. 33)."""
    from post_processing import (_exp_neighbor_pair_percentages,
                                 experimental_results_folder)
    prefix = "E17" if stage == "E17.5" else "P0"
    pairs = []
    for e in range(1, 4):
        ci = pd.read_pickle(os.path.join(experimental_results_folder, stage,
                                         "%s_experiment%d_cells_info_frame_1" % (prefix, e)))
        cm = np.load(os.path.join(experimental_results_folder, stage,
                                  "%s_experiment%d_contact_matrix_frame_1.npy" % (prefix, e)))
        pairs.append(_exp_neighbor_pair_percentages(ci, cm)[:2])
    pairs = np.array(pairs, float)
    return pairs.mean(axis=0), pairs.std(axis=0, ddof=1) / np.sqrt(len(pairs))


def t0_check(names_by_stage, li, window=DIFFERENTIATION_WINDOW, loader=None):
    """The self-consistency check: each run's t0 chosen over ALL its frames
    against t0 chosen only where the window fits (t <= t_last - window),
    both by SI Eq. 33. Returns one dict per run."""
    from post_processing import _frame_match_table, _best_of_match_table, get_time_points
    loader = load_run if loader is None else loader
    out = []
    for stage, names in names_by_stage.items():
        tgt, sem = experimental_pair_targets(stage)
        for name in names:
            h = loader(name)
            t_last = float(np.max(get_time_points(h)))
            table = _frame_match_table(h, tgt[0], tgt[1], "delta_level", li["pD"],
                                       sem=tuple(sem))
            t_all, hh_a, hs_a, j_all = _best_of_match_table(table)
            t_win, hh_w, hs_w, j_win = _best_of_match_table(table, latest=t_last - window)
            out.append({"stage": stage, "name": name, "t_last": t_last,
                        "t0_unrestricted": t_all, "J_unrestricted": j_all,
                        "t0": t_win, "J": j_win,
                        "hchc_hcsc_at_t0": [hh_w, hs_w],
                        "consistent": abs(t_all - t_win) <= 1e-9})
    print("\n%-55s %6s %8s %9s %8s %9s  %s" % ("run", "t_last", "t0(all)", "J(all)",
                                            "t0(win)", "J(win)", "consistent"))
    for r in out:
        print("%-55s %6.1f %8.2f %9.3f %8.2f %9.3f  %s" % (
            r["name"][:55], r["t_last"], r["t0_unrestricted"], r["J_unrestricted"],
            r["t0"], r["J"], "yes" if r["consistent"] else "NO"))
    return out


def _tables_equal(a, b):
    """Bit-for-bit comparison of two DataFrames, column by column."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    return all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(),
                              equal_nan=a[c].dtype.kind == "f") for c in a.columns)


def compare_runs(original_dir, replay_dir):
    """Compare a replay with its original: the compact record table by table,
    and every full frame both archives hold, on vertex positions and every
    face column both share. Returns {check: bool}."""
    out = {}
    with pd.HDFStore(os.path.join(original_dir, cycle_record.CYCLES_FILE), "r") as A, \
            pd.HDFStore(os.path.join(replay_dir, cycle_record.CYCLES_FILE), "r") as B:
        for key in ("cells", "contacts"):
            out["cycles/" + key] = _tables_equal(A.select(key).reset_index(drop=True),
                                                 B.select(key).reset_index(drop=True))
    ha, hb = (os.path.join(d, "history.hf5") for d in (original_dir, replay_dir))
    va, vb = pd.read_hdf(ha, "vert"), pd.read_hdf(hb, "vert")
    fa, fb = pd.read_hdf(ha, "face"), pd.read_hdf(hb, "face")
    shared = sorted(set(np.unique(va.time)) & set(np.unique(vb.time)))
    out["shared_full_frames"] = len(shared)
    ok_v = ok_f = True
    for t in shared:
        x, y = va[va.time == t], vb[vb.time == t]
        ok_v &= all(np.array_equal(x[c].to_numpy(), y[c].to_numpy()) for c in ("x", "y"))
        x, y = fa[fa.time == t], fb[fb.time == t]
        cols = [c for c in x.columns if c in y.columns and c != "unique_id"]
        ok_f &= all(np.array_equal(x[c].to_numpy(), y[c].to_numpy(),
                                   equal_nan=x[c].dtype.kind == "f") for c in cols)
    out["full_frames/vertex_positions"] = bool(ok_v)
    out["full_frames/face_columns"] = bool(ok_f)
    return out


def replay(name, source_dir, dense=False):
    """Re-run ``name`` from the seed and inputs recorded in ``source_dir``
    into RESULTS_DIR, then compare it with the original. RESULTS_DIR must not
    already hold the run (it would be reused, not re-simulated)."""
    from run_model import _recorded_parameter
    src = os.path.join(source_dir, name)
    seed = _recorded_parameter(src, "seed")
    if seed is None:
        raise SystemExit("no recorded seed in %s" % src)
    task = None
    for fn in sorted(os.listdir(source_dir)):
        if fn.startswith("pt_fit_v3_runs") and fn.endswith(".jsonl"):
            with open(os.path.join(source_dir, fn)) as fh:
                for line in fh:
                    rec = json.loads(line)
                    if rec.get("name") == name and "mech" in rec:
                        task = rec
    if task is None:
        raise SystemExit("no run record for %s in %s" % (name, source_dir))
    if os.path.exists(os.path.join(RESULTS_DIR, name)):
        raise SystemExit("%s already holds %s; replay into a results dir without it"
                         % (RESULTS_DIR, name))
    if not os.path.isdir(os.path.join(RESULTS_DIR, task["initial"])):
        raise SystemExit("the initial array %s is not in %s" % (task["initial"], RESULTS_DIR))
    task = dict(task, seed=int(seed),
                save_interval=LI_INTERVAL if dense else task.get("save_interval", SAVE_INTERVAL))
    print("[pT fit] replaying %s with seed %d%s" % (name, seed, " (dense)" if dense else ""))
    res = run_one(task)
    if not res["ok"]:
        raise SystemExit("replay failed: %s" % res.get("error"))
    checks = compare_runs(src, os.path.join(RESULTS_DIR, name))
    same = all(v for k, v in checks.items() if k != "shared_full_frames")
    print("REPLAY %s: %s" % ("IDENTICAL" if same else "DIFFERS",
                             ", ".join("%s=%s" % kv for kv in checks.items())))
    return same, checks


def _f(x):
    return "-" if x is None else "%.3g" % x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", type=float, nargs="+", default=[0.0])
    ap.add_argument("--stage", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--indices", type=int, nargs="+", default=list(range(N_ARRAYS)))
    ap.add_argument("--repeats", type=int, nargs="+",
                    default=list(range(1, N_REPEATS + 1)))
    ap.add_argument("--t-end", dest="t_end", type=float, default=T_END)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--li", type=float, nargs=3, metavar=("pS", "pR", "pD"))
    ap.add_argument("--mechanics", help="JSON file: {stage: {alphaHC, gammaSC | gammaTilde, "
                         "R_gamma}}; gammaTilde (the fit's dimensionless "
                         "Gamma~) is run as Gamma~ L0^2 per pattern")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pilot", action="store_true",
                    help="pT = 0, arrays 0-1, one repeat, PILOT_* parameters; "
                         "reports cost and the unrestricted t0")
    ap.add_argument("--score-only", dest="score_only", action="store_true")
    ap.add_argument("--t0-check", dest="t0_check", action="store_true",
                    help="t0 over all frames vs only where the window fits")
    ap.add_argument("--replay", metavar="RUN_NAME")
    ap.add_argument("--from", dest="source_dir")
    ap.add_argument("--dense", action="store_true",
                    help="with --replay: save every cycle in full")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    a = ap.parse_args(argv)

    if a.replay:
        if not a.source_dir:
            ap.error("--replay needs --from <the results dir holding the run>")
        same, _ = replay(a.replay, a.source_dir, dense=a.dense)
        return 0 if same else 1

    if a.pilot:
        li, mechanics = dict(PILOT_LI), {s: dict(v) for s, v in PILOT_MECHANICS.items()}
        pts, indices, repeats = [0.0], (a.indices if a.indices != list(range(N_ARRAYS))
                                        else [0, 1]), [1]
        tag = a.tag or "_pilot"
    else:
        if a.li is None or a.mechanics is None:
            ap.error("--li and --mechanics are required outside --pilot: the "
                     "PILOT_* values are placeholders, not fitted values")
        li = dict(zip(("pS", "pR", "pD"), a.li))
        with open(a.mechanics) as fh:
            mechanics = json.load(fh)
        pts, indices, repeats, tag = a.pt, a.indices, a.repeats, a.tag

    tasks = build_tasks(a.stage, pts, mechanics, li, indices, repeats, a.t_end)
    print("[pT fit] li %s | window %g | li_interval %g | t_end %g | %d run(s)"
          % (li, DIFFERENTIATION_WINDOW, LI_INTERVAL, a.t_end, len(tasks)))
    if a.dry_run:
        for t in tasks:
            print("  ", t["name"])
        return 0
    if a.t0_check:
        by_stage = {}
        for t in tasks:
            if os.path.isdir(os.path.join(RESULTS_DIR, t["name"])):
                by_stage.setdefault(t["stage"], []).append(t["name"])
        rows = t0_check(by_stage, li)
        with open(os.path.join(RESULTS_DIR, "pt_fit_v3_t0_check%s.json" % tag), "w") as fh:
            json.dump(rows, fh, indent=1, default=float)
        return 0 if all(r["consistent"] for r in rows) else 1
    if a.score_only:
        if a.pilot:
            ap.error("the pilot is not scored: its parameters are placeholders")
        score(a.stage, pts, mechanics, li, indices, repeats, tag)
        return 0
    results = simulate(tasks, max(1, a.workers), tag)
    if a.pilot:
        print("\n%-58s %7s %8s %7s %7s %7s" % ("run", "wall_s", "mech_t", "relax0",
                                              "relax~", "relaxmx"))
        for res in results:
            print("%-58s %7.0f %8s %7s %7s %7s" % (
                res["name"][:58], res["wall_s"], _f(res.get("mech_time")),
                _f(res.get("first_relaxation")), _f(res.get("later_relaxation_median")),
                _f(res.get("later_relaxation_max"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
