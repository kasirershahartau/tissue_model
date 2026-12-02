"""The mechanosensitivity (pT) fit of the hybrid model, v3.

    M="--mechanics mech_v3.json"
    python pt_fit_v3.py $M --pt 0 --workers 6                  # the pT = 0 baseline
    python pt_fit_v3.py $M --pt 0 --score-only                 # score what exists
    python pt_fit_v3.py $M --pt 0 --t0-check                   # t0 vs the window
    python pt_fit_v3.py $M --pt-grid 0.002 0.02 10 --workers 46    # coarse grid
    python pt_fit_v3.py $M --fine-around 0.008 0.002 --workers 46  # 10x finer
    # re-run one run from its recorded seed into another results dir
    # (TISSUE_RESULTS_DIR) and compare; --save-interval / --dense save more
    python pt_fit_v3.py --replay <run name> --from <fit results dir> [--save-interval 1]
    # re-run every run one pT was scored on, a full frame every time unit
    python pt_fit_v3.py --reproduce <pT> --from <fit results dir> --workers 46

(The pT numbers above are illustrative; the coarse range comes from
pt_stress_by_class.py on the scored pT = 0 runs.)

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
ONE pT serves both stages.

WHAT COUNTS AS DIFFERENTIATION. A cell differentiated only if it is an SC at
t0 and an HC at t0 + 40; a cell that switches and switches back in between did
not. Reverse differentiation (HC at t0, SC at t0 + 40) is counted separately,
per run and per stage, and is in no score.

THE NO-DIFFERENTIATION PENALTY. A stage's J gets ``NO_DIFFERENTIATION_PENALTY``
(1e6) added ONCE if any of its arrays shows no differentiation -- no cell SC
at t0 and HC at t0 + 40 -- in ALL of its repeats (Michal's rule).

PARAMETERS. The lateral-inhibition values are ``FIT_LI`` -- pS 0.35, pR 0.55
and the Delta threshold pD 0.47165 (also the Atoh1 half-max that sets each
cell's mechanics), Michal's LI-only fit's best pair, confirmed 2026-11-29 --
the SAME for both stages, so E17.5 and P0 differ only in their initial arrays
and their mechanics. The mechanics are each stage's own fit (``--mechanics``),
A0 per cell as in the v3 mechanical fit; a fit that reports the dimensionless
Gamma~ runs each array at Gamma~ L0^2.

STORAGE. A full frame is ~5 MB (most of it virtual vertices), so a run keeps
one every ``SAVE_INTERVAL`` (and its last) in ``history.hf5`` -- for
inspection and resumes -- while ``cycles.h5`` records every cycle what the
scoring reads (cycle_record): ~70 MB a run instead of ~2.7 GB. pT = 0 runs
keep a full frame every time unit (``DENSE_SAVE_INTERVAL``, ~300 MB a run), and
so does the reproduction of the best pT's runs (``--reproduce``).

REPEATS. Every (array, pT) is scored on exactly ``N_REPEATS`` runs that reached
the scoring end, since a different repeat count changes SEM_sim and so the
scores. A run that fails is replaced by the next repeat number (4, 5, ...; at
most ``MAX_REPLACEMENTS``), and the scoring takes the first N_REPEATS finished
repeats in order. Seeds are COMMON RANDOM NUMBERS: a run's seed is derived
from (stage, array, repeat) alone (:func:`run_seed`), so every pT starts from
the same initial lateral-inhibition levels and the pT comparison is not
blurred by seed noise.

REPRODUCIBILITY. Every run records its seed (parameters.txt), and its inputs
go to ``pt_fit_v3_runs<tag>.jsonl`` as it finishes; each invocation's inputs,
the mechanics file's sha256 and the code commit go to
``pt_fit_v3_invocations<tag>.jsonl``. An interrupted run is resumed only from a
frame whose resume state was saved, so its continuation is the original
trajectory and the finished run is the one its seed gives. ``--replay``
re-runs a run from its seed and checks the compact record and every shared
full frame bit for bit; ``--dense`` makes the replay save EVERY cycle in full
and ``--save-interval`` any whole number of cycles (the saving cadence does not
touch the dynamics -- the replay checks that too). ``--reproduce PT`` does this
for all the runs one pT was scored on.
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
#: Run end, in signalling time, and the end every run is scored to.
#: It must exceed the latest t0 by the 40-unit window plus a margin: the pT = 0
#: pass (2026-12-02, run to 60) put t0 at 7.3-8.2 (E17.5) and 7.9-9.3 (P0), so
#: 9.3 + 40 = 49.3, and 55 was chosen. Runs to 60 are scored to 55 unchanged
#: (t_end is not in the folder hash).
T_END = 55.0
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

#: The lateral-inhibition parameters, the SAME for both stages: Michal's
#: LI-only fit's best pair (minimal objective incl. the no-differentiation
#: penalty) and its Delta threshold to 5 decimals. Confirmed 2026-11-29.
FIT_LI = {"pS": 0.35, "pR": 0.55, "pD": 0.47165}
#: Full-frame cadence of the pT = 0 runs and of the best pT's reproduction:
#: every time unit (10 cycles).
DENSE_SAVE_INTERVAL = 1.0
#: Base of the derived seeds (run_seed): common random numbers across pT.
SEED_BASE = 20261130
#: The most replacement repeats one (array, pT) may use.
MAX_REPLACEMENTS = 3
#: Added once to a stage's J when one of its arrays never differentiates.
NO_DIFFERENTIATION_PENALTY = 1e6
INVOCATIONS = "pt_fit_v3_invocations%s.jsonl"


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
    t_end is NOT in it: a run asked to go further is extended in place, and
    neither is the full-frame cadence or the seed. Only the fitted mechanics
    enter (:func:`mechanics_for_run`)."""
    mech = mechanics_for_run(mech)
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


def mechanics_for_run(mech):
    """The fitted parameters a run takes, and nothing else: alphaHC, R_gamma
    and the contractility -- the dimensionless ``gammaTilde`` when the fit
    reports it (it then wins over any raw ``gammaSC`` beside it, e.g. a mean),
    else ``gammaSC``. Anything else a best-pair file carries (J, chi^2, ...)
    is dropped, so it can neither rename a run nor break the hash."""
    gamma = "gammaTilde" if mech.get("gammaTilde") is not None else "gammaSC"
    keys = ("alphaHC", "R_gamma", gamma)
    missing = [k for k in keys if mech.get(k) is None]
    if missing:
        raise ValueError("mechanics %r lack %s" % (mech, ", ".join(missing)))
    return {k: float(mech[k]) for k in keys}


def load_mechanics(path, stages=STAGES):
    """``{stage: mechanics_for_run(...)}`` from a best-pair JSON, and the
    file's sha256 (recorded with every invocation)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    data = json.loads(raw.decode("utf-8"))
    missing = [s for s in stages if s not in data]
    if missing:
        raise ValueError("%s has no mechanics for %s" % (path, ", ".join(missing)))
    return ({s: mechanics_for_run(data[s]) for s in stages},
            hashlib.sha256(raw).hexdigest())


def run_seed(stage, index, repeat, base=SEED_BASE):
    """The seed of repeat ``repeat`` on ``stage``'s array ``index``. It does
    NOT depend on pT (or the mechanics): common random numbers, so every pT
    starts from the same initial lateral-inhibition levels and event order.
    Through SeedSequence, as array_seed, so neighbouring repeats are
    independent streams. Kept out of the run name, as every seed is."""
    return int(np.random.SeedSequence(
        [int(base), STAGES.index(stage), int(index), int(repeat)]).generate_state(1)[0])


def save_interval_for(pt):
    """Full-frame cadence: every time unit at pT = 0, else SAVE_INTERVAL."""
    return DENSE_SAVE_INTERVAL if float(pt) == 0.0 else SAVE_INTERVAL


def build_tasks(stages, pts, mechanics, li, indices, repeats, t_end,
                save_interval=None):
    """One task per (stage, pT, array, repeat). ``save_interval`` None means
    :func:`save_interval_for` the task's pT."""
    tasks = []
    for stage in stages:
        mech = mechanics_for_run(mechanics[stage])
        for pt in pts:
            for i in indices:
                initial = initial_morphology_name(i, stage)
                for r in repeats:
                    name = run_name(stage, initial, mech, li, pt, r)
                    tasks.append({"stage": stage, "initial": initial, "index": i,
                                  "pt": float(pt), "repeat": int(r), "name": name,
                                  "mech": dict(mech), "li": dict(li),
                                  "t_end": float(t_end),
                                  "save_interval": float(save_interval_for(pt)
                                                         if save_interval is None
                                                         else save_interval),
                                  "seed": run_seed(stage, i, r)})
    return tasks


def run_one(task):
    """One hybrid run, start to ``t_end`` (or a resume / extension of it).
    Never raises: a failure is a record, so one bad run cannot stop a pass."""
    from run_model import _recorded_parameter, _recorded_L0
    m, li = task["mech"], task["li"]
    t = time.time()
    out = {k: task[k] for k in ("stage", "initial", "index", "pt", "repeat",
                                "name", "t_end", "mech", "li", "save_interval")}
    out["gammaSC_used"] = _gamma_sc(m, task["initial"])
    try:
        # A folder made with another seed (e.g. before seeds were derived) is
        # not this repeat: resuming or reusing it would break the common
        # random numbers silently.
        recorded = _recorded_parameter(os.path.join(RESULTS_DIR, task["name"]), "seed")
        if (task.get("seed") is not None and recorded is not None
                and int(recorded) != int(task["seed"])):
            raise RuntimeError("%s was made with seed %s, not this repeat's %s"
                               % (task["name"], recorded, task["seed"]))
        run(out["gammaSC_used"], m["R_gamma"], m["alphaHC"], task["pt"],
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
    try:
        out["L0"] = _recorded_L0(task["name"])
    except Exception:                                           # noqa: BLE001
        out["L0"] = None
    out["t_last"] = last_cycle_time(task["name"])
    return out


def last_cycle_time(name):
    """The last cycle ``cycles.h5`` holds (None without one)."""
    path = os.path.join(RESULTS_DIR, name, cycle_record.CYCLES_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with pd.HDFStore(path, "r") as store:
            t = store.select_column("cells", "time")
            return float(t.max()) if len(t) else None
    except Exception:                                           # noqa: BLE001
        return None


def run_finished(name, t_end):
    """The run's record reaches ``t_end`` (to within half a cycle)."""
    t = last_cycle_time(name)
    return t is not None and t >= float(t_end) - 0.5 * LI_INTERVAL


def candidate_repeats(repeats):
    """The requested repeats, then the replacement numbers after them."""
    repeats = [int(r) for r in repeats]
    top = max(repeats)
    return repeats + list(range(top + 1, top + 1 + MAX_REPLACEMENTS))


def scored_repeats(stage, initial, mech, li, pt, repeats, t_end):
    """The runs an (array, pT) is scored on: the first ``len(repeats)`` that
    reached ``t_end``, in repeat order, replacements included. Fewer means
    the point is incomplete."""
    mech = mechanics_for_run(mech)
    out = []
    for r in candidate_repeats(repeats):
        name = run_name(stage, initial, mech, li, pt, r)
        if run_finished(name, t_end):
            out.append(name)
            if len(out) == len(repeats):
                break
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
            _append_record(path, res)
            print("[pT fit] %s %s  %.0f s  %s" % (
                "DONE  " if res["ok"] else "FAILED", res["name"], res["wall_s"],
                res.get("error", "")), flush=True)
    return results


def replacement_tasks(tasks, repeats):
    """For every (stage, pT, array) of ``tasks`` with fewer than
    ``len(repeats)`` runs at their t_end: the next replacement repeats needed
    to make up the count, numbered after every repeat already tried (a
    failed replacement is not retried; the next number is). None left when
    the MAX_REPLACEMENTS numbers are used up -- that point stays incomplete
    and the scoring says so."""
    groups = {}
    for t in tasks:
        groups.setdefault((t["stage"], float(t["pt"]), t["index"]), t)
    extra = []
    for (stage, pt, i), t in sorted(groups.items()):
        cands = candidate_repeats(repeats)
        names = {r: run_name(stage, t["initial"], t["mech"], t["li"], pt, r) for r in cands}
        done = [r for r in cands if run_finished(names[r], t["t_end"])]
        tried = [r for r in cands if os.path.isdir(os.path.join(RESULTS_DIR, names[r]))]
        need = len(repeats) - len(done)
        if need <= 0:
            continue
        nxt = [r for r in cands if r > max([max(repeats)] + tried)][:need]
        for r in nxt:
            extra.append(dict(t, repeat=int(r), name=names[r],
                              seed=run_seed(stage, i, r)))
    return extra


def simulate_with_replacements(tasks, repeats, workers, tag=""):
    """``simulate`` the tasks, then replacement repeats until every point
    has ``len(repeats)`` finished runs or its replacements are used up."""
    results = simulate(tasks, workers, tag)
    for _ in range(MAX_REPLACEMENTS):
        extra = replacement_tasks(tasks, repeats)
        if not extra:
            break
        print("[pT fit] %d replacement repeat(s): %s" % (
            len(extra), ", ".join(t["name"] for t in extra)), flush=True)
        results += simulate(extra, workers, tag)
    groups = {(t["stage"], t["pt"], t["index"]): t for t in tasks}
    short = [k for k, t in groups.items()
             if len(scored_repeats(t["stage"], t["initial"], t["mech"], t["li"],
                                   t["pt"], repeats, t["t_end"])) < len(repeats)]
    if short:
        print("[pT fit] INCOMPLETE after %d replacement(s): %s" % (
            MAX_REPLACEMENTS, ", ".join("%s array %d pT %g" % (s, i, p)
                                        for s, p, i in sorted(short))), flush=True)
    return results


def array_summary(per_run, groups, arrays):
    """Per array: its runs' end-to-end forward (SC -> HC) and reverse
    (HC -> SC) counts, their means, and whether it never differentiated."""
    out = {}
    for g, (grp, i) in enumerate(zip(groups, arrays)):
        runs = [per_run[n] for n in grp]
        fwd = [r["forward"] for r in runs]
        rev = [r["reverse"] for r in runs]
        hc0 = [r["n_hc_initial"] for r in runs]
        out[str(i)] = {"runs": list(grp), "forward": fwd, "reverse": rev,
                       "forward_mean": float(np.mean(fwd)),
                       "reverse_mean": float(np.mean(rev)),
                       "reverse_percent_of_t0_hcs": (100.0 * sum(rev) / sum(hc0)
                                                     if sum(hc0) else float("nan")),
                       "no_differentiation": all(f == 0 for f in fwd)}
    return out


def score(stages, pts, mechanics, li, indices, repeats, t_end=T_END, tag=""):
    """J_patterns per (pT, stage) with the 40-unit window; repeats of an array
    are one data point. Every run is read up to ``t_end`` only, so runs
    extended further are scored on the same span as the rest, and each
    (array, pT) on its first ``len(repeats)`` runs that reached ``t_end``
    (:func:`scored_repeats`). A stage's J is score1 + score2, plus
    ``NO_DIFFERENTIATION_PENALTY`` once if any array never differentiated in
    any of its repeats. Writes ``pt_fit_v3_scores<tag>.json``."""
    out_path = os.path.join(RESULTS_DIR, SCORES % tag)
    scores = {}
    for pt in pts:
        key = "%.5f" % pt
        scores[key] = {}
        total = 0.0
        complete = True
        for stage in stages:
            groups, arrays, incomplete = [], [], []
            for i in indices:
                initial = initial_morphology_name(i, stage)
                grp = scored_repeats(stage, initial, mechanics[stage], li, pt,
                                     repeats, t_end)
                if len(grp) < len(repeats):
                    incomplete.append(int(i))
                if grp:
                    groups.append(grp)
                    arrays.append(int(i))
            if not groups:
                scores[key][stage] = None
                total = float("nan")
                complete = False
                continue
            res = compare_full_model_differentiation_to_experiments(
                stage, model_groups=groups, type_by="delta_level",
                threshold=li["pD"], window=DIFFERENTIATION_WINDOW,
                t0_sem_weighted=True,
                history_loader=lambda n: load_run(n, t_max=t_end))
            res["n_arrays"] = len(groups)
            res["n_runs"] = sum(len(g) for g in groups)
            res["incomplete_arrays"] = incomplete
            res["complete"] = not incomplete
            res["per_array"] = array_summary(res["per_run"], groups, arrays)
            silent = [i for i, a in res["per_array"].items() if a["no_differentiation"]]
            res["arrays_without_differentiation"] = silent
            res["penalty"] = NO_DIFFERENTIATION_PENALTY if silent else 0.0
            res["J"] = sum(res[t] for t in OBJECTIVE_TERMS) + res["penalty"]
            res["forward_total"] = int(sum(r["forward"] for r in res["per_run"].values()))
            res["reverse_total"] = int(sum(r["reverse"] for r in res["per_run"].values()))
            if silent:
                print("[pT fit] %s pT %g: array(s) %s never differentiate -> +%g"
                      % (stage, pt, ", ".join(silent), NO_DIFFERENTIATION_PENALTY))
            if incomplete:
                print("[pT fit] %s pT %g: INCOMPLETE, array(s) %s have fewer than "
                      "%d finished runs" % (stage, pt, incomplete, len(repeats)))
            complete &= not incomplete
            scores[key][stage] = res
            total += res["J"]
        scores[key]["objective"] = total
        scores[key]["complete"] = complete
        with open(out_path, "w") as fh:
            json.dump({"window": DIFFERENTIATION_WINDOW, "li_interval": LI_INTERVAL,
                       "t_end": float(t_end),
                       "objective_terms": list(OBJECTIVE_TERMS), "li": li,
                       "no_differentiation_penalty": NO_DIFFERENTIATION_PENALTY,
                       "mechanics": mechanics, "scores": scores},
                      fh, indent=1, default=float)
    print("[pT fit] wrote %s" % out_path)
    return scores


class _UpTo:
    """A history seen only up to ``t_max``: the scoring reads nothing else."""

    def __init__(self, history, t_max):
        self._history = history
        ts = np.asarray(history.time_stamps, float)
        self.time_stamps = ts[ts <= float(t_max) + 1e-6 * max(1.0, float(t_max))]

    def retrieve(self, t):
        return self._history.retrieve(t)


def load_run(name, t_max=None):
    """A run as the scoring reads it: its compact per-cycle record, or -- for a
    run made before the record existed, which saved every cycle in full --
    its archive. ``t_max`` hides every frame after it."""
    path = os.path.join(RESULTS_DIR, name, cycle_record.CYCLES_FILE)
    if os.path.isfile(path):
        h = cycle_record.CycleHistory(path)
    else:
        h = load_history_file(name)
    return h if t_max is None else _UpTo(h, t_max)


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


def t0_check_runs(stages, pts, mechanics, li, indices, repeats, t_end):
    """The runs the t0 check reads: exactly the ones ``score`` reads
    (:func:`scored_repeats`). A run that crashed before ``t_end`` has no frame
    where the window fits, so checking every folder on disk -- as this used
    to -- raised on the first crashed run."""
    by_stage = {}
    for pt in pts:
        for stage in stages:
            for i in indices:
                by_stage.setdefault(stage, []).extend(scored_repeats(
                    stage, initial_morphology_name(i, stage), mechanics[stage], li,
                    pt, repeats, t_end))
    return by_stage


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


def replay_task(name, source_dir, dense=False, save_interval=None, resume=False):
    """The task that re-runs ``name`` from the seed and inputs recorded in
    ``source_dir``, into RESULTS_DIR. ``dense`` saves every cycle in full,
    ``save_interval`` any whole number of cycles; neither touches the
    dynamics. RESULTS_DIR must not already hold the run (it would be reused,
    not re-simulated) -- unless ``resume``: a reproduction cut short (a spot
    eviction) then continues its own partial replay, whose resume state keeps
    it on the original trajectory. A record line cut short by an eviction is
    skipped."""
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
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get("name") == name and "mech" in rec:
                        task = rec
    if task is None:
        raise SystemExit("no run record for %s in %s" % (name, source_dir))
    if not resume and os.path.exists(os.path.join(RESULTS_DIR, name)):
        raise SystemExit("%s already holds %s; replay into a results dir without it"
                         % (RESULTS_DIR, name))
    if not os.path.isdir(os.path.join(RESULTS_DIR, task["initial"])):
        raise SystemExit("the initial array %s is not in %s" % (task["initial"], RESULTS_DIR))
    if dense:
        interval = LI_INTERVAL
    elif save_interval is not None:
        interval = float(save_interval)
    else:
        interval = task.get("save_interval", SAVE_INTERVAL)
    keep = ("stage", "initial", "index", "pt", "repeat", "name", "t_end",
            "mech", "li")
    return dict({k: task[k] for k in keep}, seed=int(seed), save_interval=interval)


def check_replay(name, source_dir):
    """Compare a replayed run in RESULTS_DIR with its original."""
    checks = compare_runs(os.path.join(source_dir, name), os.path.join(RESULTS_DIR, name))
    same = all(v for k, v in checks.items() if k != "shared_full_frames")
    print("REPLAY %s %s: %s" % (name, "IDENTICAL" if same else "DIFFERS",
                                ", ".join("%s=%s" % kv for kv in checks.items())))
    return same, checks


def replay(name, source_dir, dense=False, save_interval=None):
    """Re-run ``name`` from its recorded seed and inputs into RESULTS_DIR,
    then compare it with the original bit for bit."""
    task = replay_task(name, source_dir, dense=dense, save_interval=save_interval)
    print("[pT fit] replaying %s with seed %d, full frames every %g"
          % (name, task["seed"], task["save_interval"]))
    res = run_one(task)
    if not res["ok"]:
        raise SystemExit("replay failed: %s" % res.get("error"))
    return check_replay(name, source_dir)


def reproduce(pt, source_dir, workers, tag="", save_interval=DENSE_SAVE_INTERVAL):
    """Re-run, from their seeds, every run that pT ``pt`` was SCORED on in
    ``source_dir`` (its ``pt_fit_v3_scores<tag>.json``), into RESULTS_DIR with
    a full frame every ``save_interval``, and check each against its original.
    This is how the best pT's runs get the same data as the pT = 0 runs.
    Restartable: a run already in RESULTS_DIR (from an interrupted
    reproduction) is resumed or reused, not refused."""
    with open(os.path.join(source_dir, SCORES % tag)) as fh:
        scores = json.load(fh)["scores"]
    key = "%.5f" % float(pt)
    if key not in scores:
        raise SystemExit("pT %s was not scored in %s (scored: %s)"
                         % (key, source_dir, ", ".join(sorted(scores))))
    names = [n for stage in STAGES if scores[key].get(stage)
             for a in scores[key][stage]["per_array"].values() for n in a["runs"]]
    tasks = [replay_task(n, source_dir, save_interval=save_interval, resume=True)
             for n in names]
    print("[pT fit] reproducing %d run(s) of pT %s, full frames every %g"
          % (len(tasks), key, save_interval))
    results = simulate(tasks, workers, tag + "_reproduce")
    failed = [r["name"] for r in results if not r["ok"]]
    differ = [n for n in names if n not in failed and not check_replay(n, source_dir)[0]]
    print("[pT fit] reproduced %d of %d identically; failed %s; differ %s"
          % (len(names) - len(failed) - len(differ), len(names), failed or "none",
             differ or "none"))
    return not failed and not differ


def _f(x):
    return "-" if x is None else "%.3g" % x


def pt_grid(start, stop, n):
    """``n`` EQUALLY spaced pT values from ``start`` to ``stop`` (the coarse grid)."""
    if int(n) < 2 or not float(stop) > float(start):
        raise ValueError("a grid needs n >= 2 and stop > start")
    return [round(float(v), 10) for v in np.linspace(float(start), float(stop), int(n))]


def fine_grid(best, coarse_step, refine=10):
    """The fine grid around the coarse optimum: ``refine`` times the coarse
    resolution over best +- half a coarse step, i.e. best + k * step/refine for
    k = -refine/2 .. refine/2 -- the best value and ``refine`` new ones (the
    best is reused, not re-run). Values <= 0 are dropped: pT = 0 is the
    ungated model, not a point of the gate's grid."""
    step = float(coarse_step) / int(refine)
    half = int(refine) // 2
    vals = [round(float(best) + k * step, 10) for k in range(-half, half + 1)]
    return [v for v in vals if v > 0]


def _code_commit():
    """HEAD and whether tracked files have uncommitted changes (None outside git)."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    cwd=here, capture_output=True, text=True,
                                    check=True).stdout.strip())
        return {"commit": head, "dirty": dirty}
    except Exception:                                           # noqa: BLE001
        return {"commit": None, "dirty": None}


def record_invocation(tag, **fields):
    """Append what this invocation ran with to ``pt_fit_v3_invocations<tag>.jsonl``."""
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), results_dir=RESULTS_DIR,
               code=_code_commit(), li_interval=LI_INTERVAL,
               relax=[RELAX_STATISTIC, RELAX_THRESHOLD, MAX_RELAXATION_TIME],
               init_li=INITIAL_LI_LEVEL, hill=HILL_EXPONENT,
               rates=[TAU_N, TAU_D, BETA], stress_unit=STRESS_UNIT,
               seed_base=SEED_BASE, **fields)
    _append_record(os.path.join(RESULTS_DIR, INVOCATIONS % tag), rec)
    return rec


def _append_record(path, rec):
    """Append one JSON line. A spot eviction can leave the last line cut short
    with no newline; start a fresh line then, so this record is not glued onto
    the fragment (the readers skip the fragment alone)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            cut = fh.read(1) != b"\n"
    except OSError:          # missing or empty
        cut = False
    with open(path, "a") as fh:
        fh.write(("\n" if cut else "") + json.dumps(rec, default=float) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    grid = ap.add_mutually_exclusive_group()
    grid.add_argument("--pt", type=float, nargs="+", default=None,
                      help="explicit pT values (default: 0)")
    grid.add_argument("--pt-grid", dest="pt_grid", type=float, nargs=3,
                      metavar=("START", "STOP", "N"),
                      help="the coarse grid: N equally spaced pT from START to STOP")
    grid.add_argument("--fine-around", dest="fine_around", type=float, nargs=2,
                      metavar=("BEST", "COARSE_STEP"),
                      help="the fine grid: 10x the coarse resolution over "
                           "BEST +- COARSE_STEP/2 (BEST included, reused)")
    ap.add_argument("--stage", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--indices", type=int, nargs="+", default=list(range(N_ARRAYS)))
    ap.add_argument("--repeats", type=int, nargs="+",
                    default=list(range(1, N_REPEATS + 1)))
    ap.add_argument("--t-end", dest="t_end", type=float, default=T_END,
                    help="run end, and the end every run is scored to")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--li", type=float, nargs=3, metavar=("pS", "pR", "pD"),
                    help="override FIT_LI %s (both stages)" % (FIT_LI,))
    ap.add_argument("--mechanics", help="JSON file: {stage: {alphaHC, gammaSC | gammaTilde, "
                         "R_gamma}}; gammaTilde (the fit's dimensionless "
                         "Gamma~) is run as Gamma~ L0^2 per pattern")
    ap.add_argument("--save-interval", dest="save_interval", type=float,
                    help="full-frame cadence (a whole number of cycles); default "
                         "%g at pT = 0, else %g" % (DENSE_SAVE_INTERVAL, SAVE_INTERVAL))
    ap.add_argument("--no-replacements", dest="replacements", action="store_false",
                    help="do not replace failed repeats")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pilot", action="store_true",
                    help="pT = 0, arrays 0-1, one repeat: cost and the "
                         "unrestricted t0 (not a fit point, never scored)")
    ap.add_argument("--score-only", dest="score_only", action="store_true")
    ap.add_argument("--t0-check", dest="t0_check", action="store_true",
                    help="t0 over all frames vs only where the window fits")
    ap.add_argument("--replay", metavar="RUN_NAME")
    ap.add_argument("--reproduce", metavar="PT", type=float,
                    help="re-run every run this pT was scored on (--from), with "
                         "full frames every --save-interval (default %g)"
                         % DENSE_SAVE_INTERVAL)
    ap.add_argument("--from", dest="source_dir")
    ap.add_argument("--dense", action="store_true",
                    help="with --replay: save every cycle in full")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    a = ap.parse_args(argv)

    if a.replay:
        if not a.source_dir:
            ap.error("--replay needs --from <the results dir holding the run>")
        same, _ = replay(a.replay, a.source_dir, dense=a.dense,
                         save_interval=a.save_interval)
        return 0 if same else 1
    if a.reproduce is not None:
        if not a.source_dir:
            ap.error("--reproduce needs --from <the fit's results dir>")
        record_invocation(a.tag + "_reproduce", mode="reproduce", pt=a.reproduce,
                          source_dir=a.source_dir)
        ok = reproduce(a.reproduce, a.source_dir, max(1, a.workers), a.tag,
                       save_interval=(DENSE_SAVE_INTERVAL if a.save_interval is None
                                      else a.save_interval))
        return 0 if ok else 1

    if a.mechanics is None:
        ap.error("--mechanics is required: the stages' fitted mechanics")
    mechanics, mech_sha = load_mechanics(a.mechanics, a.stage)
    li = dict(FIT_LI) if a.li is None else dict(zip(("pS", "pR", "pD"), a.li))
    if li != FIT_LI:
        print("[pT fit] WARNING: lateral-inhibition values %s differ from FIT_LI %s"
              % (li, FIT_LI))
    if a.pt_grid is not None:
        pts = pt_grid(*a.pt_grid)
    elif a.fine_around is not None:
        pts = fine_grid(*a.fine_around)
    else:
        pts = [0.0] if a.pt is None else [float(p) for p in a.pt]
    if a.pilot:
        pts, repeats = [0.0], [1]
        indices = a.indices if a.indices != list(range(N_ARRAYS)) else [0, 1]
        tag = a.tag or "_pilot"
    else:
        indices, repeats, tag = a.indices, a.repeats, a.tag

    tasks = build_tasks(a.stage, pts, mechanics, li, indices, repeats, a.t_end,
                        save_interval=a.save_interval)
    print("[pT fit] li %s | pT %s | window %g | li_interval %g | t_end %g | %d run(s)"
          % (li, pts, DIFFERENTIATION_WINDOW, LI_INTERVAL, a.t_end, len(tasks)))
    for stage in a.stage:
        print("[pT fit] %s mechanics %s" % (stage, mechanics[stage]))
    if a.dry_run:
        for t in tasks:
            print("   %s  seed %d  full frames every %g" % (t["name"], t["seed"],
                                                          t["save_interval"]))
        return 0
    if a.t0_check:
        by_stage = t0_check_runs(a.stage, pts, mechanics, li, indices, repeats, a.t_end)
        rows = t0_check(by_stage, li, loader=lambda n: load_run(n, t_max=a.t_end))
        with open(os.path.join(RESULTS_DIR, "pt_fit_v3_t0_check%s.json" % tag), "w") as fh:
            json.dump(rows, fh, indent=1, default=float)
        return 0 if all(r["consistent"] for r in rows) else 1
    if a.score_only:
        if a.pilot:
            ap.error("the pilot is not scored: one repeat of two arrays is a "
                     "cost check, not a fit point")
        score(a.stage, pts, mechanics, li, indices, repeats, a.t_end, tag)
        return 0
    record_invocation(tag, mode="simulate", argv=argv, pts=pts, stages=a.stage,
                      indices=indices, repeats=repeats, t_end=a.t_end, li=li,
                      mechanics=mechanics, mechanics_file=os.path.abspath(a.mechanics),
                      mechanics_sha256=mech_sha, save_interval=a.save_interval,
                      replacements=a.replacements and not a.pilot)
    if a.replacements and not a.pilot:
        results = simulate_with_replacements(tasks, repeats, max(1, a.workers), tag)
    else:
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
