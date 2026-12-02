"""Audit the controls of the HC-ablation experiment. READ-ONLY: nothing is run,
nothing is written but the report.

    set TISSUE_RESULTS_DIR=<the pT fit's results dir>      (the one holding hyb3_*)
    python verify_controls.py --mechanics mech_v3.json --pt 0 0.008
    python verify_controls.py --mechanics mech_v3.json --pt 0 --arrays 0 1 --repeat 1

The ablation runs resume a COPY of a control, so the control has to be exactly
what the fork needs. For every (pT, array) of the stage (P0 by default) this
checks that the repeat-1 run

  folder        exists, and finished to ``--t-end`` (the fit's own test);
  scored        is the first run its array was scored on (not a replacement);
  seed          records the seed the fit derives for it;
  L0            records an L0 (the unit the distances are measured in);
  record        has an ok line in a ``pt_fit_v3_runs*.jsonl`` (a warning if none);
  frames        holds a FULL frame at every whole time unit up to ``--t-end``;
  t0            has a t0 the scoring would pick, on the cycle grid, with
                t0 + window inside the run -- the same function the scoring uses;
  resume frame  has a full frame strictly BEFORE t0 whose resume-state sidecar
                record exists (a fork resumes from it and runs on to t0);
  cycles        has ``cycles.h5`` rows on every cycle in [t0, t0 + window];
  code          was made by the commit in the invocation log (a warning if the
                present checkout differs: the fork reproduces the original
                trajectory only on the same code).

``--reproduce-log`` names the log of the best pT's ``--reproduce`` pass and
requires its closing line ``reproduced N of N identically; failed none; differ
none``. Prints one line per control, writes ``--out`` (JSON: each control's name,
t0, resume frame and verdict), and exits 1 on any failure. Warnings do not fail.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

import pt_fit_v3 as pf
from cell_measures import get_time_points
from history_io import RESULTS_DIR, load_history_file
from post_processing import (DIFFERENTIATION_WINDOW, _best_of_match_table,
                             _frame_match_table, initial_morphology_name)
import resume_state
import cycle_record

_TOL = 1e-6
REPRODUCED = re.compile(r"reproduced (\d+) of (\d+) identically; failed none; "
                        r"differ none")


class Verdict:
    """The checks of one control: each is (name, 'ok' | 'WARN' | 'FAIL', text)."""

    def __init__(self, name):
        self.name = name
        self.items = []
        self.info = {}

    def add(self, check, status, text=""):
        self.items.append((check, status, text))
        return status == "ok"

    @property
    def failed(self):
        return any(s == "FAIL" for _c, s, _t in self.items)

    @property
    def warned(self):
        return any(s == "WARN" for _c, s, _t in self.items)


def _runs_records(results_dir):
    """name -> list of records, from every pt_fit_v3_runs*.jsonl in the dir. A
    line cut short by an eviction is skipped, as every reader does."""
    out = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "pt_fit_v3_runs*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                out.setdefault(rec.get("name"), []).append(rec)
    return out


def _invocation_commits(results_dir):
    """Every commit the invocation log names."""
    commits = set()
    for path in glob.glob(os.path.join(results_dir, "pt_fit_v3_invocations*.jsonl")):
        with open(path) as fh:
            for line in fh:
                try:
                    c = json.loads(line).get("commit")
                except ValueError:
                    continue
                if c:
                    commits.add(str(c).split()[0])
    return commits


def _head_commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=here, text=True).strip()
    except Exception:                                            # noqa: BLE001
        return None


class use_results_dir:
    """Point every module that copied ``RESULTS_DIR`` at ``path`` for a ``with``
    block. The fit's helpers (run_finished, load_run, load_history_file,
    _recorded_L0 ...) read the module global, and the best pT's controls live in
    another directory (``--reproduce``'s) than the pT = 0 ones."""

    MODULES = ("history_io", "pt_fit_v3", "run_model", "post_processing",
               "cell_measures")

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.saved = {}
        for name in self.MODULES:
            mod = sys.modules.get(name)
            if mod is not None and hasattr(mod, "RESULTS_DIR"):
                self.saved[name] = mod.RESULTS_DIR
                mod.RESULTS_DIR = self.path
        return self

    def __exit__(self, *exc):
        for name, old in self.saved.items():
            sys.modules[name].RESULTS_DIR = old
        return False


def _on_grid(t, step=pf.LI_INTERVAL):
    k = round(t / step)
    return abs(k * step - t) <= _TOL * max(1.0, abs(t))


def check_control(name, stage, initial, mech, li, pt, array, repeat, t_end,
                  window, targets, results_dir, records, commits, head,
                  all_repeats):
    v = Verdict(name)
    folder = os.path.join(results_dir, name)
    if not os.path.isdir(folder):
        v.add("folder", "FAIL", "no folder %s" % folder)
        return v
    # --- finished, scored ----------------------------------------------------
    last = pf.last_cycle_time(name)
    if not pf.run_finished(name, t_end):
        v.add("folder", "FAIL", "cycles.h5 ends at %s, short of t_end %g" % (last, t_end))
        return v
    v.add("folder", "ok", "finished, last cycle %g" % last)
    scored = pf.scored_repeats(stage, initial, mech, li, pt, all_repeats, t_end)
    if scored and scored[0] == name:
        v.add("scored", "ok", "first run its array is scored on")
    else:
        v.add("scored", "FAIL", "the array's scored runs are %s: repeat %d is not the "
              "first (it failed or was replaced); say which run to use"
              % (scored, repeat))
    # --- seed, L0, record ----------------------------------------------------
    from run_model import _recorded_L0, _recorded_parameter
    want = pf.run_seed(stage, array, repeat)
    got = _recorded_parameter(folder, "seed")
    v.add("seed", "ok" if got is not None and int(got) == want else "FAIL",
          "recorded %s, derived %s" % (got, want))
    try:
        L0 = float(_recorded_L0(name))
        v.info["L0"] = L0
        v.add("L0", "ok", "%.6f" % L0)
    except Exception as exc:                                      # noqa: BLE001
        v.add("L0", "FAIL", "no recorded L0 (%s)" % exc)
    recs = records.get(name, [])
    if any(r.get("ok") for r in recs):
        v.add("record", "ok", "%d line(s)" % len(recs))
    else:
        v.add("record", "WARN", "no ok line in any pt_fit_v3_runs*.jsonl")
    # --- frames --------------------------------------------------------------
    archive = load_history_file(name)
    times = np.unique(np.asarray(get_time_points(archive), float))
    need = np.arange(0, int(np.floor(min(last, t_end) + _TOL)) + 1, dtype=float)
    missing = [float(t) for t in need if not np.any(np.abs(times - t) <= _TOL)]
    v.add("frames", "ok" if not missing else "FAIL",
          "%d full frames, every whole unit 0..%d%s" % (
              len(times), int(need[-1]),
              "" if not missing else "; MISSING %s" % missing[:8]))
    # --- t0, the way the scoring chooses it ------------------------------------
    cyc = pf.load_run(name, t_max=t_end)
    latest = float(np.max(get_time_points(cyc))) - window
    if latest < 0:
        v.add("t0", "FAIL", "run ends at %g, shorter than the %g window"
              % (latest + window, window))
        return v
    (mean_hchc, mean_hcsc), (sem_hchc, sem_hcsc) = targets
    table = _frame_match_table(cyc, float(mean_hchc), float(mean_hcsc), "delta_level",
                               li["pD"], sem=(float(sem_hchc), float(sem_hcsc)))
    t0, hchc, hcsc, j0 = _best_of_match_table(table, latest=latest)
    t0 = round(t0, 6)           # the cycle grid, free of float dust (8.200000000000001)
    v.info.update(t0=t0, hchc=hchc, hcsc=hcsc, J_initial=j0)
    end = t0 + window
    v.add("t0", "ok" if _on_grid(t0) and end <= last + _TOL else "FAIL",
          "t0 %.1f (J_initial %.3g); t0 + %g = %.1f %s the run's last cycle %.1f"
          % (t0, j0, window, end, "within" if end <= last + _TOL else "BEYOND", last))
    # --- the frame a fork resumes from ----------------------------------------
    before = times[times < t0 - _TOL]
    if not before.size:
        v.add("resume frame", "FAIL", "no full frame before t0 = %g" % t0)
    else:
        f = float(before.max())
        sidecar = resume_state.sidecar_path(os.path.join(folder, "history.hf5"))
        have = {}
        if sidecar and os.path.isfile(sidecar):
            have = {round(float(r["t"]), 6): r for r in resume_state._iter_records(sidecar)}
        rec = have.get(round(f, 6))
        if rec is None:
            v.add("resume frame", "FAIL", "frame t=%g has no resume-state record in %s"
                  % (f, sidecar))
        elif not rec.get("loop"):
            v.add("resume frame", "FAIL", "the record at t=%g carries no loop state" % f)
        else:
            v.info["resume_frame"] = f
            v.add("resume frame", "ok", "t=%g (%.1f cycles before t0)"
                  % (f, (t0 - f) / pf.LI_INTERVAL))
    # --- cycles in the window ---------------------------------------------------
    ct = np.asarray(cyc.time_stamps, float)
    grid = np.arange(round(t0 / pf.LI_INTERVAL), round(end / pf.LI_INTERVAL) + 1) * pf.LI_INTERVAL
    gaps = [float(t) for t in grid if not np.any(np.abs(ct - t) <= _TOL)]
    v.add("cycles", "ok" if not gaps else "FAIL",
          "%d cycles in [%g, %g]%s" % (len(grid), t0, end,
                                       "" if not gaps else "; MISSING %s" % gaps[:8]))
    # --- the code that made it -------------------------------------------------
    if commits and head and not any(head.startswith(c) or c.startswith(head)
                                    for c in commits):
        v.add("code", "WARN", "this checkout is %s, the invocation log names %s"
              % (head, sorted(commits)))
    elif not commits:
        v.add("code", "WARN", "no invocation log, so the code is unchecked")
    else:
        v.add("code", "ok", "commit %s" % head)
    v.info.update(name=name, array=array, stage=stage, pt=pt, last_cycle=last)
    return v


def reproduce_ok(path):
    if not path:
        return None
    with open(path, errors="replace") as fh:
        text = fh.read()
    m = list(REPRODUCED.finditer(text))
    return bool(m) and m[-1].group(1) == m[-1].group(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mechanics", required=True,
                    help="the best-pair JSON the fit ran with (mech_v3.json)")
    ap.add_argument("--pt", type=float, nargs="+", default=[0.0],
                    help="the pT values whose controls to audit (0 and the best pT)")
    ap.add_argument("--stage", default="P0")
    ap.add_argument("--arrays", type=int, nargs="+", default=list(range(pf.N_ARRAYS)))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--li", type=float, nargs=3, metavar=("pS", "pR", "pD"))
    ap.add_argument("--t-end", dest="t_end", type=float, default=pf.T_END)
    ap.add_argument("--window", type=float, default=DIFFERENTIATION_WINDOW)
    ap.add_argument("--results", default=RESULTS_DIR,
                    help="the dir holding the runs (default TISSUE_RESULTS_DIR)")
    ap.add_argument("--results-for", dest="results_for", action="append", default=[],
                    metavar="PT=DIR",
                    help="the dir holding that pT's controls, where it is not --results "
                         "(the best pT's are in the --reproduce pass's dir)")
    ap.add_argument("--reproduce-log", dest="reproduce_log",
                    help="log of the best pT's --reproduce pass; required for any "
                         "pT other than 0")
    ap.add_argument("--out", default="verify_controls.json")
    a = ap.parse_args(argv)

    mechanics, sha = pf.load_mechanics(a.mechanics, [a.stage])
    li = dict(pf.FIT_LI) if a.li is None else dict(zip(("pS", "pR", "pD"), a.li))
    mech = mechanics[a.stage]
    mean, sem = pf.experimental_pair_targets(a.stage)
    targets = ((mean[0], mean[1]), (sem[0], sem[1]))
    dirs = {"%g" % float(pt): d for pt, _, d in (s.partition("=") for s in a.results_for)}
    head = _head_commit()
    all_repeats = list(range(1, pf.N_REPEATS + 1))

    report, bad, warned = [], 0, 0
    print("[controls] %s | results %s %s | mechanics %s sha %s | li %s"
          % (a.stage, a.results, dirs or "", a.mechanics, sha[:10], li))
    for pt in a.pt:
        results = dirs.get("%g" % pt, a.results)
        records, commits = _runs_records(results), _invocation_commits(results)
        repro = reproduce_ok(a.reproduce_log) if pt != 0.0 else None
        if pt != 0.0 and not repro:
            print("[controls] pT %g: the --reproduce log %s" % (
                pt, "is missing" if not a.reproduce_log else
                "does not end with 'reproduced N of N identically; failed none; "
                "differ none'"))
            bad += 1
        for i in a.arrays:
            initial = initial_morphology_name(i, a.stage)
            name = pf.run_name(a.stage, initial, mech, li, pt, a.repeat)
            with use_results_dir(results):
                v = check_control(name, a.stage, initial, mech, li, pt, i, a.repeat,
                                  a.t_end, a.window, targets, results, records,
                                  commits, head, all_repeats)
            bad += v.failed
            warned += v.warned
            tag = "FAIL" if v.failed else ("WARN" if v.warned else "ok")
            print("%-4s pT %-7g array %d  %s  t0 %s  resume from %s" % (
                tag, pt, i, name, v.info.get("t0", "?"), v.info.get("resume_frame", "?")))
            for check, status, text in v.items:
                if status != "ok":
                    print("       %-4s %-13s %s" % (status, check, text))
            report.append({"name": name, "pt": pt, "array": i, "stage": a.stage,
                           "dir": results,
                           "ok": not v.failed, "warnings": v.warned,
                           "t0": v.info.get("t0"), "resume_frame": v.info.get("resume_frame"),
                           "last_cycle": v.info.get("last_cycle"), "L0": v.info.get("L0"),
                           "checks": [list(x) for x in v.items]})
    with open(a.out, "w") as fh:
        json.dump({"stage": a.stage, "results": a.results, "mechanics_sha256": sha,
                   "li": li, "t_end": a.t_end, "window": a.window, "repeat": a.repeat,
                   "commit": head, "controls": report}, fh, indent=1, default=float)
    print("[controls] %d control(s), %d failure(s), %d with warnings -> %s"
          % (len(report), bad, warned, a.out))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
