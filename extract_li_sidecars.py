"""Write the lateral-inhibition sidecars of the 20 initial arrays from the LI-only fit.

    python extract_li_sidecars.py                       # dry run: checks, writes nothing
    python extract_li_sidecars.py --write
    python extract_li_sidecars.py --write --force       # overwrite existing sidecars

The LI-only refit (done by Michal, at Hill exponent 5 and the SI rates) leaves
one record per initial morphology in ``best_repeat_per_morphology.json``: the
best repeat's final notch, delta and repressor levels (``N_final``,
``D_final``, ``R_final``) and its threshold p_D. The mechanical fit
(``grid_fit_mechanics_v3``) reads them as, beside each array's history,

    notch_levels.npy  delta_levels.npy  repressor_levels.npy  threshold.npy

Each levels array is indexed by ``unique_id`` (entry i = the cell with
``unique_id == i``), which for an extracted initial array is the face's
position; this is CHECKED against the array rather than assumed, and a length
mismatch stops the write. pS and pR differ between morphologies; they are not
needed by the mechanical fit, and go to ``li_sidecars_manifest.json`` for the
record.

The sidecars are written into DEST (default: the mechanical fit's directory,
which holds its own copy of the 20 initial arrays); the originals in
RESULTS_DIR are not touched.
"""
import argparse
import json
import os
import sys

import numpy as np

MECH_FIT_DIR = r"D:\Kasirer\model_results\mechanical_parameters_fit"
SOURCE = os.path.join(MECH_FIT_DIR, "best_repeat_per_morphology.json")
FIELDS = (("N_final", "notch_levels.npy"), ("D_final", "delta_levels.npy"),
          ("R_final", "repressor_levels.npy"))
SIDECARS = tuple(f for _, f in FIELDS) + ("threshold.npy",)
STAGE_TAG = {"E17": "E17", "P0": "P0"}


def array_name(rec):
    return "initial_array_%d_for_%s" % (int(rec["array_id"]), STAGE_TAG[rec["dev_stage"]])


def unique_ids(folder_name, dest):
    """The unique_id of every cell of the array, in face order."""
    os.environ["TISSUE_RESULTS_DIR"] = dest
    from history_io import load_history_file, get_time_points
    h = load_history_file(folder_name)
    sheet = h.retrieve(np.min(get_time_points(h)))
    return sheet.face_df["unique_id"].to_numpy().astype(int)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--dest", default=MECH_FIT_DIR)
    ap.add_argument("--write", action="store_true",
                    help="write the files (default: check only)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite sidecars that already exist")
    a = ap.parse_args(argv)

    with open(a.source) as fh:
        records = json.load(fh)
    seen, problems, plan = set(), [], []
    for rec in records:
        name = array_name(rec)
        if name in seen:
            problems.append("%s appears twice in %s" % (name, a.source))
        seen.add(name)
        folder = os.path.join(a.dest, name)
        if not os.path.isdir(folder):
            problems.append("%s: no such folder in %s" % (name, a.dest))
            continue
        existing = [f for f in SIDECARS if os.path.isfile(os.path.join(folder, f))]
        if existing and not a.force:
            problems.append("%s already has %s (use --force)" % (name, existing))
        uids = unique_ids(name, a.dest)
        arrays = {}
        for key, fname in FIELDS:
            v = np.asarray(rec[key], float)
            if v.shape[0] != uids.max() + 1:
                problems.append("%s: %s has %d entries, the array needs %d"
                                % (name, key, v.shape[0], uids.max() + 1))
            elif not np.isfinite(v).all():
                problems.append("%s: %s has non-finite entries" % (name, key))
            arrays[fname] = v
        if not (uids == np.arange(len(uids))).all():
            problems.append("%s: unique_id is not the face position; the levels "
                            "would need re-indexing" % name)
        thr = float(rec["threshold"])
        if not np.isfinite(thr):
            problems.append("%s: threshold is not finite" % name)
        plan.append((name, folder, arrays, thr, rec))
        print("%-26s cells %3d  pS %.2f pR %.2f  p_D %.4f  delta %.3g..%.3g"
              % (name, len(uids), rec["pS"], rec["pR"], thr,
                 arrays["delta_levels.npy"].min(), arrays["delta_levels.npy"].max()))
    missing = {"initial_array_%d_for_%s" % (i, s) for i in range(10) for s in ("E17", "P0")} - seen
    if missing:
        problems.append("no record for %s" % sorted(missing))
    if problems:
        print("\nPROBLEMS (nothing written):")
        for p in problems:
            print("  -", p)
        return 1
    if not a.write:
        print("\nall checks pass; rerun with --write to write the sidecars")
        return 0
    manifest = {}
    for name, folder, arrays, thr, rec in plan:
        for fname, v in arrays.items():
            np.save(os.path.join(folder, fname), v)
        np.save(os.path.join(folder, "threshold.npy"), np.float64(thr))
        manifest[name] = {k: rec[k] for k in
                          ("pS", "pR", "threshold", "repeat_idx", "sim_id",
                           "original_run_timestamp", "actual_end_time",
                           "chi2_score", "chi2_edge_initial_frame",
                           "chi2_out_of_newly_differentiated")}
    with open(os.path.join(a.dest, "li_sidecars_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("\nwrote %d sidecar sets and li_sidecars_manifest.json into %s"
          % (len(plan), a.dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
