"""Checks of the rebuilt workbooks against what they must reproduce."""
import os
import numpy as np
import pandas as pd

R = r"D:\kasirer\model_results\phase1_hybrid_postfix"
NEW = os.path.join(R, "submission")
OLD = (r"C:\Users\Kasirer\Phd\mouse_ear_project\papers"
       r"\Dynamic lateral inhibition in the utricle\Raw Data")
HYB = "hybrid_model_results(figure 6 + E6).xlsx"
ABL = "model_ablation_tables (figure 6).xlsx"
ok = True


def check(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("  [%s] %s %s" % ("OK " if cond else "BAD", label, extra))


def same(a, b, keys, label, skip=()):
    a = a.set_index(keys).sort_index(); b = b.set_index(keys).sort_index()
    check(label + ": same rows", a.index.equals(b.index), "(%d vs %d)" % (len(a), len(b)))
    if not a.index.equals(b.index):
        return
    worst = []
    for c in a.columns:
        if c in skip or c not in b.columns:
            continue
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            d = np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float))) if len(x) else 0
            nan_ok = (x.isna() == y.isna()).all()
            if not (nan_ok and (np.isnan(d) or d < 1e-9)):
                worst.append((c, d, nan_ok))
        elif not (x.astype(str) == y.astype(str)).all():
            worst.append((c, "text differs", None))
    check(label + ": same values", not worst, str(worst[:6]))


new = pd.read_excel(os.path.join(NEW, HYB), sheet_name=None)
old = pd.read_excel(os.path.join(OLD, HYB), sheet_name=None)
newa = pd.read_excel(os.path.join(NEW, ABL), sheet_name=None)
olda = pd.read_excel(os.path.join(OLD, ABL), sheet_name=None)
print("hybrid sheets", list(new), "\nold          ", list(old))
check("hybrid: same sheets, same order", list(new) == list(old))
check("ablation: same sheets, same order", list(newa) == list(olda),
      "%s vs %s" % (list(newa), list(olda)))
for s in new:
    if s in old:
        check("hybrid %s: same columns" % s, list(new[s].columns) == list(old[s].columns),
              str(set(new[s].columns) ^ set(old[s].columns)))
for s in newa:
    if s in olda:
        check("ablation %s: same columns" % s, list(newa[s].columns) == list(olda[s].columns),
              str(set(newa[s].columns) ^ set(olda[s].columns)))

print("\n-- pT = 0 must equal the old workbook where the stress is not involved")
r0n, r0o = new["runs"][new["runs"].pT == 0], old["runs"][old["runs"].pT == 0]
same(r0n, r0o, ["model_name"], "runs pT=0")
p0n, p0o = new["pT"][new["pT"].pT == 0], old["pT"][old["pT"].pT == 0]
same(p0n, p0o, ["stage", "pT"], "pT sheet pT=0")
e0n, e0o = new["events"][new["events"].pT == 0], old["events"][old["events"].pT == 0]
same(e0n, e0o, ["model_name", "cell_id", "t_differentiated"], "events pT=0")
rn = new["reverse_events"]; ro = old["reverse_events"]
rn0 = rn[rn.model_name.isin(r0n.model_name)]; ro0 = ro[ro.model_name.isin(r0n.model_name)]
same(rn0, ro0, ["model_name", "cell_id", "t_reverted"], "reverse events pT=0")
same(new["experiment_summary"], old["experiment_summary"], ["stage", "term"],
     "experiment_summary")

print("\n-- other sweep points must equal the post-fix sweep table built 30 Oct")
sw = pd.read_pickle(os.path.join(R, "fullmodel_runs_ps0.08667.pkl"))
rest = new["runs"][(new["runs"].pT != 0) & ~np.isclose(new["runs"].pT, 0.08556)]
same(rest.drop(columns=["n_reverse_events", "reverse_per_100_events"]),
     sw[~np.isclose(sw.pT, 0.08556)], ["model_name"], "runs, other sweep points")
swp = pd.read_pickle(os.path.join(R, "fullmodel_psigma_ps0.08667.pkl"))
swp = swp.rename(columns={c: c.replace("psigma", "pT") for c in swp.columns})
swp = swp[~np.isclose(swp.pT, 0.08556)]
pn = new["pT"][(new["pT"].pT != 0) & ~np.isclose(new["pT"].pT, 0.08556)]
same(pn[[c for c in swp.columns if c in pn.columns]], swp, ["stage", "pT"],
     "pT sheet, other sweep points", skip=[c for c in pn.columns if "reverse" in c])

print("\n-- pT = 0.08556: everything from the archived re-runs")
import sys; sys.path.insert(0, r"C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8")
loc = pd.read_pickle(os.path.join(R, "rebuild_scripts", "remeasure_0.08556.pkl"))
r8 = new["runs"][np.isclose(new["runs"].pT, 0.08556)]
m = r8.merge(loc[["model_name", "t0", "n_differentiation_events", "t_final"]],
             on="model_name", suffixes=("", "_arch"))
check("runs 0.08556: t0, t_final, event counts = archive re-measure",
      len(m) == 60 and np.allclose(m.t0, m.t0_arch) and np.allclose(m.t_final, m.t_final_arch)
      and (m.n_differentiation_events == m.n_differentiation_events_arch).all())
e8 = new["events"][np.isclose(new["events"].pT, 0.08556)]
cnt = e8.groupby("model_name").size().reindex(r8.model_name).fillna(0)
check("events 0.08556: per-run counts = runs sheet",
      (cnt.to_numpy() == r8.set_index("model_name").n_differentiation_events.to_numpy()).all())
arch_ev = sum(len(x) for x in loc["_events"])
check("events 0.08556: total = archive re-measure", len(e8) == arch_ev, "(%d vs %d)" % (len(e8), arch_ev))
es = new["edge_stress_runs"]; es8 = es[np.isclose(es.pT, 0.08556)]
n_ok = (~r8.collapsed.astype(bool)).sum()
check("edge stress 0.08556: every non-collapsed run measured",
      es8.model_name.nunique() == n_ok, "(%d of %d)" % (es8.model_name.nunique(), n_ok))
rv = pd.read_pickle(os.path.join(R, "fullmodel_reverse_runs.pkl"))
check("reverse events: no measurement errors for pT 0 / 0.08556",
      (rv[rv.model_name.isin(set(r8.model_name) | set(r0n.model_name))]["error"].fillna("") == "").all())
# per run: the 4 Nov code drops the 5 collapsed runs (so the summary's common
# window is longer than on 1 Nov); every other per-run value must be identical
fa = pd.read_pickle(os.path.join(R, "face_stress_ps0.08556_per_run.pkl"))
fb = pd.read_pickle(os.path.join(R, "face_stress_ps0.08556_per_run.pkl.prefix_backup"))
coll = set(r8.loc[r8.collapsed.astype(bool), "model_name"])
check("face stress 0.08556: exactly the collapsed runs left out",
      set(fb.model_name) - set(fa.model_name) == coll and set(fa.model_name) <= set(fb.model_name),
      "(%d collapsed)" % len(coll))
same(fa, fb[~fb.model_name.isin(coll)], ["model_name", "time", "effectors", "group"],
     "face stress 0.08556 per run vs the 1 Nov tables")

print("\n-- the fix changes the pT = 0 stress, by ~1/1.95 on contractility")
fo = old["face_stress"]; fo = fo[(fo.pT == 0) & (fo.effectors == "contractility")]
f0 = new["face_stress"]; f0 = f0[(f0.pT == 0) & (f0.effectors == "contractility")]
m = fo.merge(f0, on=["stage", "group", "time"], suffixes=("_old", "_new"))
ratio = (m.mean_old / m.mean_new).replace([np.inf, -np.inf], np.nan).dropna()
print("  old/new face stress at pT=0 (contractility): median %.3f, p5-p95 %.3f-%.3f, n %d"
      % (ratio.median(), ratio.quantile(.05), ratio.quantile(.95), len(ratio)))
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
