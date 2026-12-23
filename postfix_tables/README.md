# Phase-1 hybrid tables after the edge-tension fix

How the Raw Data workbooks for figure 6 / E6 were rebuilt on 2026-12-20/22, after
the edge-tension fix (d04930e: the gate's tension is dE/dl = Gamma_n P_n +
Gamma_m P_m). The post-fix workbooks assembled on 4 Nov lived only in
`D:\Kasirer\results`, which was deleted; its backup on Z: predates them.

Outputs (`D:\kasirer\model_results\phase1_hybrid_postfix\submission\`, copied to
the paper's Raw Data folder):

- `hybrid_model_results(figure 6 + E6).xlsx`
- `model_ablation_tables (figure 6).xlsx`
- `hybrid_model_stress_figures_data.xlsx` (in Raw Data as
  `hybrid_model_stress_figures_data(figure E6).xlsx`)

## Inputs and code

- Runs: copied from the Z: backup into `D:\kasirer\model_results\phase1_hybrid_postfix`
  (`copy_phase1.ps1`, 154 GB: pT = 0 and pT = 0.08556 runs, repeats 1-3, the strict
  steady states and single-HC ablations at both pT, and the 20 initial arrays).
- Code: this branch (the table builders as of c4c23d8), with tyssue from the main
  checkout on PYTHONPATH and `TISSUE_RESULTS_DIR` set to the root above. The `.cmd`
  launchers expect the worktree at `..\tissue_model_tables_c4c23d8`.

## Order

1. `p1_compose_inputs.py`: runs table = the post-fix sweep table
   (`fullmodel_runs_ps0.08667.pkl`, built 30 Oct) + the pT = 0 rows of the pre-fix
   table; events = the pT = 0 rows only. pT = 0 is unaffected by the fix (gate off).
2. `p1_psigma_table.py`: the per-pT table; moves the reverse-event caches aside.
3. `p1_run_all.cmd`: reverse events, pT = 0.08556 events, face stress at both pT,
   edge stress, experimental tables, ablation table. It stops at
   `build_ablation_table.py`'s final printout (a psigma/pT KeyError, after
   everything is saved; fixed on scratch, 3f5e3d3).
4. `p1_cad.cmd`: ablation distance against the experiment.
5. `p1_remeasure.cmd`: re-measures the 60 pT = 0.08556 archives. They are re-runs
   from 1 Nov, not the cloud runs the sweep table measured (26/60 end at another
   time). User decision 2026-12-20: every pT = 0.08556 number comes from the
   re-runs.
6. `p1_use_reruns.py`: puts those rows in the runs table; the cloud rows are kept in
   `fullmodel_runs.pkl.cloud_0.08556`.
7. `p1_rerun_t0.cmd`: reverse events, events and edge stress again (they read t0).
8. `p1_drop_stale_events.py`: removes one stale event (`add_fullmodel_events.py`
   keeps old rows of a run that no longer has any event).
9. `p1_assemble.py`: the two workbooks, same sheets and columns as the pre-fix ones.
10. `p1_verify.py`: must print ALL CHECKS PASSED. pT = 0 identical to the pre-fix
    workbook wherever stress is not involved; other sweep points identical to the
    30 Oct table; pT = 0.08556 identical to the archive re-measurement; face stress
    at pT = 0 about 1/1.96 of the pre-fix value.
11. `p1_stress_figure_data.py`: the data behind the face-stress and edge-stress
    figures. Edge stress averages each run first, then the array's repeats, then
    over arrays (as the `edge_stress` sheet of the hybrid workbook).
    `plot_edge_stress_violin.py` pools each array's pairs instead, which differs by
    at most 0.94%.
