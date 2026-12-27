# Tissue model: contact-length dependent, mechanically regulated lateral inhibition

Code for the computational part of *Dynamic lateral inhibition in the utricle*
(Supplementary Information, "Theory and computational analysis"). This README
walks through every step the SI describes, in the SI's own order, and names the
command that runs it.

- **Code** (this branch, `manuscript`): Zenodo DOI `<to be added>`
- **Model results** (simulation archives, initial arrays, fit records): Zenodo
  DOI `<to be added>`
- **Lateral-inhibition-only model** (SI sections 2, 5, 6): a separate
  repository, Zenodo DOI `<to be added>`
- **Raw-data tables** (the xlsx workbooks behind the figures): submitted with
  the paper, not stored here.

Licensed under the GNU General Public License v3.0 (`LICENSE`), the license of
tyssue, which the model builds on.

---

## 1. Setup

### 1.1 Python environment

Tested with Python 3.10.16 and

| package | version |
|---|---|
| numpy | 2.2.4 |
| scipy | 1.15.2 |
| pandas | 2.2.3 |
| matplotlib | 3.10.1 |
| tables (PyTables, the HDF5 history backend) | 3.10.1 |
| networkx | 3.4.2 |
| openpyxl | 3.1.5 |
| pytest | 9.0.3 |

```bash
conda create -n tyssue -c conda-forge python=3.10 numpy scipy pandas matplotlib pytables networkx openpyxl pytest
```

The hierarchical p-values (the GLMM/LMM comparisons) come from
`statistical_analysis` in the `tissue_analyzing_tool` package of
[tissue_image_processing](https://github.com/kasirershahartau/tissue_image_processing),
which also needs `statsmodels` and `scikit-posthocs`. The initial-array
selection (§2) and the scripts that print p-values import it.

### 1.2 tyssue

The model is built on [tyssue](https://github.com/damcb/tyssue). **The PyPI
release does not work** (it fails with "change of datatype in edge table").
Use the GitHub source at commit `14e93f8ef24e389166aafd105ddd6ea3b0b2272f`,
with the small patch in `tyssue_local.patch` applied. The patch reads only the
time column when opening a history (memory), silences a pandas deprecation
warning, and adds a stub for tyssue's unbuilt C extension. It changes no
dynamics.

```bash
git clone https://github.com/damcb/tyssue.git
cd tyssue
git checkout 14e93f8ef24e389166aafd105ddd6ea3b0b2272f
git apply ../tissue_model/tyssue_local.patch
```

Do not `pip install` it. Put its `src` folder on `PYTHONPATH` instead.

### 1.3 Environment variables

| variable | what | default |
|---|---|---|
| `PYTHONPATH` | this folder and `<tyssue>/src` | - |
| `TISSUE_RESULTS_DIR` | root of every run folder (the results deposit unpacks here) | a Windows path; **set it** |
| `EXPERIMENTAL_DATA_DIR` | the experimental measurements the model is scored against (npy, pickle, ODS) | a Windows path; **set it** |
| `CIRCULAR_ABLATION_FILE` | `circular_ablation_raw_data(figure 3 +E4).xlsx` | `Raw Data` beside the experimental folder |
| `TISSUE_ANALYZER_PATH` | the `tissue_analyzing_tool` folder (p-values only) | a Windows path |
| `MPLBACKEND` | set to `Agg` | - |
| `TISSUE_BEST_PT` | redraw the figures at another pT | `0.08556` |

```bash
export PYTHONPATH="$PWD:$HOME/tyssue/src"
export TISSUE_RESULTS_DIR=/data/model_results
export EXPERIMENTAL_DATA_DIR="/data/Experimental Data"
export MPLBACKEND=Agg
python -c "import tyssue, history_io; print(tyssue.__file__); print(history_io.RESULTS_DIR)"
```

### 1.4 Check the install

```bash
python -m pytest -q        # 287 passed, 6 skipped (about 7 minutes)
```

### 1.5 What to expect

- Simulations are single-threaded. Every driver takes `--workers` and runs
  independent simulations in parallel. Most also take `--dry-run`, which
  prints what would run and runs nothing; use it first.
- A run folder is named by its parameters, so asking for a run that already
  exists reuses it instead of re-running it. Interrupted drivers can be
  restarted with the same command.
- One hybrid-model run takes minutes to an hour and writes about 1 GB of
  history. The full pT sweep is about 1 TB; it was run on a 48-core Azure VM
  (see `AZURE_GUIDE.md`).
- **Runs are statistically, not bitwise, reproducible.** The initial
  Notch/Delta/repressor levels are drawn from an unseeded generator, and
  tyssue's topology code uses Python's unseeded `random`. Re-running a command
  gives an equivalent ensemble, not the same trajectories. The exact initial
  state of every published run is frame 0 of its `history.hf5` in the results
  deposit, and every table and figure below can be rebuilt from those archives
  without simulating.

### 1.6 Modules (SI sections 2-3)

| module | SI | what |
|---|---|---|
| `lateral_inhibition_model.py` | 2, 3.5, 3.7 | the contact-length LI ODEs (Eqs. 7-9), with the mechanosensitive Delta gate (Eq. 23) |
| `inner_ear_model.py` | 3, 3.4, 3.6 | the two-cell-type vertex model, the Delta-dependent α and Γ (Eqs. 16-17), edge tension T = dE/dl (Eq. 22) |
| `solvers.py` | 3.1 | forward-Euler integration with the adaptive dt |
| `virtual_sheet.py` | 3.2 | virtual vertices |
| `topological_events.py` | 3.3 | T1, division, delamination, ablation, sharp-angle removal |
| `periodic_sheet.py` | - | periodic boundary conditions |
| `run_model.py` | - | `run()`: one simulation and its run folder. Supplementary Table 1's defaults are its keyword defaults |
| `post_processing.py`, `cell_measures.py` | 5, 7 | the measurements and scores |

---

## 2. Initial configurations (SI section 4)

**Build random arrays.** Each starts from a 400-cell hexagonal lattice and
evolves for 25 time units with A0 ~ U(0, 1) and Γ ~ U(0, 0.2) redrawn every
time unit, with divisions on (`division_area` 1.2).

```bash
python azure_run.py random-arrays --n 10 --workers 10
```

This writes `random_periodic_array0` ... `random_periodic_array9`.

**Pick the best frame for each stage, and store it.**

```bash
python -c "import post_processing as pp; pp.find_best_timepoint_for_random_arrays(indices=range(10)); pp.store_best_time_point_for_random_arrays()"
```

Every saved frame of each array is compared with the first frame of each E17.5
and P0 movie. The comparison is the hierarchical (GLMM, Poisson) p-value of the
neighbour-count distribution, from `statistical_analysis` (§1.1), and the frame
with the highest p-value is kept for each stage. The chosen times go to
`pval_results.txt`, and each array's p-value trace is saved beside it
(`pval_vs_time.png` / `.npz`).

The second command writes `random_periodic_array<i>_for_E17` and
`random_periodic_array<i>_for_P0`: the 20 initial arrays every later step
starts from. Each is checked for self-intersecting faces. If an array's best
frame is its last one, continue that array 5 more time units with
`run_model.run(..., continue_existing_run=True)` and repeat the selection.

> New arrays come out statistically equivalent, not identical (§1.5), and the
> raw random-array histories behind the published 20 were not kept. **Use the
> 20 arrays in the results deposit** to reproduce the paper (Supplementary
> Table 2).

**Figures**

| figure | command |
|---|---|
| Supp. Fig. 2b, p-value against time | written by the selection step above: `random_periodic_array<i>/pval_vs_time.png` |
| Supp. Fig. 2c, neighbour-count histograms | `python plot_initial_array_neighbor_hist.py` |
| mean neighbour number against the experiment | `python plot_initial_array_neighbors.py` |

From here on divisions are off in every simulation.

---

## 3. Lateral-inhibition-only model (SI sections 2, 5, 6)

The fixed-morphology model, the Delta threshold pD (5.1), the frame matching
(5.2), the event definitions (5.3), the averaging (5.4), Jpatterns (5.5), the
(pS, pR) grid and Supplementary Figure 3 come from a separate
lateral-inhibition-only code. It is **not in this repository**: it has its own
repository and its own Zenodo record, DOI `<to be added>`.

This repository takes three things from it:

1. **The fitted parameters**, written as constants in the drivers: pS = 0.1
   (`NOTCH_SENSITIVITY`), pR = 0.3 (`REPRESSOR_SENSITIVITY`), and the E17.5
   threshold pD = 0.355079 (`ATOH_SENSITIVITY`, used for both stages), all in
   `run_fitted_full_model.py`.
2. **The best-matching steady-state pattern of each initial array**: the
   lowest-Jpatterns Notch/Delta/repressor levels plus the array's own
   threshold. They are stored into each initial-array folder with

   ```bash
   python -c "import post_processing as pp; pp.save_li_levels_from_best_row_json('best_row_per_morphology.json')"
   ```

   and the mechanical fit (§4) reads them (`use_saved_threshold`). The arrays
   in the results deposit already contain them.
3. **Its result tables**, for comparison with the hybrid model:

   ```bash
   python build_li_only_workbook.py --dir "<lateral inhibition only results>"
   python compare_scores_by_source.py --li-dir "<lateral inhibition only results>"
   ```

---

## 4. Mechanical parameters (SI section 7)

### 4.1 Evaluating one parameter point

Following the steps listed in SI 7.5:

1. Start from each initial array's best LI-only steady state, with that array's
   own threshold pD setting each cell's α and Γ (Eqs. 16-17). These are the
   levels stored in §3, step 2.
2. Set the initial A0 from Eq. 34.
3. Run the mechanics alone (cell types frozen, `no_differentiation`) to steady
   state.
4. Measure χ²roundness and χ²shrinkage (Eqs. 28, 32).
5. Update A0 from Eq. 33 and run again until A0 converges (2-4 iterations).
6. Ablate cells 337, 304, 65 and 114, run to steady state again, and measure
   χ²abl-area (Eq. 29).

An evaluation runs on all 10 arrays of the stage, and the measurements are pooled
into Jmech (Eq. 38). `mechanics_eval.py` runs one array; the A0 iteration in
step 5 is in `selfconsistent_scan.py`. The grid and 1D scans in §4.2 keep A0 at
its Eq. 34 value. `grid_fit_mechanics_v2.py`, `p0_rgamma_scan.py` and
`selfconsistent_scan.py` take `--stage`; `p0_rgamma_scan.py` keeps its
historical name but runs either stage.

### 4.2 The search, in the order of SI 7.5

All outputs land in `$TISSUE_RESULTS_DIR`. Every script resumes from its JSON
if interrupted.

**E17.5**

1. **2D search** under RHC:SC = αHC = ΓHC/ΓSC, over RHC:SC ∈ {1.25, 1.75, 2.5,
   3.5, 5.0} × ΓSC ∈ {0.002, 0.006, 0.010, 0.014, 0.0175}. Best: RHC:SC = 3.5,
   ΓSC = 0.0175.

   ```bash
   python grid_fit_mechanics_v2.py --stage E17.5        # grid_fit_mechanics_v2_E17.5.json
   ```
2. **1D search over ΓHC/ΓSC** at αHC = 3.5, ΓSC = 0.0175, over {1.1, 1.25,
   1.4, 1.55, 1.757, 1.85, 1.94}.

   ```bash
   python p0_rgamma_scan.py --stage E17.5               # e17_rgamma_scan.json
   ```
3. **ΓSC search with ΓHC at its upper bound** (the largest ΓHC giving A0 < π/4
   by Eq. 34), over ΓSC ∈ {0.009, 0.0105, 0.0125, 0.0145, 0.0175}. Best:
   αHC = 3.5, ΓSC = 0.0105, ΓHC/ΓSC = 6.746, A0 = 0.74181.

   ```bash
   python selfconsistent_scan.py --stage E17.5          # e17_selfconsistent_scan.json
   ```

**P0**

4. **αHC from the stress ratio** (Eq. 39): αHC(P0) = 1.757. The script also
   runs P0 at αHC = ΓHC/ΓSC = 1.757, ΓSC = 0.0175, the point the 1D search
   below is anchored on.

   ```bash
   python p0_from_e17_stiffness.py                      # p0_from_e17_stiffness.json
   ```
5. **1D search over ΓHC/ΓSC** at αHC = 1.757, ΓSC = 0.0175, over {1.1, 1.25,
   1.4, 1.55, 1.757, 1.85, 1.94}:

   ```bash
   python p0_rgamma_scan.py --stage P0                  # p0_rgamma_scan.json
   ```
6. **ΓSC search with ΓHC at its upper bound**, over ΓSC ∈ {0.0075, 0.009,
   0.0105, 0.0125, 0.0145}. Best: αHC = 1.757, ΓSC = 0.0105, ΓHC/ΓSC = 3.851,
   A0 = 0.7585.

   ```bash
   python p0_boundary_scan.py                           # A0 held at pi/4: p0_boundary_scan.json
   python selfconsistent_scan.py --stage P0             # A0 iterated:     p0_selfconsistent_scan.json
   ```

   Steps 4-6 read the JSONs of the steps before them (step 1, then step 4), so
   run them in this order.

The two `*_selfconsistent_scan.json` files are what every later step reads its
mechanics from (`run_fitted_full_model.best_point`):

| | αHC | ΓSC | ΓHC/ΓSC | ΓHC | A0 |
|---|---|---|---|---|---|
| E17.5 | 3.5 | 0.0105 | 6.746125 | 0.070834 | 0.741812 |
| P0 | 1.757 | 0.0105 | 3.850522 | 0.040430 | 0.758542 |

The scripts default to `--workers 30`. The whole fit took about 36 hours on a
32-core VM. `MECHANICAL_FIT_HISTORY.md` records the steps with their dates and
intermediate results.

**Tables and figures**

```bash
python build_mechanics_table.py --workers 3        # mechanics_runs / mechanics_points (.xlsx + .pkl)
python build_experimental_tables.py                # the experimental targets, as tables
python plot_mechanics_fit_violin.py                # the fit results (Extended Data Fig. 6b)
python plot_mechanical_fit_supplement.py --only grid       # Supp. Fig. 4a
python plot_mechanical_fit_supplement.py --only boundary   # Supp. Fig. 4b
python plot_mechanical_fit_history.py              # the step-by-step figures of MECHANICAL_FIT_HISTORY.md
python plot_experimental_scoring_data.py           # every experimental number the fit is scored on
python plot_experimental_cell_areas.py             # Supp. Fig. 1c
```

`SHRINKAGE_ESTIMATE_METHOD.md` derives the shrinkage estimate (SI 7.3, Eqs.
30-34). `solve_preferred_area.py` and `sweep_preferred_area.py` are its
numerical checks.

---

## 5. Hybrid model (SI section 8)

The hybrid model couples the LI ODEs to the vertex model quasi-statically:
mechanics relaxes to steady state, then LI advances (Eqs. 7, 9, 19, 14-17). It
starts from the initial arrays with near-zero LI levels drawn from U(0, 0.01),
uses pS, pR and pD from §3 at both stages and the stage's mechanics from §4, and
runs until both steady states are reached (cap t = 100). Run folders are
`fullmodel_v2[r<k>]_ps<pT>_..._random_periodic_array<i>_for_<stage>`, where
`r<k>` is the repeat (none for repeat 1).

### 5.1 No mechanosensitivity, pT = 0 (SI 8.1)

Three repeats per array, both stages (60 runs):

```bash
python run_psigma_repeats.py --psigma 0 --repeats 1 2 3 --workers 6
```

### 5.2 How much mechanosensitivity (SI 8.2)

The tension each cell feels, Yn (Eq. 23), over time, by cell type and HC
neighbour count. It is measured on the pT = 0 runs, where it has no effect:

```bash
python face_stress_ps0_groups.py --psigma 0 --workers 4
python plot_face_stress_groups.py                  # Supp. Fig. 5a
```

### 5.3 Fitting pT (SI 8.3)

A coarse grid over 0.06-0.12 refined twice around the best point, three
repeats per array per pT, both stages, scored jointly on Jpatterns (Eq. 40):

```bash
python azure_run.py find-psigma \
    --mechanical-params '{"E17.5":{"gamma_sc":0.0105,"R_gamma":6.746124660721616,"R_alpha":3.5,"A0":0.741812389049632},"P0":{"gamma_sc":0.0105,"R_gamma":3.850521945713907,"R_alpha":1.757,"A0":0.7585423232230211}}' \
    --psigma-bounds 0.06 0.12 --n-grid 7 --n-refine 2 \
    --n-sheets 10 --n-repeats 3 --workers 46
```

Scores are written to `psigma_scores_*.json` after every point, so an
interrupted sweep resumes. `AZURE_GUIDE.md` §9 is the step-by-step version for
a cloud VM. The chosen value is in `best_pt.py` (`BEST_PT = 0.08556`), which
also explains why it was chosen over the nominal minimum, 0.08667.

The chosen pT alone (both stages, three repeats):

```bash
python run_psigma_repeats.py --psigma 0.08556 --repeats 1 2 3 --workers 6
```

**Tables.** The figure workbooks were assembled by the scripts in
`postfix_tables/` (see its README), which drive these builders:

```bash
python build_run_table.py --pattern "fullmodel_v2*_ps*" --workers 6    # per-run measurements
python build_fullmodel_table.py --workers 6        # runs + per-pT scores: fullmodel_tables.xlsx
python add_fullmodel_events.py --pt 0.08556        # the chosen pT's differentiation events
python count_reverse_events.py --workers 4         # HC -> SC reversals
python build_edge_stress_table.py --workers 4      # interface tension by HC:HC / HC:SC / SC:SC
python face_stress_ps0_groups.py --psigma 0.08556 --workers 4
python build_experimental_tables.py
```

**Figures**

| figure | command |
|---|---|
| Supp. Fig. 5b, scores against pT | `python plot_supp_pt_scores.py` |
| Main Fig. 6b-c, neighbour pairs and HC neighbours at differentiation | `python plot_neighbor_pairs.py`, `python plot_hc_neighbors_bars.py --figure full`, `python plot_neighbor_pair_bars.py --figure full` |
| Extended Data Fig. 6d, isolated SCs | `python plot_isolated_sc_violin.py` |
| interface tension by pair type | `python plot_edge_stress_violin.py`, `python compare_edge_stress_pvalues.py` |
| face tension by group, both pT | `python plot_face_stress_groups.py` |
| reverse differentiation | `python plot_reverse_events_box.py` |

### 5.4 Single-HC ablation (SI 8.4)

1. Continue the first repeat of each P0 array until a strict steady state: a
   5-time-unit window with no differentiation event at all.

   ```bash
   python strict_steady_state.py --psigma 0 0.08556 --stage P0 --workers 10
   ```

   An array that never reaches one is flagged and is not ablated. Check the
   verdict table before step 2.
2. Fork each strict steady state five times, each time ablating a different
   randomly chosen HC, and run 5 time units:

   ```bash
   python ablate_from_strict.py --repeats 5 --workers 10
   ```
3. Measure each differentiation event's distance from the ablated cell on the
   frame before the ablation, and compare with the experiment in cell
   diameters (2·sqrt(area/π)):

   ```bash
   python build_ablation_table.py                     # ablation_tables.xlsx: overall, runs, events
   python compare_ablation_distance_to_experiment.py  # distance_vs_experiment sheets
   python plot_ablation_distance_vs_experiment.py     # Main Fig. 6f
   ```

---

## 6. Other scripts

Exploratory work that shaped the fit, kept so the record is complete:
`cross_stage_comparison.py`, `calibrate_time_by_notch_inhibition.py`,
`check_steady_state.py`, `ablate_single_hc.py`, `ablate_psigma_repeats.py`,
`extend_psigma_repeats.py`, `revive_dead_runs.py`, `rescore_psigma.py`,
`score_psigma_pooled.py`, `compare_psigma_points.py`, `rank_psigma_scores.py`,
`correlate_score2_with_time.py`, `count_reverse_differentiation.py`,
`run_psigma_sweep_v2.py`, `p0_gamma_scan.py`, `score_point.py`,
`run_best_point.py`, `run_full_model.py`, and the `plot_*` scripts not listed
above. Each one's docstring says what it is for.

`extract_li_seeds.py` builds a reproducibility package from a set of runs:
parameters plus frame 0 of each history, without the full archives.

`lateral_inhibition_parameters.md` collects the literature values behind the
lateral-inhibition length scale (SI 2.4).

## 7. Edge tension

Since commit d04930e, the tension the gate reads is T = dE/dl = Γn Ln + Γm Lm
(Eq. 22). Before it, the tension was a projection of the vertex forces, which
was about 1.95 times too large and had the wrong sign on about half the edges.
Every pT > 0 result in the paper uses the corrected tension; pT = 0 runs do not
read it. `postfix_tables/README.md` records how the figure tables were rebuilt
after the fix.
