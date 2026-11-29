"""Evaluating one parameter point of the mechanical fit on one initial sheet.

Runs the sheet (and, when asked, its ablation partner), measures the mechanical
observables the fit is scored on, and returns them as distributions rather than
summary numbers so the caller can pool across sheets before comparing with
experiment.

A run that fails is reported as such rather than substituted: a parameter point
whose simulation dies is a fact about that point, and scoring it from a partial
archive would hide it.
"""

import logging

from run_model import (run, MECHANICS_TERMS, _DEFAULT_ATOH_SENSITIVITY,
                       _FIT_SAVE_INTERVAL, _li_levels_kwargs_for_initial_sheet,
                       _short_run_folder_name, _strip_results_prefix)
from post_processing import extract_model_mechanics

def base_run_name(args):
    """The results folder the task's BASE run is written to -- the one name
    both the worker and a driver use, so a driver can find a run (and its
    recorded seed) even when the task failed and returned nothing."""
    args = tuple(args)
    (gammaSC, gammaHC_ratio, alphaHC_ratio, initial, _stage, _abl, _frame,
     fix_threshold, type_by, _w, _p, _pw, _rr, shape_index, base_qst, _aqst,
     line_tension, hc_shape_index, sc_shape_index, bending,
     preferred_area) = args[:21]
    per_cell = bool(args[21]) if len(args) > 21 else False
    statistic = str(args[22]) if len(args) > 22 and args[22] else "max"
    atoh = (fix_threshold if type_by == "delta_level" and fix_threshold is not None
            else _DEFAULT_ATOH_SENSITIVITY)
    return _short_run_folder_name(
        initial, gammaSC, gammaHC_ratio, alphaHC_ratio, 0,
        atoh_sensitivity=atoh, shape_index=shape_index,
        quasi_static_threshold=base_qst,
        line_tension=line_tension, bending=bending,
        hc_shape_index=hc_shape_index, sc_shape_index=sc_shape_index,
        preferred_area=preferred_area, preferred_area_per_cell=per_cell,
        steady_state_statistic=statistic)


def terms_from_runs(base_name, ablation_name=None, ablated_labels=None,
                    ablation_ids=None, type_by="delta_level", threshold=None,
                    post_ablation_frame=-1, require_ablated_removed=False):
    """The observables of one simulation, read from its FINISHED runs.

    The single extraction step of :func:`_evaluate_mechanics_for_sheet`, kept
    separate so a fit can be re-scored from its run folders alone (the grid
    driver's ``--re-extract``) through exactly the code that scored it, and
    without running anything. ``ablation_name=None`` is a simulation whose
    ablation run failed: only the base-run terms are measured.
    """
    ablation_kwargs = {}
    if ablation_name:
        ablation_kwargs = dict(ablation_model_name=ablation_name,
                               ablated_cells=list(ablated_labels or []),
                               post_ablation_frame=post_ablation_frame,
                               require_ablated_removed=require_ablated_removed)
    terms = extract_model_mechanics(
        base_name, type_by=type_by, threshold=threshold, **ablation_kwargs)
    # The run's length unit L0 (mean initial perimeter), which the stress
    # needs to be made dimensionless (mechanics_scoring.dimensionless_stress).
    from run_model import _recorded_L0
    terms["length_unit"] = _recorded_L0(base_name)
    # Provenance for the per-simulation record: which runs, which cells.
    terms["base_run"] = base_name
    terms["ablation_run"] = ablation_name or None
    terms["ablated_labels"] = [int(c) for c in (ablated_labels or [])]
    terms["ablated_ids"] = ablation_ids
    return terms


def _evaluate_mechanics_for_sheet(args):
    """Run one initial sheet to steady state (and, if cells are ablated, the
    ablation run too), then return its per-term model DISTRIBUTIONS (not p
    values): ``{"area", "hc_roundness", "sc_roundness", "ablation"}`` arrays (the
    ablation entry is ``None`` when no cells are ablated). Returns ``None`` if the
    run / extraction degenerates (see below) so the caller simply drops that sheet
    from the pool.

    Distributions from every initial sheet are POOLED by
    :func:`find_mechanical_parameters`' objective and compared to the experiments
    with ONE hierarchical call per term (10 model runs vs 3 experimental
    repeats), instead of scoring each sheet against the experiments separately.
    That is why this worker no longer returns p values — the comparison happens
    once, after pooling.

    Module-level and single-argument so it is picklable for
    ``ProcessPoolExecutor`` — this is the unit parallelized across initial
    sheets. Area/roundness come from the un-ablated steady state; only the
    ablation term needs the extra ablation simulation, which is skipped
    entirely when ``ablated_cells`` is empty.

    The initial sheet's lateral-inhibition starting state is seeded from the
    ``{notch,delta,repressor}_levels.npy`` files sitting next to its history
    archive (see :func:`_li_levels_kwargs_for_initial_sheet`). The ablation
    run reloads the un-ablated run's own archive, which already carries those
    levels, so it doesn't re-load the files.

    ``fix_threshold`` and ``type_by`` are passed straight to
    :func:`extract_model_mechanics` so the HC/SC classification is identical for
    every sheet; ``fix_threshold=None`` keeps the per-run calculated mid-range
    threshold.

    A0. The 21-field task sets ONE preferred area for the whole tissue
    (``preferred_area``). An optional 22nd field asks for A0 PER CELL instead,
    taken from the initial array's own cell areas; ``preferred_area`` must then
    be None. The ablation run INHERITS those areas rather than re-measuring —
    it forks the base run's relaxed steady state, and re-measuring there would
    make it a different mechanical system from the run it is compared against.

    Steady state. An optional 23rd field names the statistic both runs' stop
    reads: "max" (the default, historical) or "median" (median vertex speed,
    the strict criterion); the two quasi-static thresholds are cutoffs on it.
    An optional 24th field says how the ablation run ends: "steady" (the
    default) or "removed" -- once every ablated cell is gone, as in the
    experiment; the ablation threshold is then unused. An optional 25th is
    the t_end cap of both runs (None: run()'s default, 25).

    ``ablated_cells`` may also be ``{"ids": [...]}``: cells named by their
    persistent ``id`` (see :mod:`ablation_targets`), translated to the
    labels of the base run's last frame, which the ablation run forks from.
    """
    args = tuple(args)
    (gammaSC, gammaHC_ratio, alphaHC_ratio, initial, experimental_stage,
     ablated_cells, post_ablation_frame, fix_threshold, type_by,
     max_wall_seconds, min_progress_rate, progress_window_seconds,
     rerun_stalled_runs, shape_index,
     base_quasi_static_threshold, ablation_quasi_static_threshold, line_tension,
     hc_shape_index, sc_shape_index, bending, preferred_area) = args[:21]
    # OPTIONAL 22nd field, so the task tuples the existing drivers build
    # (grid_fit_mechanics_v2, p0_gamma_scan, p0_from_e17_stiffness,
    # score_point) keep working unchanged. True sets A0 per cell from the
    # initial array's areas instead of using ``preferred_area`` for the whole
    # tissue, and then ``preferred_area`` must be None.
    preferred_area_per_cell = bool(args[21]) if len(args) > 21 else False
    if preferred_area_per_cell and preferred_area is not None:
        raise ValueError(
            "a task cannot ask for per-cell A0 AND a uniform preferred_area "
            "(%r)" % (preferred_area,))
    a0_kwargs = dict(preferred_area_per_cell=True) if preferred_area_per_cell \
        else dict(preferred_area_override=preferred_area)
    # OPTIONAL 23rd field: the statistic both runs' steady-state stop reads
    # ("max" historical, "median" the strict criterion -- see run()). The two
    # quasi-static thresholds are then cutoffs on THAT statistic.
    steady_state_statistic = (str(args[22]) if len(args) > 22 and args[22]
                              else "max")
    # OPTIONAL 24th field: how the ABLATION run ends. "steady" (default,
    # historical) uses the same steady-state stop as the base run, at
    # ablation_quasi_static_threshold; "removed" stops once every ablated cell
    # is gone, which is the experiment's protocol (run()'s ``ablation_stop``).
    ablation_stop = (str(args[23]) if len(args) > 23 and args[23]
                     else "steady")
    # "steady_near" = "steady", with the steady state judged on the median
    # vertex speed of the cells touching the ablated ones only (the cells the
    # ablation score reads), not the whole tissue's bulk drift.
    steady_state_near_ablation = ablation_stop == "steady_near"
    if steady_state_near_ablation:
        ablation_stop = "steady"
    # OPTIONAL 25th field: the t_end CAP of both runs (each stops earlier on
    # its own rule). None keeps run()'s default of 25, which is SHORTER than
    # the median-1e-3 base run needs (it settled at t=27.5 on E17.5 array 4).
    t_end_kwargs = ({} if len(args) <= 24 or args[24] is None
                    else dict(t_end=float(args[24])))
    # OPTIONAL 26th field: {"base": seed, "ablation": seed} -- REPLAY a
    # recorded simulation exactly. Without it each run draws (and records) its
    # own seed. The seed is not in the folder name, so a replay must write to
    # a results dir that does not already hold the runs, or the existing
    # folder is reused instead of re-simulated.
    seeds = (dict(args[25]) if len(args) > 25 and args[25] else {})
    base_seed_kwargs = ({} if seeds.get("base") is None
                        else dict(seed=int(seeds["base"])))
    ablation_seed_kwargs = ({} if seeds.get("ablation") is None
                            else dict(seed=int(seeds["ablation"])))
    # Optional non-progress safety net: a crawling parameter region bails with a
    # RuntimeError (caught below) so it scores worst-case instead of stalling.
    stall_kwargs = dict(max_wall_seconds=max_wall_seconds,
                        min_progress_rate=min_progress_rate,
                        progress_window_seconds=progress_window_seconds)

    # When the classification threshold is a DELTA threshold (type_by ==
    # 'delta_level' — e.g. the per-sheet values loaded from threshold.npy via
    # use_saved_threshold), drive the simulation's atoh_sensitivity from it too,
    # so the MODEL itself makes cells with delta ABOVE the threshold high-atoh
    # (HC) and below it low-atoh (SC). atoh_sensitivity is the delta half-max of
    # the Atoh1 Hill, so atoh_level crosses the 0.5 differentiation threshold
    # exactly at delta == threshold. This keeps the simulated cell types /
    # mechanics consistent with how the same cells are classified for the
    # comparison, instead of gating atoh at a fixed default while classifying at
    # a different (loaded) threshold.
    atoh_kwargs = {}
    if type_by == "delta_level" and fix_threshold is not None:
        atoh_kwargs["atoh_sensitivity"] = fix_threshold

    # The base run's results-folder name is DETERMINISTIC from (initial sheet,
    # parameters) — compute it up front so every START / DONE / FAILED line names
    # the exact folder on disk, INCLUDING a failure in the p-value comparison
    # that happens AFTER the runs finished (where the exception traceback alone
    # doesn't say which run it was for).
    model_name = base_run_name(args)
    print("[mechanics] START  %s  (initial=%s, gammaSC=%.4g, gammaHC_ratio=%.4g, "
          "alphaHC_ratio=%.4g, shape_index=%.4g)" % (model_name, initial, gammaSC,
                                   gammaHC_ratio, alphaHC_ratio, shape_index), flush=True)

    # Resolved BEFORE the try so a genuine config error (e.g. partial LI files)
    # still fails loudly instead of being masked as a "bad parameter point".
    li_kwargs = _li_levels_kwargs_for_initial_sheet(initial)

    try:
        base_name = _strip_results_prefix(
            run(gammaSC, gammaHC_ratio, alphaHC_ratio, 0, initial,
                no_differentiation=True, reuse_existing_run=True,
                rerun_stalled_runs=rerun_stalled_runs, shape_index=shape_index,
                quasi_static_threshold=base_quasi_static_threshold,
                line_tension=line_tension, bending=bending,
                hc_shape_index=hc_shape_index, sc_shape_index=sc_shape_index,
                save_interval=_FIT_SAVE_INTERVAL,
                # only what the score reads: no images, labels or contact matrix
                fit_outputs_only=True,
                steady_state_statistic=steady_state_statistic,
                **a0_kwargs, **base_seed_kwargs,
                **li_kwargs, **stall_kwargs, **atoh_kwargs, **t_end_kwargs))

        ablation_kwargs = {}
        ablation_ids = None
        ablation_choice = None
        if isinstance(ablated_cells, dict):
            # Cells given by their persistent ``id`` (ablation_targets chooses
            # them once per pattern). The ablation run takes LABELS of the
            # frame it forks from -- the base run's last -- so translate there;
            # a cell that delaminated during the base run is simply not there.
            from ablation_targets import labels_for_ids
            from post_processing import load_history_file
            ablation_ids = [int(i) for i in ablated_cells["ids"]]
            _spec = ablated_cells.get("after_relaxation")
            _h = load_history_file(base_name)
            _last = _h.retrieve(float(max(_h.time_stamps)))
            _last.arrange_sheet_from_history()
            ablation_choice = "initial"
            if _spec:
                # CHOOSE AFTER RELAXATION. Relaxing the mechanics breaks HC-HC
                # contacts, so cells picked on the initial array for their HC
                # neighbour can have lost it by the time they are ablated, and
                # the ablation ratio is then undefined. Pick them on the frame
                # the ablation forks from, HCs with an HC neighbour first, by
                # the same seeded rule as on the initial array.
                from ablation_targets import choose_ablation_hcs
                try:
                    _ids, _info = choose_ablation_hcs(
                        _last, _last.face_df["delta_level"].to_numpy(float),
                        fix_threshold, n=int(_spec["n"]),
                        min_separation=int(_spec["min_separation"]),
                        seed=int(_spec["seed"]))
                    ablation_ids = [int(i) for i in _ids]
                    ablated_cells = [int(c) for c in _info["labels"]]
                    _gone = []
                    ablation_choice = "relaxed"
                    print("[mechanics] %s: ablating %s chosen after relaxation "
                          "(HC/SC neighbours %s)"
                          % (model_name, ablated_cells, _info["neighbours_hc_sc"]),
                          flush=True)
                except ValueError as exc:
                    print("[mechanics] %s: no cells could be chosen after "
                          "relaxation (%s); using the initial-array choice"
                          % (model_name, exc), flush=True)
                    ablated_cells, _gone = labels_for_ids(_last.face_df,
                                                          ablation_ids)
            else:
                ablated_cells, _gone = labels_for_ids(_last.face_df, ablation_ids)
            if _gone:
                print("[mechanics] %s: ablation target id(s) %s left during the "
                      "base run; ablating the other %d"
                      % (model_name, _gone, len(ablated_cells)), flush=True)
        if ablated_cells:
            try:
                with_ablation_name = _strip_results_prefix(
                    run(gammaSC, gammaHC_ratio, alphaHC_ratio, 0, base_name,
                        no_differentiation=True, ablated_cells=ablated_cells,
                        reuse_existing_run=True, rerun_stalled_runs=rerun_stalled_runs,
                        shape_index=shape_index,
                        quasi_static_threshold=ablation_quasi_static_threshold,
                        line_tension=line_tension, bending=bending,
                        hc_shape_index=hc_shape_index, sc_shape_index=sc_shape_index,
                        # Per-cell A0 is INHERITED here, not re-measured: this
                        # run forks the base run's relaxed steady state, whose
                        # frame carries the initial array's areas in
                        # prefered_area_initial.
                        **a0_kwargs,
                        steady_state_statistic=steady_state_statistic,
                        ablation_stop=ablation_stop,
                        steady_state_near_ablation=steady_state_near_ablation,
                        fit_outputs_only=True,
                        # Safe to coarsen ONLY when the analysis reads the LAST
                        # frame (-1), which is always recorded. A positive frame
                        # INDEX would point at a different simulation time under
                        # a coarse cadence, so keep those dense.
                        save_interval=(_FIT_SAVE_INTERVAL
                                       if post_ablation_frame == -1 else None),
                        **ablation_seed_kwargs,
                        **stall_kwargs, **atoh_kwargs, **t_end_kwargs))
                ablation_kwargs = dict(ablation_name=with_ablation_name,
                                       ablated_labels=ablated_cells,
                                       post_ablation_frame=post_ablation_frame,
                                       require_ablated_removed=(
                                           ablation_stop == "removed"))
            except FileNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001
                # The ablation run is EXTRA (only the ablation term needs it). If
                # it degenerates — e.g. at stiff parameters a virtual-vertex
                # collapse cascade empties a face and tyssue's
                # drop_two_sided_faces indexes face_df with a face-less mask
                # (pandas IndexingError) — don't throw away the base run's
                # perfectly good area/roundness. Skip ONLY the ablation term for
                # this sheet; the pool tolerates sheets that contribute no
                # ablation ratio.
                print("[mechanics] ABLATION FAILED %s  (%s: %s); keeping base run, "
                      "skipping ablation term"
                      % (model_name, type(exc).__name__, exc), flush=True)
                ablation_kwargs = {}

        terms = terms_from_runs(base_name, type_by=type_by,
                                threshold=fix_threshold,
                                ablation_ids=ablation_ids, **ablation_kwargs)
        # The labels the ablation was ASKED for, even when its run failed and
        # nothing was extracted from it (as before this was factored out).
        terms["ablated_labels"] = [int(c) for c in (ablated_cells or [])]
        terms["ablation_choice"] = ablation_choice
        print("[mechanics] DONE   %s  %s"
              % (model_name, "  ".join(
                  "%s n=%d" % (t, 0 if terms.get(t) is None else len(terms[t]))
                  for t in MECHANICS_TERMS)), flush=True)
        return terms
    except FileNotFoundError:
        # A genuine config error (e.g. missing LI-level .npy files) is NOT a
        # degenerate parameter point — let it propagate loudly.
        raise
    except Exception as exc:  # noqa: BLE001
        # A single initial sheet can legitimately fail at extreme parameters: the
        # stiff steady-state geometry degenerates and the simulation / extraction
        # blows up in OPEN-ENDED ways — the solver hits its dt floor
        # (RuntimeError), a KDE inverts a singular covariance (LinAlgError), a
        # ratio divides by ~zero (ZeroDivisionError / FloatingPointError), the
        # hierarchical fit drops the stage coefficient (KeyError), or a topology
        # collapse cascade empties a face so tyssue's drop_two_sided_faces indexes
        # with a misaligned mask (pandas IndexingError). Enumerating every such
        # type proved brittle (each extreme corner finds a new one and, uncaught
        # inside a ProcessPoolExecutor worker, tears down the WHOLE optimization),
        # so ANY failure of the simulation / extraction is treated as "this sheet
        # degenerated": return None so the objective DROPS it from the pool and
        # compares the survivors; only if EVERY sheet degenerates is the point
        # scored worst-case. Genuine config errors (missing LI files ->
        # FileNotFoundError) are re-raised above so they still surface.
        print("[mechanics] FAILED %s  (%s: %s); dropping this sheet from the pool"
              % (model_name, type(exc).__name__, exc), flush=True)
        logging.getLogger("run_model").warning(
            "mechanics evaluation failed for %s (initial=%r) at gammaSC=%.4g "
            "gammaHC_ratio=%.4g alphaHC_ratio=%.4g (%s: %s); dropping this sheet "
            "from the pool",
            model_name, initial, gammaSC, gammaHC_ratio, alphaHC_ratio,
            type(exc).__name__, exc)
        return None
