"""Setting up, running and resuming simulations, and the run folder they live in.

:func:`run` is the entry point: it builds a sheet (fresh, from a saved array, or
continued from a frame of an earlier run), assembles the model, integrates, and
writes a run folder containing ``history.hf5``, the parameters, a debug log and
preview images.

The parts that are not obvious:

* **A run folder is named by its parameters**, hashed when the name would grow
  too long for the filesystem, so the same parameters resolve to the same folder
  and a repeated request can reuse the finished result instead of recomputing.
* **Resuming is not the same as restarting.** ``continue_existing_run`` reads the
  archive's last frame and carries the evolved state forward — including the
  differentiation levels, which must NOT be re-seeded, or the pattern is silently
  replaced by a fresh random one mid-run. What the archive cannot carry (both RNG
  streams mid-stream, the event order, the model's countdowns, the adaptive step)
  travels in a sidecar beside it, so a resume CONTINUES the original trajectory
  rather than starting a new one from the same sheet — see :mod:`resume_state`.
  Runs recorded before that sidecar existed have none, and resuming one still
  produces a fresh continuation; the resume says so in the log.
* **Failure is reported, not absorbed.** A run whose solver dies re-raises rather
  than returning a folder, so a caller scoring the output cannot mistake a
  corrupt or truncated archive for a result.
* **Long runs are bounded** by wall-clock and by progress rate, so a simulation
  that stops advancing is stopped rather than occupying a worker indefinitely.

Ablation is requested with ``ablated_cells``: those faces are removed once, at
the start, and the tissue relaxes around the hole.
"""
import numpy as np
import atexit
import hashlib
import logging
import os, shutil, sys
import random          # stdlib; seeded alongside numpy -- see the seed block
from tyssue import HistoryHdf5
# Force the non-interactive backend BEFORE pyplot is imported. The default here
# is ``qtagg``, under which every figure gets a FigureManagerQT -- a QMainWindow
# with a navigation toolbar (~10 QActions per figure) -- and Qt's C++ ownership,
# together with matplotlib's strong-reference callbacks
# (``cbook._StrongRef``), keeps the whole figure reachable after
# ``plt.close()``. Each surviving figure holds its Axes, its LineCollection and
# that collection's ~13,456 Path objects, one per sheet edge, so a run leaked
# 1,427,796 Paths = 1.32 GB (102 draws: 100 gif frames plus two stills),
# independent of t_end. Six workers then committed ~90 GB on a 32 GB box and
# three batch builds wedged, completing 1 array/h instead of 16.
#
# Every other batch entry point in the tree already does this (full_model.py
# and 20-odd plotting scripts); run_model was the one that did not, which is
# why array BUILDING was what kept dying. Pair with the clf()+close() in run().
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from virtual_sheet import VirtualSheet
from inner_ear_model import InnerEarModel, ContractilityPerimeterElasticity, BoundaryBending
from lateral_inhibition_model import (HILL_EXPONENT, HISTORICAL_HILL_EXPONENT,
                                      TAU_N, TAU_D, BETA, HISTORICAL_LI_RATES)
from tyssue.dynamics.effectors import LineTension, FaceAreaElasticity, FaceContractility
from history_io import create_gif_safe, random_array_name, RESULTS_DIR

# --------------------------------------------------------------------------- #
# Debug logging                                                               #
# --------------------------------------------------------------------------- #
# Loggers that the periodic / inner-ear pipeline writes to. These names are
# the dotted module paths Python's logging library uses for
# ``logging.getLogger(__name__)`` from inside each file. Keeping the list as
# a module-level constant makes attach AND detach (in the run() teardown)
# use the same target set.
_DEBUG_LOG_TARGETS = (
    "",  # root — catches everything via propagation
    "tyssue",
    "tyssue.solvers.viscous",  # the tyssue EulerSolver / our IVPSolver log
    "solvers",
    "topological_events",
    "virtual_sheet",
    "periodic_sheet",
    "inner_ear_model",
    "lateral_inhibition_model",
)


class _FlushFileHandler(logging.FileHandler):
    """A ``FileHandler`` that calls ``self.flush()`` after every emitted
    record so the log file stays current. With a vanilla
    ``FileHandler``, Python's internal buffer holds onto the most
    recent N records and only writes them out at shutdown — if the
    process dies via uncaught exception that's still fine (interpreter
    shutdown flushes), but on a hard crash (segfault in a C extension,
    Ctrl+C while inside a numpy routine, ...) the tail of the log can
    be lost. Per-record flushing makes the file usable as a running
    transcript.
    """

    def emit(self, record):
        super().emit(record)
        try:
            self.flush()
        except Exception:
            # Never let logging hide a real failure
            pass


def _enable_debug_log(log_path, append=False):
    """Attach a DEBUG-level ``_FlushFileHandler`` to all loggers in
    :data:`_DEBUG_LOG_TARGETS`, writing to ``log_path``.

    Returns the handler so the caller can flush / close / detach it in
    a ``finally`` block. Also registers an ``atexit`` callback that
    flushes the file on interpreter exit, so a partial run still
    leaves a usable log even if the caller forgot to clean up.

    Parameters
    ----------
    append : bool, default False
        When ``True``, open the log file in append mode so the
        original failed-run transcript is preserved and the resumed
        run's transcript lands underneath it. ``False`` (the default)
        truncates the file — the normal "fresh run" behaviour.
    """
    handler = _FlushFileHandler(
        log_path, mode=("a" if append else "w"), encoding="utf-8",
    )
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)s %(name)s "
        "%(filename)s:%(lineno)d: %(message)s",
        datefmt="%H:%M:%S",
    ))

    # Set the level on every target logger so their DEBUG/INFO records are
    # created, but attach the handler to the ROOT logger ONLY. Every record
    # propagates UP to root, so a single handler there captures each one
    # exactly once. Attaching the SAME handler to several loggers that lie in
    # one propagation chain — e.g. "tyssue.solvers.viscous" -> "tyssue" -> root,
    # all present in _DEBUG_LOG_TARGETS — made each such record be emitted once
    # per handler along the chain (3 duplicate lines for every solver warning,
    # 2 for a virtual_sheet/topological_events record).
    for logger_name in _DEBUG_LOG_TARGETS:
        logging.getLogger(logger_name).setLevel(logging.DEBUG)
    # Keep matplotlib's chatty DEBUG/INFO (font-manager "findfont" spam, backend
    # probing, ...) OUT of the file: root is at DEBUG and matplotlib propagates
    # to it, so without this the log fills with matplotlib noise. WARNING+ from
    # matplotlib still gets through.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    root_logger = logging.getLogger("")
    if handler not in root_logger.handlers:
        root_logger.addHandler(handler)

    def _final_flush():
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
    atexit.register(_final_flush)

    return handler


def _disable_debug_log(handler):
    """Detach ``handler`` from every logger in
    :data:`_DEBUG_LOG_TARGETS` (the symmetric undo of
    :func:`_enable_debug_log`) and close the underlying file. Safe to
    call even if some loggers don't currently hold the handler."""
    for logger_name in _DEBUG_LOG_TARGETS:
        lg = logging.getLogger(logger_name)
        if handler in lg.handlers:
            lg.removeHandler(handler)
    try:
        handler.flush()
    except Exception:
        pass
    try:
        handler.close()
    except Exception:
        pass

def initialize_sheet(nx, ny, distx=1, disty=1, max_bond_length=0.5, min_bond_length=0.05, periodic=True):
    sheet = VirtualSheet.planar_virtual_sheet_2d(
        'basic2D',  # a name or identifier for this sheet
        nx=nx,  # approximate number of cells on the x axis
        ny=ny,  # approximae number of cells along the y axis
        distx=distx,  # distance between 2 cells along x
        disty=disty,  # distance between 2 cells along y
        minimal_bond_length=min_bond_length,
        maximal_bond_length=max_bond_length,
        periodic=periodic
    )
    return sheet


def load_sheet_from_file(initial_sheet_name, two_dim=True, time_point=None,
                         force_periodic_box=None):
    """Load a :class:`VirtualSheet` from a saved HDF5 history archive.

    Parameters
    ----------
    initial_sheet_name : str
        Path prefix (no ``.hf5`` extension) to the archive.
    two_dim : bool, default True
        Whether to drop the ``z`` / ``sz`` / ... columns and put the
        sheet back into 2D mode.
    time_point : float, optional
        Specific time stamp to retrieve. When ``None`` (the default)
        the LAST recorded time point is used — the historical
        behaviour. Pass an explicit time when resuming a partially-
        completed run from a chosen moment instead of just the tail.
    force_periodic_box : (Lx, Ly), optional
        Fallback box dimensions used only when the archive lacks the
        ``_periodic_flag`` metadata (legacy archives written before
        periodicity was stashed on every snapshot). Lets a periodic
        run be resumed / forked from such an archive without loading
        it as non-periodic. A stored flag always takes precedence.
    """
    history = HistoryHdf5.from_archive(os.path.join(initial_sheet_name, "history.hf5"), eptm_class=VirtualSheet)
    if time_point is None:
        time_point = np.max(history.time_stamps)
    sheet = history.retrieve(time_point)
    sheet.arrange_sheet_from_history(two_dim, force_periodic_box=force_periodic_box)
    sheet.initiate_edge_order()
    return sheet


# Historical default for the Atoh1 Hill delta half-max (a.k.a. patoh). Shared by
# run() (its ``atoh_sensitivity`` default) and _short_run_folder_name (only a
# NON-default value is folded into the folder hash) so the two never drift.
_DEFAULT_ATOH_SENSITIVITY = 0.377
# Historical mechanical steady-state cutoff. Runs made at this value keep their
# existing folder names (and cached results); a run at any OTHER threshold gets a
# DISTINCT folder so reuse_existing_run can't wrongly reuse a differently-relaxed
# archive at the same (sheet, parameters).
_DEFAULT_QUASI_STATIC_THRESHOLD = 0.01


def _short_run_folder_name(initial_sheet_name, gammaSC, gammaHC_ratio,
                           alphaHC_ratio, psigma, ablated_cells=None,
                           atoh_sensitivity=_DEFAULT_ATOH_SENSITIVITY,
                           shape_index=0.0,
                           quasi_static_threshold=_DEFAULT_QUASI_STATIC_THRESHOLD,
                           line_tension=None,
                           hc_shape_index=None, sc_shape_index=None,
                           bending=None, preferred_area=None, stress_shift=0.0,
                           l0_ratio=1.0, preferred_area_per_cell=False,
                           steady_state_statistic="max",
                           hill_exponent=HILL_EXPONENT,
                           ablation_stop="steady",
                           li_rates=(TAU_N, TAU_D, BETA),
                           li_interval=None, max_relaxation_time=None,
                           steady_state_near_ablation=False,
                           dimensionless_stress=False):
    """Build a SHORT, deterministic, collision-resistant results-folder name.

    ``li_interval`` (time-scale separation) is a different coupling of the
    same equations, so it gets its own readable tag (``_tss<interval>``) and
    hash entry, and so does a relaxation cap; None keeps every older name.
    ``dimensionless_stress`` (the gate's stress in SI units) likewise gets
    ``_sdim``; False keeps every older name.

    The previous scheme embedded the full ``initial_sheet_name`` verbatim::

        periodic_from<initial>_gammaSC-..._gammaHC_ratio-..._..._psigma-...

    When one run was forked from another — the ablation run forks from the
    un-ablated run, and the parameter-fit runs fork from the fitted-morphology
    sheets — the parent's already-long name became part of the child's, so the
    names grew without bound and eventually overran the Windows 260-char path
    limit.

    Here the UNBOUNDED parts (the initial-sheet identity and the ablation
    list) are folded into a short hash, while the fitted parameters stay
    human-readable. The result has a small, fixed length no matter how the run
    was produced, and is still unique per
    ``(initial sheet, parameters, ablation)`` combination.

    gammaSC is formatted at ``%.4f`` (everything else stays ``%.2f``). The v2
    contractility fit sweeps gammaSC over ~0.002-0.018, where two decimals
    collapsed three grid points onto the same token: only ``preferred_area``
    (itself a function of gammaSC) kept the folders apart, which is far too
    thin a margin to rely on. Four decimals separates gammaSC values down to
    0.0001 in the name AND in the hash.

    NOTE this changes every fit_* folder name, so previously-computed runs are
    no longer matched by ``reuse_existing_run``. That is intended here: the v2
    model (p0=0, no bending) shares no parameter point with the old runs anyway,
    since their names carry p0hc/p0sc and bending tags.

    NOTE ALSO ``find_mechanical_parameters`` still caches objective values at
    ``round(value, 2)`` per parameter. That is a BO-era cache and it would
    collapse gammaSC values finer than 0.01 — irrelevant to the grid search
    (which caches per grid point by its own key), but it must be raised if the
    Bayesian path is ever used on this parameter range.
    """
    ablation_tag = "_".join(str(int(c)) for c in ablated_cells) if ablated_cells else ""
    # Canonical, fully-distinguishing description — only ever HASHED, never
    # used verbatim, so its length is irrelevant.
    canonical = "from=%s|gSC=%.4f|gHC=%.2f|aHC=%.2f|ps=%.2f|abl=%s" % (
        initial_sheet_name or "", gammaSC, gammaHC_ratio, alphaHC_ratio,
        psigma, ablation_tag,
    )
    # Only fold a NON-default atoh_sensitivity into the hash: runs made with the
    # historical default keep their existing folder names (and cached results),
    # while a fit that drives atoh_sensitivity from a loaded delta threshold gets
    # a DISTINCT folder instead of colliding with — and, via reuse_existing_run,
    # wrongly reusing — a default-atoh run at the same (sheet, gSC, gHC, aHC).
    if abs(atoh_sensitivity - _DEFAULT_ATOH_SENSITIVITY) > 1e-9:
        canonical += "|patoh=%.4f" % atoh_sensitivity
    # Likewise fold a NON-default shape_index (target perimeter P0=p0*sqrt(A0))
    # into the hash so a fit that adds it doesn't collide with the P0=0 runs.
    # Formatted at %.2f — the SAME resolution as the readable params above and as
    # find_mechanical_parameters' 2-decimal cache — so reuse_existing_run hits at
    # the same granularity for shape_index as for gSC/gHC/aHC (a finer %.4f made
    # equivalent 2-decimal points land in distinct folders and needlessly recompute).
    if abs(shape_index) > 1e-9:
        canonical += "|p0=%.2f" % shape_index
    # Likewise fold a NON-default mechanical steady-state cutoff into the hash so
    # a base run relaxed to 0.03 and an ablation run relaxed to 0.02 each get a
    # DISTINCT folder from the historical 0.01 runs (a different threshold stops
    # the relaxation at a different state → different roundness / area, so they
    # must NOT collide and be reused for one another).
    if abs(quasi_static_threshold - _DEFAULT_QUASI_STATIC_THRESHOLD) > 1e-9:
        canonical += "|qst=%.3f" % quasi_static_threshold
    # The MEDIAN-speed criterion is a different stopping rule from the max one
    # at any threshold, so it gets its own tag -- and carries the threshold at
    # full precision, because its useful cutoffs (~1e-3) sit below the
    # resolution of the 3-decimal qst tag above (5e-4 and 1e-3 would collide).
    if steady_state_statistic != "max":
        canonical += "|sss=%s:%.6g" % (steady_state_statistic,
                                       quasi_static_threshold)
    # Fold a non-None line tension into the hash so a line-tension fit gets
    # DISTINCT folders from the no-line-tension runs (it changes the relaxed
    # morphology, so they must not collide / be reused for one another).
    if line_tension is not None:
        canonical += "|lt=%.4f" % line_tension
    # Type-dependent shape index: fold each per-type target perimeter into the
    # hash so an HC/SC-split fit never collides with (or reuses) a run made with
    # the single shared shape_index above. Only folded when actually supplied, so
    # shared-shape_index runs keep their historical folder names.
    if hc_shape_index is not None:
        canonical += "|p0hc=%.2f" % hc_shape_index
    if sc_shape_index is not None:
        canonical += "|p0sc=%.2f" % sc_shape_index
    if bending is not None:
        canonical += "|bend=%.4f" % bending
    # Fold an explicit PREFERRED AREA into the hash. This is mandatory for
    # correctness: the target area sets the whole force balance (and, via
    # P0 = p0*sqrt(A0), the target perimeter), so runs at different preferred
    # areas must never collide or be reused for one another. NOTE runs made
    # BEFORE the L0-normalization fix used an effective preferred area of
    # pi/4*L0^2 (~12x larger) while passing nothing here — those folders are
    # stale and must not be reused; always supply preferred_area post-fix.
    if preferred_area is not None:
        canonical += "|pa=%.4f" % preferred_area
    # PER-CELL A0 is a different model from any single A0 -- every cell has its
    # own target area, taken from the initial array -- so it must never collide
    # with (or be reused for) a uniform-A0 run at the same parameters. There is
    # no value to fold in: the areas come from the initial sheet, which is
    # already in the hash.
    if preferred_area_per_cell:
        canonical += "|pacell=1"
    # Mechanosensitivity SHIFT K: changes the dynamics, so a non-zero value must
    # get its own folder (K=0 keeps the historical names).
    if stress_shift:
        canonical += "|ks=%.4f" % stress_shift
    # L0 / <perimeter>. This rescales the whole lateral-inhibition coupling, so
    # two runs differing only in l0_ratio produce different patterns and must
    # never collide or be reused for one another. 1.0 is the historical
    # assumption (L0 == average perimeter) and keeps the existing folder names.
    if abs(l0_ratio - 1.0) > 1e-9:
        canonical += "|l0r=%.4g" % l0_ratio
    # The Hill exponent changes every Hill function of the model -- the LI
    # dynamics AND the delta-to-mechanics interpolation of Eqs. 16-17 -- so
    # runs at two exponents must never share a folder. Only an exponent other
    # than the phase-1 one is folded in, so the archived l=3 runs keep their
    # names; since the DEFAULT is now 5, every new run carries the tag.
    if int(hill_exponent) != HISTORICAL_HILL_EXPONENT:
        canonical += "|hill=%d" % int(hill_exponent)
    # (tau_N, tau_D, beta~) of Eqs. 7-9 -- the LI dynamics. Folded in only
    # when they differ from phase 1's (1, 1, 1), so archived names survive.
    # Hash only: the new default set rides with the "_h5" tag in the readable
    # name, and spelling three rates out would lengthen every name.
    if any(abs(float(a) - b) > 1e-12 for a, b in zip(li_rates, HISTORICAL_LI_RATES)):
        canonical += "|tauN=%.6g|tauD=%.6g|beta=%.6g" % tuple(float(x) for x in li_rates)
    # How the ablation run ends. "steady" is the historical rule (the same
    # steady-state stop as any run); "removed" stops the moment the last
    # ablated cell has been removed, which is the experiment's protocol (the
    # area is measured once the hole has closed). A different end state, so a
    # different folder.
    if ablated_cells and ablation_stop != "steady":
        canonical += "|ablstop=%s" % ablation_stop
    # A steady state judged on the ablated cells' neighbours only is a
    # different stopping rule, so a different folder.
    if ablated_cells and steady_state_near_ablation:
        canonical += "|ssnear=1"
    if li_interval is not None:
        canonical += "|tss=%.6g" % float(li_interval)
        if max_relaxation_time is not None:
            canonical += "|relaxcap=%.6g" % float(max_relaxation_time)
    if dimensionless_stress:
        canonical += "|sdim=1"
    digest =hashlib.md5(canonical.encode("utf-8")).hexdigest()[:10]
    name = "fit_gSC%.4f_gHC%.2f_aHC%.2f_ps%.2f" % (
        gammaSC, gammaHC_ratio, alphaHC_ratio, psigma,
    )
    # Surface a NON-default shape_index in the readable prefix too (not only the
    # hash), so p0 runs are self-describing on disk; p0=0 keeps the historical name.
    if abs(shape_index) > 1e-9:
        name += "_p0%.2f" % shape_index
    # Surface a NON-default steady-state cutoff in the readable prefix too, so
    # 0.03 (base) / 0.02 (ablation) runs are self-describing on disk.
    if steady_state_statistic != "max":
        # e.g. "_medv0.001": the median-speed cutoff, at %g precision
        name += "_%sv%g" % (steady_state_statistic[:3], quasi_static_threshold)
    elif abs(quasi_static_threshold - _DEFAULT_QUASI_STATIC_THRESHOLD) > 1e-9:
        name += "_qst%.3f" % quasi_static_threshold
    if line_tension is not None:
        name += "_lt%.3f" % line_tension
    if bending is not None:
        name += "_bend%.3f" % bending
    if preferred_area is not None:
        name += "_pa%.3f" % preferred_area
    if preferred_area_per_cell:
        name += "_pacell"
    if stress_shift:
        name += "_ks%.3f" % stress_shift
    # Surface a non-default L0/<perimeter> ratio in the readable prefix too, so
    # an l0_ratio sweep is self-describing on disk. %g keeps 1e5 short.
    if abs(l0_ratio - 1.0) > 1e-9:
        name += "_l0r%.4g" % l0_ratio
    if int(hill_exponent) != HISTORICAL_HILL_EXPONENT:
        name += "_h%d" % int(hill_exponent)
    if li_interval is not None:
        name += "_tss%g" % float(li_interval)
    if dimensionless_stress:
        name += "_sdim"
    # Self-describing tag for the type-dependent shape index (HC/SC split).
    if hc_shape_index is not None or sc_shape_index is not None:
        name += "_p0hc%.2f_p0sc%.2f" % (
            hc_shape_index if hc_shape_index is not None else shape_index,
            sc_shape_index if sc_shape_index is not None else shape_index)
    name += "_%s" % digest
    if ablated_cells:
        # Keep a readable marker that this is the ablation variant (the
        # actual cell ids live in the hash above).
        name += "_abl"
        if ablation_stop == "removed":
            name += "rm"          # "_ablrm": stopped when the cells were gone
    return name


# Per-cell state that is NOT a parameter, so a resume must keep the archive's
# values rather than the by-type defaults ``update_specs(..., reset=True)``
# writes. ``type`` is the cell's identity and ``is_alive`` marks a cell on its
# way out; the rest come from ``inner.face_params`` / ``inner.edge_params``,
# i.e. exactly the columns ``update_cell_type_parameters`` interpolates in atoh
# (prefered_area, prefered_vol, contractility, area_elasticity,
# prefered_perimeter, bending, repulsion, repulsion_distance; line_tension on
# edges) and ``set_random_parameters`` re-draws. Taken from the model so a new
# parameter is covered automatically.
_RESUMED_STATE_EXTRA = {"face": ("type", "is_alive", "id")}
# ``id`` is here for a different reason: it is the persistent cell identity
# that analysis tracks cells ACROSS frames by, and InnerEarModel.__init__
# re-bases it to the row index on every construction. A run that removed a cell
# before the resume point would otherwise come back with every later cell
# relabelled.


def _restore_derived_columns(inner, saved):
    """Put the archive's per-cell derived state back after
    ``InnerEarModel.__init__`` reset it. Yields ``(element, columns)`` for the
    log. See the long note at the call site in :func:`run`."""
    derived = {
        "face": tuple(inner.face_params.keys()) + _RESUMED_STATE_EXTRA["face"],
        "edge": tuple(inner.edge_params.keys()),
    }
    out = []
    for element, columns in derived.items():
        live = inner.sheet.datasets.get(element)
        was = saved.get(element)
        if live is None or was is None:
            continue
        cols = [c for c in columns if c in was.columns and c in live.columns]
        if not cols:
            continue
        shared = live.index.intersection(was.index)
        if not len(shared):
            continue
        for col in cols:
            # Column at a time, preserving each one's dtype (``type`` is an
            # integer, and a block assignment would float it -- which
            # HistoryHdf5 rejects, having captured the dtypes already).
            live.loc[shared, col] = was.loc[shared, col].astype(
                live[col].dtype)
        out.append((element, cols))
    return out


# L0, the lateral-inhibition length_normalization_factor, written beside every
# run so a fork can INHERIT it instead of re-measuring.
_L0_FILE = "l0.txt"
_L0_MAX_DEPTH = 8                 # a chain deeper than this is a loop


def _recorded_parameter(folder, key):
    """The value ``run()`` recorded for ``key`` in ``<folder>/parameters.txt``
    (the ORIGINAL run's file; resumes write parameters_continueN.txt beside
    it), or None when there is no such record or it cannot be parsed."""
    import ast
    path = os.path.join(folder, "parameters.txt")
    if not os.path.isfile(path):
        return None
    prefix = key + ":"
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith(prefix):
                    return ast.literal_eval(line[len(prefix):].strip())
    except (OSError, ValueError, SyntaxError):
        return None
    return None


def _recorded_L0(run_name, results_dir=None, depth=0):
    """The L0 a run used, following forks back to the run that measured it.

    L0 is the mean cell perimeter of the sheet the model was built on, and it
    sets the strength of the lateral-inhibition coupling. Re-measuring it on a
    FORK is wrong: the tissue has settled by then, so a run forked from a
    steady state gets a ~9% larger L0 than the initial array it descends from
    and silently differs from its own source (see ablate_single_hc). So each
    run records the value it used, and a fork reads its source's.

    Order: this run's own record, then -- for an archive written before that
    record existed -- the source it was forked from, recursively, and finally
    None, which leaves the caller to measure.
    """
    results_dir = RESULTS_DIR if results_dir is None else results_dir
    if depth > _L0_MAX_DEPTH or not run_name:
        return None
    folder = os.path.join(results_dir, run_name)
    path = os.path.join(folder, _L0_FILE)
    if os.path.isfile(path):
        try:
            with open(path) as fh:
                return float(fh.read().strip())
        except (OSError, ValueError):
            pass
    # No record: walk to whatever this run was forked from. parameters.txt
    # dumps the locals BEFORE initial_sheet_name is joined to RESULTS_DIR, so
    # the name stored there is bare.
    params = os.path.join(folder, "parameters.txt")
    if not os.path.isfile(params):
        return None
    src, forked = None, False
    try:
        with open(params) as fh:
            for line in fh:
                if line.startswith("initial_sheet_name:"):
                    src = line.split(":", 1)[1].strip().strip("'\"")
                elif line.startswith("continue_from_time:"):
                    forked = line.split(":", 1)[1].strip() not in ("None", "")
    except OSError:
        return None
    if forked and src and src != run_name:
        return _recorded_L0(src, results_dir, depth + 1)
    # Not a fork, and no record: this is the run that STARTED the chain, so
    # its own first frame is the initial array. Measuring it here rather than
    # at the caller is what makes the inheritance transitive on archives
    # written before l0.txt existed -- an ablation resolves through its strict
    # steady state all the way back to the array.
    try:
        hist = HistoryHdf5.from_archive(os.path.join(folder, "history.hf5"),
                                        eptm_class=VirtualSheet)
        sheet = hist.retrieve(float(np.min(hist.time_stamps)))
        sheet.arrange_sheet_from_history()
        sheet.geom.update_all(sheet)
        return float(np.mean(sheet.face_df["perimeter"].to_numpy(float)))
    except Exception:                                       # noqa: BLE001
        return None


def _write_L0(folder, value):
    """Record the L0 this run used, for any fork taken from it later.

    ``repr`` (the shortest string that round-trips a float64 exactly), not
    ``%.12g``. L0 is a MEASURED mean perimeter -- on the plain lattice it is
    1.5 + sqrt(5) -- and 12 significant digits threw away the last ~15 bits.
    That was invisible until a resume: the inheriting run's L0 differed from
    the original's by ~6e-12 relative, which is nothing physically but makes
    ``set_random_parameters`` (A0 = N(mean, std) * L0**2) draw slightly
    different preferred areas, and the trajectories separate from there. Old
    records keep their 12 digits and are read exactly as before; a resume
    takes L0 from the resume sidecar, which carries it exactly.
    """
    try:
        with open(os.path.join(folder, _L0_FILE), "w") as fh:
            fh.write("%s\n" % repr(float(value)))
    except OSError:
        pass                      # a missing record only costs a re-measure


_ABLATED_IDS_FILE = "ablated_ids.txt"


def _ablation_neighbour_ids(sheet, ablated_cells):
    """Persistent ``id`` of every face touching an ablated face (the ablated
    faces themselves excluded): the cells whose area change the ablation
    score reads. ``ablated_cells`` are face LABELS of ``sheet``."""
    from ablation_targets import cell_adjacency
    adj = cell_adjacency(sheet)
    near = set()
    for c in ablated_cells:
        near |= adj[int(c)]
    near -= {int(c) for c in ablated_cells}
    return [int(sheet.face_df.at[g, "id"]) for g in sorted(near)]


def _ablated_cell_ids(sheet, ablated_cells, folder, resuming):
    """The persistent ``id`` of each ablated cell, for the removal stop.

    ``ablated_cells`` are face LABELS of the frame the ablation run starts
    from (the ablation handler writes ``face_df.loc[cell]``), and labels are
    re-compacted every time a face is removed, so they cannot identify a cell
    later in the run. ``id`` can. The translation is made once, on the frame
    the labels refer to, and written beside the run: a RESUME starts from a
    later frame, where the labels mean other cells (or nothing), so it reads
    the record instead of translating again.
    """
    path = os.path.join(folder, _ABLATED_IDS_FILE)
    if resuming:
        try:
            with open(path) as fh:
                return [int(tok) for tok in fh.read().split()]
        except (OSError, ValueError):
            raise ValueError(
                "cannot resume %s with ablation_stop='removed': it has no "
                "readable %s, and the ablated cell labels %s refer to the "
                "run's first frame, not to the one it resumes from"
                % (folder, _ABLATED_IDS_FILE, list(ablated_cells)))
    face_df = sheet.face_df
    if "id" not in face_df.columns:
        raise ValueError("ablation_stop='removed' needs the face 'id' column")
    missing = [c for c in ablated_cells if c not in face_df.index]
    if missing:
        raise ValueError("ablated cell(s) %s are not faces of this sheet"
                         % (missing,))
    ids = [int(face_df.at[c, "id"]) for c in ablated_cells]
    with open(path, "w") as fh:
        fh.write(" ".join(str(i) for i in ids) + "\n")
    return ids


def run(gammaSC, gammaHC_ratio, alphaHC_ratio, psigma, initial_sheet_name=None, ablated_cells=None,
        only_differentiation=False, no_differentiation=False, end_on_steady_state=True, t_end=25, dt=0.01,
        random_forces=False, name=None, continue_existing_run=False, divisions=False,
        continue_from_time=None, randomize_notch_delta_levels=False, stress_dependent=False,
        notch_levels=None, delta_levels=None, repressor_levels=None, verbose_log=True,
        max_wall_seconds=None, min_progress_rate=None, progress_window_seconds=30.0,
        reuse_existing_run=False, rerun_stalled_runs=False,
        atoh_sensitivity=_DEFAULT_ATOH_SENSITIVITY, shape_index=0.0,
        sharp_angle_threshold=0.1,
        quasi_static_threshold=_DEFAULT_QUASI_STATIC_THRESHOLD,
        line_tension=0.2,
        hc_shape_index=None, sc_shape_index=None, bending=None,
        notch_sensitivity=0.2, repressor_sensitivity=0.45, stress_hill_exponent=None,
        initial_notch_delta_level=None, preferred_area_override=None,
        save_interval=None, stress_shift=0.0, notch_inhibition=False,
        l0_ratio=1.0, inherit_length_unit=True, random_area_stage=None,
        uniform_delta_level=None, division_area=1.2, division_rule="area",
        division_interval=None, division_start=None, seed=None,
        restore_resume_state=True, preferred_area_per_cell=False,
        steady_state_statistic="max", hill_exponent=HILL_EXPONENT,
        ablation_stop="steady", tau_n=TAU_N, tau_d=TAU_D, beta=BETA,
        fit_outputs_only=False, li_interval=None, max_relaxation_time=None,
        steady_state_near_ablation=False, dimensionless_stress=False,
        ablation_time=None):
    """Run a simulation; optionally resume an interrupted one OR
    fork a fresh one from a chosen snapshot of an existing archive.

    Parameters
    ----------
    dimensionless_stress : bool, default False
        The unit of the stress the mechanosensitive gate reads (only matters
        with ``stress_dependent``). False is phase 1: face stress / L0, which
        is still in lattice units. True is the SI's dimensionless stress,
        face stress / (alpha_SC L0^4) -- every length in units of the mean
        initial perimeter L0 (see LateralInhibitionModel.stress_scale). A
        different gate, so it is folded into the folder name (``_sdim``) and
        a folder recorded with the other unit is refused.
    li_interval : float, optional
        TIME-SCALE SEPARATION between mechanics and Notch signalling (see
        ``IVPSolver.solve``). Each cycle relaxes the mechanics, lateral
        inhibition frozen, until ``steady_state_statistic`` stays below
        ``quasi_static_threshold`` (``"median"`` with 1e-3 is the mechanical
        fit's criterion), then integrates lateral inhibition for
        ``li_interval`` on the relaxed geometry. ``t_end`` is then SIGNALLING
        time and the run always goes to it: ``end_on_steady_state`` is
        ignored. ``save_interval`` must be a whole number of cycles (default:
        every cycle). A folder made in the other mode, or at another interval,
        is refused. None (the default) keeps the historical coupling, where
        lateral inhibition is integrated over the mechanical time steps.
    max_relaxation_time : float, optional
        With ``li_interval``: the most MECHANICAL time one relaxation may take
        before the cycle moves on regardless (logged as a warning, and counted
        in the run's closing summary). None: no cap.
    continue_existing_run : bool, default False
        If True, the run named ``name`` is treated as a partially
        completed archive sitting in ``results/<name>/<name>.hf5``.
        The sheet is loaded from that archive, every snapshot after
        ``continue_from_time`` is dropped, and the simulation
        continues writing into the SAME archive — no separate
        ``part2`` file. ``t_end`` is interpreted as the CUMULATIVE
        end time, so a run originally launched with ``t_end=100``
        that died at ``t=17.6`` can be resumed with the same
        ``t_end=100`` and it will only have to cover the remaining
        ``100 - continue_from_time`` units.

        A resume CONTINUES the original trajectory: the state the
        archive cannot hold — both RNG streams mid-stream, the
        shuffled event order, the ``random_forces`` / random-division
        countdowns, the solver's adaptive ``dt`` and save phase, the
        cell labels — is read back from the sidecar written beside
        the archive (:mod:`resume_state`). ``seed`` is then
        irrelevant to the continuation; the restored stream position
        decides it. Resuming an archive recorded BEFORE the sidecar
        existed still works but yields a fresh (statistically
        equivalent) continuation, and logs a warning saying so.

        If False, the standard "new run" behaviour applies:
        ``results/<name>/`` is created from scratch and the
        simulation starts at t=0.
    continue_from_time : float, optional
        When ``continue_existing_run`` is True, the time stamp to
        rewind to. ``None`` (the default) uses the LAST recorded
        time in the archive — handy when the previous run died with
        a clean tail and you just want to pick up where it stopped.
        Pass an explicit value to rewind further (e.g. to skip past
        a known-bad event).

        When ``continue_existing_run`` is False, ``continue_from_time``
        instead picks the SNAPSHOT of ``initial_sheet_name``'s
        archive to use as the initial condition for a brand-new run
        — a "fork" off a chosen moment. The source archive is NOT
        modified; results land in the fresh ``results/<name>/``
        folder; the new run's clock still starts at t=0. This is
        the same path the simulator has always taken when given an
        ``initial_sheet_name``, just with the snapshot chosen by
        time rather than always being the last one. ``None`` (the
        default) keeps the historical "load last snapshot"
        behaviour. A fork does NOT inherit the source run's live
        state (it is a new run, reproducible from its own seed); only
        a resume does.
    restore_resume_state : bool, default True
        On a resume, restore the live state from the sidecar beside
        the archive so the continuation is the one the original run
        would have taken. Pass False to continue from the same frame
        with a FRESH stream when a DIFFERENT tail is the point of the
        resume — e.g. :func:`restore_array_run`, which resumes a run
        from a fold-free frame precisely to replace the folded tail,
        or recovering an array build that died at the dt floor, where
        reproducing the original continuation would reproduce the
        crash. Both modes are reproducible: with the sidecar from the
        sidecar, without it from this run's recorded ``seed``.
    preferred_area_per_cell : bool, default False
        Set A0 PER CELL to that cell's area in the initial array,
        instead of taking one value for the whole tissue from
        ``preferred_area_override`` / the per-type ``preferred_area``.
        A0 then stops being a fitted parameter and becomes data: the
        array's area heterogeneity is inherited rather than replaced
        by a uniform target. The value is fixed for the whole run and
        inherited by every fork and resume off it — in particular the
        ablation run, which forks from the base run's relaxed steady
        state and must stay the same mechanical system as the base
        run. See :meth:`InnerEarModel.set_preferred_area_per_cell`.
        Incompatible with ``random_forces`` (which re-draws A0 per
        cell every few time units) and with
        ``preferred_area_override``.
    steady_state_statistic : {"max", "median"}, default "max"
        What ``end_on_steady_state`` compares with
        ``quasi_static_threshold``: the largest vertex-velocity
        component (``"max"``, historical) or the median per-vertex
        speed (``"median"``). The max plateaus on topological noise
        (~0.02-0.03 from t~20 on the E17.5 arrays), so a cutoff on it
        stops at the first quiet stretch; the median decays smoothly,
        and ``"median"`` with ``quasi_static_threshold=1e-3`` is the
        strict criterion chosen for the mechanical fit's BASE run.
        Measured on E17.5 array 4 at the phase-1 parameters it stopped
        at t=27.5, bit-identical to a no-stop run up to there, with the
        HC/SC roundness ratio 1.4% of its total change short of its
        t=50 value. A median run gets its own folder (``_medv<thr>``).
    hill_exponent : int, default HILL_EXPONENT (5)
        The exponent of every Hill function in the model: ``l`` (the
        repressor's inhibition of Delta) and ``m`` (the signal's
        activation of the repressor, and Delta's activation of Atoh1,
        which is the Hill of Eqs. 16-17 that sets each cell's
        mechanics), and the mechanosensitivity gate unless
        ``stress_hill_exponent`` overrides it. Phase 1 ran at 3
        (``HISTORICAL_HILL_EXPONENT``); pass 3 to name, reuse or
        resume one of those runs. Any other value is in the folder
        name (``_h<value>``), and a folder recorded at a different
        exponent is refused rather than reused or resumed.
    tau_n, tau_d, beta : float, default TAU_N, TAU_D, BETA (0.15, 0.30, 0.5)
        The dimensionless rates of SI Eqs. 7-9: Notch and Delta degradation
        over repressor degradation, and Notch over Delta production (the
        literature estimates of SI 2.4; beta~ = 0.5 confirmed). Phase 1 ran
        with all three at 1; pass those to name, reuse or resume one of its
        runs. Any other set is folded into the folder hash, and a folder
        recorded with different rates is refused, as for ``hill_exponent``.
    fit_outputs_only : bool, default False
        Write only what the mechanical fit reads: the history, the log,
        parameters.txt, l0.txt, the resume sidecar and cell_info.pkl. The
        two still images, movie.gif, labels.npy and contact_matrix.npy are
        skipped, and so is the drawing that produces the images, which saves
        ~5 MB and a few seconds per run. Output-only, so it is not part of
        the folder name; a run made this way simply lacks those files.
    steady_state_near_ablation : bool, default False
        With ``ablated_cells`` and the median steady-state statistic, judge
        the steady state on the vertices of the ablated cells' NEIGHBOURS
        only (the cells the ablation score reads) instead of the whole
        tissue, whose bulk drift can decide when the run stops. A different
        stopping rule, so a different folder.
    ablation_stop : {"steady", "removed"}, default "steady"
        How a run with ``ablated_cells`` ends. ``"steady"`` keeps the
        historical rule: ``end_on_steady_state`` decides, exactly as for
        any other run. ``"removed"`` stops the moment every ablated cell
        has been removed from the tissue, and records that frame as the
        last -- the experiment measures the neighbours once the hole has
        closed, and a whole-tissue steady-state test stops the ablation
        run whenever the BULK drift happens to fall below the cutoff,
        unrelated to the ablation (median 1e-3 stopped it at t=10.5 with
        the HC/SC area-change ratio 0.016 short of its long-time value).
        ``end_on_steady_state`` is then ignored and ``t_end`` is only a
        cap; a run that reaches it with an ablated cell still present
        logs a warning. Tagged ``_ablrm`` in the folder name.
    reuse_existing_run : bool, default False
        Smart restart for re-launched parameter fits. When True and a
        results folder for ``name`` already exists, the previous run's
        ``debug.log`` is classified (via :func:`_classify_existing_run`)
        and acted on instead of the blind "directory already exists ->
        return" cache hit:

        - ``completed`` (log has ``run() finished successfully``): keep
          the archive and return — the caller computes p-values from it.
        - ``stalled`` (the solver hit its dt floor via non-convergence /
          self-intersecting fold / negative-area cell, OR the slow-
          progress / wall-clock guard fired): by default the parameter
          point is treated as genuinely bad, so ``run`` raises
          ``RuntimeError`` — the fit worker catches it and scores
          worst-case WITHOUT re-simulating. Set ``rerun_stalled_runs=True``
          to instead discard the stalled folder and re-run the point from
          scratch (e.g. after a code fix that might no longer stall on it,
          or when you want a fresh attempt rather than an automatic
          worst-case score).
        - ``interrupted`` (crashed for an EXTERNAL reason — out of disk,
          process killed, machine reboot — or the log just ends): resume
          the run's OWN archive from its latest snapshot. If no snapshot
          was ever written (``history.hf5`` missing/empty) the stub
          folder is deleted and the point is re-run from scratch.

        Has no effect unless the folder already exists, and is ignored
        when ``continue_existing_run`` is True (an explicit resume).
    notch_inhibition : bool, default False
        Zero the repressor production term, reproducing the experimental
        Notch/repressor block: every cell differentiates. Used to calibrate
        the simulation time unit (all-HC <-> 48 h).
    l0_ratio : float, default 1.0
        L0 / <perimeter>, where L0 = kappa*beta_D/gamma_R^2 is the physical
        lateral-inhibition length scale and <perimeter> is the mean perimeter
        of the initial array. A plain multiplier on the contact coupling.

        1.0 asserts L0 == the average perimeter, is inherited from Shaya et al.
        2017, and is what every PHASE 1 run uses -- it is an exact IEEE no-op,
        so those runs are bit-identical to the archived ones. Published rates
        instead put the ratio at 10^1-10^5 (see
        lateral_inhibition_parameters.md); exploring that, together with
        measuring every length in units of the mean perimeter, is PHASE 2. A
        non-default value gets its own folder (tag ``_l0r<value>``) and so can
        never be confused with, or reused for, a run at a different ratio.
    division_area : float, default 1.2
        With ``division_rule="area"``, the area a cell must reach to divide.
        Lowering it divides cells sooner and leaves a more disordered tiling.
    division_rule : {"area", "random"}, default "area"
        How the dividing cell is chosen. ``"area"`` divides every cell above
        ``division_area``, so division is perfectly correlated with size and is
        itself an ORDERING mechanism: the largest cell is the one most likely
        to be over-coordinated, and halving it removes that outlier.
        ``"random"`` instead divides one uniformly chosen cell every
        ``division_interval`` time units, independent of geometry, which lets
        over-coordinated cells persist.
    division_interval : float, optional
        Required by ``division_rule="random"``: the mean time between
        divisions, so the division RATE is 1/interval per unit time regardless
        of tissue size or ``dt``.
    division_start : float, optional
        When the first random division fires (default: one interval). Set it to
        5.0 to match when a threshold run starts dividing -- the per-cell
        parameter re-draw period, which is what first pushes a cell over the
        area threshold -- so both rules branch from the same state.
    uniform_delta_level : float, optional
        Seed EVERY cell's ``delta_level`` with this one value instead of a
        random draw. **Only for building the random arrays.** Rejected unless
        ``no_differentiation=True`` AND the run starts from a fresh lattice
        (no ``initial_sheet_name``, no explicit ``delta_levels``) -- note
        ``no_differentiation`` alone is not enough to tell array creation from
        the mechanical fit, which also sets it and which classifies cells by
        their loaded delta. ``_create_one_random_array`` passes 0.0; nothing
        else should set it. For a near-zero random start use
        ``initial_notch_delta_level``.

        Mind the value, not just the flatness: cell type is derived from atoh,
        a Hill function of delta, and the division handler only divides
        ``type == 0``. Any uniform delta above the atoh threshold (~0.38) makes
        every cell type 1 and silently stops array growth altogether.

        Note this does not leak into later runs that START from a created
        array: the full-model path passes ``randomize_notch_delta_levels=True``,
        which forces a fresh seed and discards whatever LI state the loaded
        morphology carried.
    inherit_length_unit : bool, default True
        On a resume or a fork, take the length unit from the run this one
        descends from rather than re-measuring it here. Leave this True: by
        the time a fork is taken the tissue has settled and its mean perimeter
        is ~9% larger than the initial array's, so re-measuring silently
        changes the LI coupling relative to the source run. False is for the
        deliberate case where the new run is meant to define its own unit.
    rerun_stalled_runs : bool, default False
        Only relevant when ``reuse_existing_run`` is True and the existing
        run classifies as ``stalled``. False (the default) keeps the
        historical behaviour: raise ``RuntimeError`` and let the caller
        score the point worst-case without re-running. True instead deletes
        the stalled folder and re-runs the point from scratch, the same way
        an ``interrupted`` run with no snapshot is handled.
    atoh_sensitivity : float, default 0.377
        The delta half-max (``patoh``) of the Atoh1 Hill function
        ``delta^m / (atoh_sensitivity^m + delta^m)``: a cell's ``atoh_level``
        crosses the 0.5 ``differentiation_threshold`` exactly when
        ``delta == atoh_sensitivity``, so this IS the delta threshold that
        splits HC (delta above) from SC (delta below), driving both the cell
        types and the interpolated HC/SC mechanics. Exposed so a fit can set it
        from a per-sheet loaded delta threshold. Only a NON-default value is
        folded into the results-folder hash, so default-atoh runs keep their
        existing folder names / cache.
    randomize_notch_delta_levels : bool, default False
        When True, every LI level (``notch_level``, ``delta_level``,
        ``repressor_level``) is freshly randomised at the start of
        the run — overriding the default "preserve loaded values"
        behaviour. Useful for parameter sweeps that re-use a saved
        geometry (resume OR fork mode) but want a different LI
        initial condition per sweep point. On a fresh sheet (no
        ``initial_sheet_name``) this flag is a no-op: the LI
        columns are randomised either way.
    notch_levels, delta_levels, repressor_levels : str or np.ndarray, optional
        Per-cell lateral-inhibition initial values. Each may be a path to
        a ``.npy`` file or a 1-D array; entry ``i`` holds the value for
        the cell whose ``unique_id == i`` (entry ``i`` == cell ``i`` on a
        fresh sheet). When supplied these take precedence over both the
        preserve-loaded and random-seed initialisation (and over
        ``randomize_notch_delta_levels``); any channel left ``None`` falls
        back to the default behaviour. This is the clean replacement for
        the old pickled-DataFrame ``saved_notch_delta_levels_file``.
    """
    # Sheet Parameters

    if ablation_time is not None and name is None:
        raise ValueError("an ablation_time run resumes a named run (a copy of "
                         "its control); pass name explicitly")
    if name is None:
        # Short, bounded-length, unique folder name. The old long
        # ``periodic_from<initial>_gammaSC-...`` scheme compounded when runs
        # were forked from one another and overran the OS path limit — see
        # _short_run_folder_name. The ablation list is folded into that name's
        # hash, so it is NOT appended again below for the generated case.
        name = _short_run_folder_name(
            initial_sheet_name, gammaSC, gammaHC_ratio, alphaHC_ratio,
            psigma, ablated_cells, atoh_sensitivity, shape_index,
            quasi_static_threshold, line_tension,
            hc_shape_index, sc_shape_index, bending,
            preferred_area=preferred_area_override, stress_shift=stress_shift,
            l0_ratio=l0_ratio,
            # Without this a per-cell-A0 run and a run with NO A0 specified at
            # all hash to the SAME folder (per-cell A0 leaves
            # preferred_area_override None, so nothing else distinguishes
            # them) -- and the mechanics fit runs with reuse_existing_run=True,
            # so it would be handed back the uniform-A0 run's archive.
            preferred_area_per_cell=preferred_area_per_cell,
            # A different stopping rule relaxes to a different state, so it
            # must not share (or be reused as) a max-criterion run's folder.
            steady_state_statistic=steady_state_statistic,
            hill_exponent=hill_exponent, ablation_stop=ablation_stop,
            li_rates=(tau_n, tau_d, beta),
            li_interval=li_interval, max_relaxation_time=max_relaxation_time,
            steady_state_near_ablation=steady_state_near_ablation,
            dimensionless_stress=dimensionless_stress,
        )
    elif (ablated_cells is not None and len(ablated_cells) > 0
          and ablation_time is None):
        # Caller supplied an explicit ``name`` AND an ablation list: keep the
        # historical behaviour of marking the ablation variant by suffix. Not
        # with ablation_time, whose folder is the copy of a control it resumes
        # and is named by the caller alone.
        name += "ablated"
        for cell in ablated_cells:
            name += "_%d" % cell

    if continue_existing_run:
        # The archive we're resuming from is the SAME path as the
        # output we'll keep writing — both live at
        # ``results/<name>/<name>.hf5``. ``name`` is therefore NOT
        # renamed here (the old "+= 'part2'" branch created a
        # parallel archive, which is exactly what the user wants to
        # get rid of).
        initial_sheet_name = name
    elif initial_sheet_name is None:
        initial_sheet_name = ""

    max_bond_length = 0.2
    min_bond_length = 0.05

    # In case initial_sheet_name == "", creating a new sheet with the following parameters
    nx = 20
    ny = 20
    distx = 1
    disty = 1

    # Model version select
    random_sensitivity = False
    aging_sensitivity = False
    contact_dependent_differentiation = True
    # notch_inhibition is a run() arg now: True ZEROES repressor production
    # (lateral_inhibition_model: `repressor_production = 0 if self.inhibition`),
    # so repressor decays away, decreasing_hill(0) drives Delta to its maximum
    # and every cell turns HC. That is the Notch-inhibition experiment, and the
    # time to reach all-HC is what calibrates simulation time against the
    # measured 48 h.
    # ``stress_dependent`` now comes from the call argument (default False
    # keeps the historical behaviour). It must be True for ``psigma`` /
    # ``mechanosensitivity`` to have any effect — see the guard below where
    # ``mechanosensitivity`` is forced to 0 when stress dependence is off.
    intercalations = True
    delaminations = True
    if ablated_cells is None:
        ablated_cells = []
    # A flat delta is ONLY meaningful while BUILDING a random array: a fresh
    # lattice, nothing differentiating, no delta worth preserving. Every other
    # run is wrong in one of two ways, and the guard covers both because
    # ``no_differentiation`` alone does NOT separate them -- the mechanics fit
    # also passes no_differentiation=True.
    #
    #  * differentiation ON  -> a uniform delta is a symmetry lateral inhibition
    #    has nothing to break, so no salt-and-pepper pattern can form.
    #  * a sheet is LOADED (initial_sheet_name) or delta is supplied explicitly
    #    (delta_levels) -> the caller wants THAT delta. The mechanics fit in
    #    particular classifies cells by their loaded delta to set the per-type
    #    mechanics, so flattening it would make every cell one type and the fit
    #    meaningless. uniform_delta_level is applied LAST and would silently
    #    override both.
    if uniform_delta_level is not None:
        if not no_differentiation:
            raise ValueError(
                "uniform_delta_level is for building random arrays only (it "
                "needs no_differentiation=True). A uniform delta leaves lateral "
                "inhibition no asymmetry to amplify, so no pattern can form; "
                "pass initial_notch_delta_level for a near-zero random seed.")
        # Truthiness, not ``is not None``: by this point run() has normalised a
        # missing initial_sheet_name to "" (see above), which IS the fresh
        # lattice case -- testing for None rejected array creation itself.
        if initial_sheet_name or delta_levels is not None:
            raise ValueError(
                "uniform_delta_level is for building random arrays only, which "
                "start from a FRESH lattice. This run loads %s and would have "
                "its per-cell delta flattened -- and a run that classifies "
                "cells by delta (the mechanical fit does) would then see a "
                "single cell type."
                % ("delta_levels" if delta_levels is not None
                   else "initial_sheet_name=%r" % (initial_sheet_name,)))
    # Per-cell A0 and the two ways of setting ONE A0 for the whole tissue are
    # mutually exclusive, and silently letting one win would be the worst
    # outcome: ``random_forces`` re-draws prefered_area per cell every
    # wait_time units (so the per-cell A0 would survive ~5 time units and then
    # be replaced), and an explicit override says the caller wants a specific
    # uniform value.
    if preferred_area_per_cell:
        if random_forces:
            raise ValueError(
                "preferred_area_per_cell is incompatible with random_forces: "
                "set_random_parameters re-draws prefered_area for every cell "
                "every few time units, which would overwrite the initial-area "
                "A0 mid-run.")
        if preferred_area_override is not None:
            raise ValueError(
                "pass preferred_area_per_cell OR preferred_area_override, not "
                "both: the first sets A0 to each cell's initial area, the "
                "second sets one A0 for the whole tissue (%r)."
                % (preferred_area_override,))
    if steady_state_statistic not in ("max", "median"):
        # Checked here, not only in the solver, so a typo fails before a
        # results folder is created under a name built from it.
        raise ValueError("steady_state_statistic must be 'max' or 'median', "
                         "not %r" % (steady_state_statistic,))
    if ablation_stop not in ("steady", "removed"):
        raise ValueError("ablation_stop must be 'steady' or 'removed', not %r"
                         % (ablation_stop,))
    if int(hill_exponent) != hill_exponent or hill_exponent < 1:
        raise ValueError("hill_exponent must be a positive integer, not %r"
                         % (hill_exponent,))
    hill_exponent = int(hill_exponent)
    # The removal stop REPLACES the steady-state stop for an ablation run:
    # the two would otherwise race, and whichever fired first would decide
    # what "after ablation" means. Turned off here, before parameters.txt is
    # written, so the record says what the run actually did -- and so a
    # completed run is reused as it stands (see the reuse branch below).
    if ablated_cells and ablation_stop == "removed":
        end_on_steady_state = False
    quasi_static = True
    if li_interval is not None:
        li_interval = float(li_interval)
        if not li_interval > 0:
            raise ValueError("li_interval must be positive, not %r" % (li_interval,))
        if no_differentiation or only_differentiation:
            raise ValueError("li_interval couples mechanics and lateral "
                             "inhibition; it needs both to run")
        if ablated_cells and ablation_time is None:
            raise ValueError(
                "an ablation in a time-scale-separated run needs "
                "ablation_time, the signalling time at which the cells are "
                "removed (instantly on that clock: the cycle waits for the "
                "removal). Without it the ablation would be a mechanical-time "
                "event the signalling clock has no place for.")
        # Recorded as False so parameters.txt says what the run did: it goes
        # to t_end, and the solver's quasi-static trigger is replaced by the
        # relaxation before every cycle.
        end_on_steady_state = False
        quasi_static = False
    elif max_relaxation_time is not None:
        raise ValueError("max_relaxation_time only applies with li_interval")
    if ablation_time is not None:
        if li_interval is None:
            raise ValueError("ablation_time only applies with li_interval")
        if not ablated_cells:
            raise ValueError("ablation_time needs ablated_cells: the persistent "
                             "face ids of the cells to remove (not labels)")
        if ablation_stop != "steady":
            # The time-scale-separated ablation always waits for the removal;
            # ablation_stop describes the mechanical-time stop, which does not
            # apply, and a value other than the default would say otherwise.
            raise ValueError("ablation_stop does not apply with ablation_time")
        ablation_time = float(ablation_time)
        if ablated_cells and any(int(c) != c for c in ablated_cells):
            raise ValueError("ablated_cells must be integer face ids")
    # quasi_static_threshold is now a run() parameter (default
    # _DEFAULT_QUASI_STATIC_THRESHOLD) so the mechanics fit can relax base and
    # ablation runs to different cutoffs; it is folded into the folder hash above.

    # Model Parameters
    # General parameters
    movie_frames = 100

    # 2D vertex related parameters. The perimeter energy uses
    # ContractilityPerimeterElasticity (1/2*contractility*(P - prefered_perimeter)**2)
    # instead of plain FaceContractility; with shape_index=0 (P0=0) the two are
    # identical, and shape_index>0 adds a target perimeter (the roundness knob).
    effectors = [ContractilityPerimeterElasticity, FaceAreaElasticity]
    tension = {('HC', 'HC'): 0.05,
               ('HC', 'SC'): 0.05,
               ('SC', 'SC'): 0.05
               }
    # Optional edge LINE TENSION. Off by default (the historical behaviour: the
    # tension dict above is passed to the model but the LineTension effector is
    # NOT active, so it has no effect). When a caller sets ``line_tension`` we add
    # the effector and use that value for every cell-type pair — a small line
    # tension penalises jagged, high-curvature bonds and smooths the boundaries.
    if line_tension is not None:
        effectors = effectors + [LineTension]
        tension = {k: float(line_tension) for k in tension}
    # Uniform boundary BENDING (curvature) stiffness. Penalises kinked bonds
    # WITHOUT shortening the perimeter, so unlike line tension it does not fight
    # the elongation needed to reach the experimental roundness.
    if bending is not None:
        effectors = effectors + [BoundaryBending]
    # Preferred cell area = area of a circle whose radius is HALF the lattice
    # unit (distx = disty = 1, so radius 0.5): pi * 0.5**2 = pi/4 ~ 0.785, close
    # to the mean cell area of a generated array (~0.76). Do not "simplify" this
    # to 1/(4*pi): that is ~10x too small, and every cell then shrinks hard
    # enough to make the tiling jagged and set off the sharp-corner collapse.
    preferred_area = {'HC': np.pi / 4,
                      'SC': np.pi / 4}
    contractility = {'HC': gammaSC * gammaHC_ratio,
                     'SC': gammaSC}

    repulsion = {'HC': 0.001,
                 'SC': 0.}
    repulsion_distance = {'HC': 2.0,
                          'SC': 0.}
    repulsion_exponent = 7.
    elasticity = {'HC': alphaHC_ratio,
                  'SC': 1.}

    # Topological events related parameters. ``division_area`` is the area a
    # cell must reach to divide; it is a run() parameter (default 1.2, what
    # every array so far was built with) because lowering it divides cells
    # sooner and leaves a more disordered tiling.
    intercalation_length = 0.04
    # Interior-angle threshold (radians) for collapsing an incipient fold: a
    # face pinched by two non-adjacent vertices drifting together has a small
    # angle at their shared vertex long before any edge is short enough for
    # intercalation. None (the default) lets ``simulate`` derive it from the
    # sheet's length scales (the head angle at which a corner's two neighbours,
    # on max_bond_length-long edges, sit max(min_bond_length,
    # intercalation_length) apart — ~0.25 rad / ~14 deg here — see
    # ``VirtualSheet.default_sharp_angle_threshold``); the ``sharp_angle_threshold``
    # run() parameter (default 0.1 rad = 5.73 deg) overrides it — LOWER it to stop
    # the collapse machinery from thrashing on stable near-threshold corners that
    # reform every step (the dominant cost in stalled stiff/fluid runs).
    delamination_area = 0.1
    delamination_rate = 1.1
    viscosity = 1

    # Lateral Inhibition parameters
    differentiation_threshold = 0.5
    # ONE exponent for every Hill function (SI: l = 5); phase 1 used 3. Kept as
    # the two locals the model takes, which parameters.txt records -- and the
    # folder guard below reads ``l`` back from an old run's record.
    l = hill_exponent  # decreasing Hill exponent
    m = hill_exponent  # increasing Hill exponent
    betaN = 1  # maximum production rate Notch for classical model
    betaD = 1  # maximum production rate Delta for classical model
    notch_repressor_degradation_ratio = float(tau_n)  # tau_N: notch / repressor degradation rate
    # repressor_sensitivity (PR) is a run() arg now (default 0.45): how much Delta
    # production is sensitive to repressor level (sens^l / (sens^l + repressor^l)).
    # atoh_sensitivity (patoh) is the DELTA half-max of the Atoh1 Hill function
    # (delta^m / (atoh_sensitivity^m + delta^m)): a cell's atoh_level crosses the
    # 0.5 differentiation_threshold exactly when delta == atoh_sensitivity, so it
    # IS the delta threshold separating HC (delta above) from SC (delta below).
    # It's a run() parameter now (default 0.377) so the fit can drive it from the
    # per-sheet loaded delta threshold. See the signature.
    atoh_by_repressor = False  # if True, Atoh1 production will be set by repressor level instead of delta (sensitivity^l / (sensitivity^l + repressor^l)
    # notch_sensitivity (PS) is a run() arg now (default 0.2): how much Repressor
    # production is sensitive to signaling level (sig^m / (sens^m + sig^m)).
    delta_repressor_degradation_ratio = float(tau_d)  # tau_D: delta / repressor degradation rate
    notch_delta_production_ratio = float(beta)  # beta~: notch / delta production rate
    sensitivity_aging_rate = 10  # Notch sensitivity change rate (for aging sensitivity version)
    mechanosensitivity = psigma  # Sensitivity to mechanical stress (for stress dependent version)
    stress_effectors = [ContractilityPerimeterElasticity]  # effectors to calculate stress (for stress dependent version)
    li_steady_state_threshold=0.001

    if not stress_dependent:
        mechanosensitivity = 0

    results_dir = os.path.join(RESULTS_DIR, name)
    # A folder made at a DIFFERENT Hill exponent is a different model. Most
    # names now carry the exponent, but several drivers build names by hand
    # (strict_steady_state, ablate_single_hc, the psigma repeats ...), and for
    # those an l=3 archive and an l=5 request share a name. Reusing, resuming
    # or merely returning that folder would hand back the wrong model without
    # a word, so refuse here, where every path through run() passes. The
    # record is the ``l`` local every run since parameters.txt existed has
    # dumped; no record (or no folder) means nothing to compare.
    if os.path.isdir(results_dir):
        # The LI rates get the same treatment: every run records the three
        # locals, so an archive at the phase-1 rates is told apart from one at
        # the SI rates however its folder was named.
        for _local, _wanted in (
                ("notch_repressor_degradation_ratio", notch_repressor_degradation_ratio),
                ("delta_repressor_degradation_ratio", delta_repressor_degradation_ratio),
                ("notch_delta_production_ratio", notch_delta_production_ratio)):
            _rec = _recorded_parameter(results_dir, _local)
            if _rec is not None and abs(float(_rec) - _wanted) > 1e-12:
                raise ValueError(
                    "%s was made with %s=%r, but this run asks for %r; runs at "
                    "different lateral-inhibition rates are different models "
                    "and must not be reused, resumed or returned in each "
                    "other's place. Pass tau_n/tau_d/beta matching that run, "
                    "or give this one another name."
                    % (results_dir, _local, _rec, _wanted))
        # Time-scale separation likewise: hand-built names need not carry it,
        # and a run made with the other coupling (or another interval) is a
        # different model. A record WITHOUT the key predates the option, so it
        # was made with the historical coupling.
        if os.path.isfile(os.path.join(results_dir, "parameters.txt")):
            _rec_li = _recorded_parameter(results_dir, "li_interval")
            if (_rec_li is None) != (li_interval is None) or (
                    _rec_li is not None
                    and abs(float(_rec_li) - li_interval) > 1e-12):
                raise ValueError(
                    "%s was made with li_interval=%r, but this run asks for "
                    "%r; the coupling of mechanics and lateral inhibition "
                    "differs, so the two runs are different models and must "
                    "not be reused, resumed or returned in each other's place."
                    % (results_dir, _rec_li, li_interval))
            # The gate's stress unit likewise; a record without the key
            # predates the option, so it used the phase-1 unit.
            _rec_sd = _recorded_parameter(results_dir, "dimensionless_stress")
            if bool(_rec_sd) != bool(dimensionless_stress):
                raise ValueError(
                    "%s was made with dimensionless_stress=%r, but this run "
                    "asks for %r; the mechanosensitive gate reads its stress "
                    "in a different unit, so the two runs are different models "
                    "and must not be reused, resumed or returned in each "
                    "other's place." % (results_dir, bool(_rec_sd),
                                        bool(dimensionless_stress)))
        _recorded_l = _recorded_parameter(results_dir, "l")
        if _recorded_l is not None and int(_recorded_l) != hill_exponent:
            raise ValueError(
                "%s was made with Hill exponent %d, but this run asks for %d; "
                "a run at a different exponent is a different model and must "
                "not be reused, resumed or returned in its place. Pass "
                "hill_exponent=%d to work with that run, or give this one "
                "another name." % (results_dir, int(_recorded_l), hill_exponent,
                                   int(_recorded_l)))
    if continue_existing_run:
        if not os.path.exists(results_dir):
            print("Directory %s doesn't exist. Unable to continue from existing run." % results_dir)
            return name
    elif os.path.exists(results_dir):
        if not reuse_existing_run:
            print("Directory %s already exists" % results_dir)
            return name
        # Smart restart: classify the existing run from its log and act
        # (see the ``reuse_existing_run`` docstring for the three cases).
        status = _classify_existing_run(results_dir)
        latest = _latest_archive_time(results_dir)
        print("Reusing existing run %s: status=%s, latest archive t=%s"
              % (results_dir, status, latest))
        if status == "completed":
            # "Completed" only means the process exited cleanly. A run that ran
            # out of ``t_end`` WITHOUT settling is not finished in the sense
            # that matters — and psigma>0 runs hit that far more often, because
            # gating delta production slows the approach to steady state. Such a
            # run is EXTENDED in place from its last frame: ``t_end`` is
            # CUMULATIVE on a resume, so only the missing span is simulated.
            # A run that did reach steady state is left alone whatever t_end is.
            # A time-scale-separated run has no steady state to reach: it is
            # finished when it reaches t_end, and one asked for a LATER t_end
            # is extended from its last (relaxed) frame -- the sidecar resumes
            # it with that frame's lateral-inhibition step, so the extension
            # continues the same trajectory.
            if li_interval is not None:
                if latest is None or float(t_end) <= float(latest) + 0.5 * li_interval:
                    return name
            elif (not end_on_steady_state or latest is None
                    or _reached_steady_state(results_dir)
                    or float(t_end) <= float(latest) + float(dt)):
                return name
            print("Existing run %s completed at t=%s %s; extending to t_end=%s."
                  % (results_dir, latest,
                     "short of the requested end" if li_interval is not None
                     else "WITHOUT reaching steady state", t_end))
            continue_existing_run = True
            initial_sheet_name = name
            continue_from_time = latest
            if li_interval is not None:
                # extend from a frame whose continuation is the original one
                _resumable = _latest_resumable_time(results_dir)
                if _resumable is not None:
                    continue_from_time = _resumable
        elif status == "stalled" and not rerun_stalled_runs:
            raise RuntimeError(
                "Existing run %s previously stalled (dt floor / fold / "
                "negative area / non-progress guard); scoring worst-case "
                "instead of re-running." % results_dir)
        elif status == "stalled":
            # rerun_stalled_runs=True: a stalled sheet is degenerate, so
            # resuming it (like an "interrupted" run) would only
            # re-degenerate — discard it and re-run from scratch instead.
            print("Existing run %s previously stalled; rerun_stalled_runs=True, "
                  "re-running from scratch." % results_dir)
            shutil.rmtree(results_dir)
            os.mkdir(results_dir)
        # status == "interrupted": resume the run's OWN archive from its
        # latest snapshot. With nothing to resume from, start over.
        else:
            # A time-scale-separated run resumes only where its continuation
            # is the ORIGINAL trajectory, so the finished run stays
            # reproducible from its seed alone: the latest frame that has its
            # resume state, else from scratch. (A process killed between the
            # archive's append and the sidecar's leaves a last frame with no
            # state, whose fresh-stream continuation no seed reproduces.)
            if li_interval is not None and latest is not None:
                resumable = _latest_resumable_time(results_dir)
                if resumable is None or resumable < latest - 1e-9:
                    print("Latest frame of %s (t=%s) has no resume state; "
                          "resuming from t=%s instead." % (results_dir, latest,
                                                           resumable))
                latest = resumable
            if latest is None:
                print("No usable snapshot in %s; re-running from scratch." % results_dir)
                shutil.rmtree(results_dir)
                os.mkdir(results_dir)
            else:
                continue_existing_run = True
                initial_sheet_name = name
                continue_from_time = latest
    else:
        os.mkdir(results_dir)

    # Ablating on a RESUME. With the resume state restored, the event queue is
    # replayed from the sidecar and a behaviour it does not mention is DROPPED
    # (it is a one-shot that already fired -- see resume_state.restore_manager).
    # That is right when this resume CONTINUES an ablation run: its ablations
    # fired long ago and must not fire again on cells that may since have been
    # removed and their labels reused. It is wrong when the resume ADDS an
    # ablation the original run never had: the request would silently do
    # nothing. Tell the two apart by the original run's own record, and refuse
    # the second -- loudly, because a run that quietly skips the ablation it
    # was asked for produces a plausible, wrong archive.
    # (An ablation_time run is the exception: its ablation is done by the solver
    # at that time, not through the restored event queue, so adding it to a
    # resume is exactly what it is for -- the resume from a COPY of a control
    # that continues the control's own trajectory up to the ablation.)
    if (continue_existing_run and ablated_cells and restore_resume_state
            and ablation_time is None):
        original = _recorded_parameter(results_dir, "ablated_cells")
        if not original:
            raise ValueError(
                "cannot ADD an ablation (%s) while resuming %s: the original "
                "run had none, and with restore_resume_state=True the restored "
                "event queue would not carry it, so it would never fire. Fork "
                "instead -- initial_sheet_name=<this run> with "
                "continue_from_time=<t> (or None for its last frame), which "
                "is what the mechanical fit does and keeps the source archive "
                "intact -- or pass restore_resume_state=False."
                % (list(ablated_cells), name))

    #  Saving model  parameters
    params_file = os.path.join(results_dir, "parameters.txt")
    if continue_existing_run and os.path.exists(params_file):
        # The original run already wrote ``<name>_parameters.txt``.
        # Don't overwrite it (it documents the originating run);
        # write the resume's parameters to a numbered side-file so
        # the archive carries an audit trail of every restart.
        # ``name[-1] = ...`` USED to live here, but strings aren't
        # mutable in Python and that path crashed before it could
        # finish renaming anything.
        n = 1
        while True:
            candidate = os.path.join(
                results_dir,
                "parameters_continue%d.txt" % n,
            )
            if not os.path.exists(candidate):
                params_file = candidate
                break
            n += 1

    # REPRODUCIBILITY BY DEFAULT.
    #
    # A run called without an explicit seed used to leave BOTH generators on
    # OS entropy, so its trajectory could never be recovered -- and of the ten
    # drivers that call run(), only array creation ever passed a seed. Every
    # full-model run, ablation, steady-state check, psigma repeat and mechanics
    # evaluation was therefore unreproducible, silently.
    #
    # Draw one here instead, BEFORE the parameters dump just below, so the
    # value lands in parameters.txt and the run can be replayed exactly with
    # run(..., seed=<that value>).
    #
    # This changes NO distribution. An entropy-derived seed is as independent
    # between runs as the entropy it came from, so sweeps that deliberately
    # want independent repeats (run_psigma_repeats and friends) stay
    # independent -- they just become replayable afterwards. Drawn from a fresh
    # SeedSequence rather than the global stream so it cannot perturb it.
    #
    # ``seed`` is NOT an argument of _short_run_folder_name, so folder names
    # and reuse_existing_run matching are unaffected.
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    variables = locals().copy().items()


    with open(params_file, "w") as f:
        for var_name, var_value in variables:
            # Exclude built-in and special variables (e.g., those starting with '__')
            if not var_name.startswith("__") and not callable(var_value) and not isinstance(var_value, type(os)):
                f.write(f"{var_name}: {repr(var_value)}\n")

    # Seed AFTER the parameters dump, so the seed is recorded in the file, and
    # BEFORE any model is built, so every draw the run makes is covered.
    #
    # TWO GENERATORS HAVE TO BE SEEDED, NOT ONE. Seed both or the run is not
    # reproducible; this was measured, not guessed (see below).
    #
    # 1. The GLOBAL NUMPY RNG carries almost everything: the virtual-vertex
    #    shuffles that pick which long edge is subdivided and which short one
    #    collapses first (virtual_sheet.add/remove_virtual_vertices, the
    #    dominant per-step consumer), the sharp-corner tie-break, the per-cell
    #    prefered_area / contractility / area_elasticity draws that
    #    ``random_forces`` re-runs every wait_time units, the uniform LI
    #    seeding in InnerEarModel, and the division angle. The one exception
    #    was the random-division rule, which built its own ``default_rng()``
    #    from OS entropy; it now derives its seed from this stream
    #    (topological_events).
    #
    # 2. PYTHON'S STDLIB ``random`` decides the ORDER OF EVENTS. tyssue's
    #    EventManager.update does ``random.shuffle(self.next)``
    #    (behaviors/event_manager.py), re-rolling the order of division /
    #    intercalation / delamination / virtual-vertex-update /
    #    parameter-redraw on EVERY step. That is a different generator from
    #    numpy's and ``np.random.seed`` does not touch it, so leaving it
    #    unseeded made the event order come from OS entropy no matter what
    #    seed the caller passed.
    #
    # MEASURED. Two builds of array 0 with this same seed, in one process:
    # unseeded stdlib random -> bit-identical for ~500 steps (while only the
    # virtual-vertex update actually acts, so order cannot matter), then
    # divergence at t~5.2 the moment divisions start and two events compete --
    # same cells, same forces, different edge count. Seeding both -> BIT
    # IDENTICAL over all 604 gradient evaluations. Seeding ``random`` changes
    # no distribution; it only pins which event goes first.
    #
    # WHY IT MATTERS. Without it a random array cannot be rebuilt. The arrays
    # are not a resumable trajectory either -- random_forces keeps drawing
    # throughout -- so there is no frame-0 record that could stand in, the way
    # the LI seed arrays do for a full-model run. An array that is lost, or a
    # division rule whose comparison one wants to repeat, is simply gone.
    #
    # NOTE. Every array built BEFORE this fix (the 468-array pool, the chosen
    # twenty, the division-area sweep) was built with the shuffle loose and is
    # NOT recoverable from its recorded seed.
    if seed is not None:
        np.random.seed(int(seed) % (2 ** 32))
        random.seed(int(seed) % (2 ** 32))

    # Enable debug logging IMMEDIATELY after the parameters dump
    # (so the dump above isn't polluted with the log-handler local)
    # but BEFORE any heavy work — that way every sheet build /
    # simulator / event log line from this run lands in the file.
    # The handler flushes on every record so the file is current
    # even when the process dies mid-step.
    #
    # On a resume we APPEND to the existing log so the original
    # failed-run transcript is preserved alongside the resumed-run
    # one. Otherwise we open ``w`` (default) and start clean.
    debug_log_path = os.path.join(results_dir, "debug.log")
    log_handler = _enable_debug_log(
        debug_log_path, append=bool(continue_existing_run),
    )
    run_log = logging.getLogger("periodic_tests")
    if continue_existing_run:
        run_log.info(
            "Resuming run from time %s into %s",
            continue_from_time, debug_log_path,
        )
    else:
        run_log.info("Debug log started at %s", debug_log_path)

    source_run_name = initial_sheet_name      # bare name, before the join below
    initial_sheet_name = os.path.join(RESULTS_DIR, initial_sheet_name)
    name = os.path.join(RESULTS_DIR, name)
    # A RESUME continues this run's own archive; a FORK starts from a named
    # time in someone else's. Both inherit L0; a fresh run off an initial
    # array (no continue_from_time) measures it, which is the same thing.
    loaded_from_archive = bool(continue_existing_run
                               or continue_from_time is not None)
    # A fork that names NO time loads the source's LAST frame. That source is
    # either an initial array (an extract: it records no L0, because nothing was
    # ever run on it) or a previous RUN, which does. The first must measure --
    # that frame IS the initial array -- and the second must inherit: the
    # mechanical fit's ablation run is exactly this case, forking the base
    # run's relaxed steady state, and re-measuring there gives a different
    # unit from the run it is compared against. So the decision is made by
    # whether the source has an L0 to give, not by whether a time was named.
    forked_last_frame = bool(
        not loaded_from_archive and source_run_name
        and os.path.isfile(os.path.join(initial_sheet_name, "history.hf5")))
    try:
        # Load or initialize sheet
        if continue_existing_run:
            # Resume: load the sheet from the existing archive at
            # the chosen time (defaulting to the last recorded
            # snapshot when ``continue_from_time`` is None).
            # ``force_periodic_box`` recovers legacy archives that
            # didn't stash their periodicity (the model is always a
            # periodic nx*distx by ny*disty box).
            #
            # Pin the time to an ACTUAL stamp first: the loader snaps to the
            # nearest frame, and the solver clock, the archive truncation and
            # the resume-state lookup all have to name that same frame rather
            # than whatever round number the caller asked for (see
            # _nearest_archive_time).
            if continue_from_time is None:
                _resume_hist = HistoryHdf5.from_archive(
                    os.path.join(initial_sheet_name, "history.hf5"), eptm_class=VirtualSheet,
                )
                continue_from_time = float(np.max(_resume_hist.time_stamps))
                run_log.info(
                    "continue_from_time defaulted to last snapshot t=%g",
                    continue_from_time,
                )
            else:
                _snapped = _nearest_archive_time(initial_sheet_name,
                                                 continue_from_time)
                if _snapped is not None and _snapped != float(continue_from_time):
                    run_log.info(
                        "continue_from_time %g snapped to the nearest recorded "
                        "snapshot t=%g (the frame the sheet is loaded from)",
                        continue_from_time, _snapped,
                    )
                    continue_from_time = _snapped
            sheet = load_sheet_from_file(
                initial_sheet_name,
                time_point=continue_from_time,
                force_periodic_box=(nx * distx, ny * disty),
            )
        elif os.path.isfile(os.path.join(initial_sheet_name, "history.hf5")):
            # Fork mode (when continue_from_time is set) OR the old
            # "load the last snapshot from the source archive"
            # behaviour (when it's None). Either way the source
            # archive is read-only here — the new simulation will
            # write into ``results/<name>/<name>.hf5`` (a different
            # path) starting at t=0. ``simulate(continue_from_time=
            # None)`` already does the right thing for that.
            sheet = load_sheet_from_file(
                initial_sheet_name, time_point=continue_from_time,
                force_periodic_box=(nx * distx, ny * disty),
            )
            if continue_from_time is not None:
                run_log.info(
                    "Forking new run from snapshot t=%g of %s",
                    continue_from_time, initial_sheet_name,
                )
        else:
            if continue_from_time is not None:
                # ``continue_from_time`` only makes sense when there
                # IS a source archive to read from. Surface the
                # disagreement loudly rather than silently making a
                # fresh sheet that has nothing to do with the
                # caller's intent.
                run_log.warning(
                    "continue_from_time=%g specified but no source "
                    "archive at %s.hf5; falling back to a fresh sheet.",
                    continue_from_time, initial_sheet_name,
                )
            sheet = initialize_sheet(nx, ny, distx, disty, max_bond_length, min_bond_length)
        assert (sheet.edge_df["opposite"] < 0).sum() == 0

        # NOTE: the LI levels (notch / delta / repressor) now travel
        # with the HDF5 history. The old pickle side-channel
        # ``<name>_notch_delta_levels.pkl`` is gone — when ``sheet``
        # was loaded from an archive its LI columns are already
        # populated and InnerEarModel preserves them; on a fresh
        # sheet they're randomly seeded by ``initialize_notch_delta``.

        # Initialize model
        # A RESUME must never re-seed notch/delta/repressor: the archive's
        # evolved LI state is the whole point of resuming, and force_random
        # would overwrite it (mid-run HC/SC flip). run() may switch to a
        # resume internally via reuse_existing_run, so clamp it HERE rather
        # than trusting the caller's flag.
        if continue_existing_run:
            randomize_notch_delta_levels = False
        # ... and for the same reason a RESUME must keep the archive's PER-CELL
        # mechanical state. ``InnerEarModel.__init__`` calls
        # ``update_specs(..., reset=True)``, which resets every spec-backed
        # column to its uniform by-type default, and the per-cell values it
        # wipes are state, not parameters:
        #
        #  * ``random_forces`` re-draws prefered_area / prefered_vol /
        #    contractility / area_elasticity per cell every wait_time units.
        #    Those draws cannot be rebuilt from the parameters; without them the
        #    resumed tissue relaxes toward ONE target area, no cell reaches
        #    ``division_area`` again and the run FREEZES — a 25->30 resume of
        #    random_periodic_array99 produced 533 faces at every frame and 4
        #    topology changes, against ~33 per 5 time units before it.
        #  * with differentiation on, the same columns (plus ``type`` and the
        #    edge ``line_tension``) are interpolated per cell in atoh by
        #    ``update_cell_type_parameters``. That runs at the first LI step —
        #    but the solver evaluates the FORCES first, so step 1 of the resume
        #    used by-type defaults where the original run used the pattern's
        #    values. Measured: a full-model resume diverged at its very first
        #    frame, with the topology still identical.
        #
        # So restore every column the model DERIVES per cell (``face_params`` /
        # ``edge_params`` keys, ``type``, ``is_alive``) and nothing else: a
        # resume that changes a real parameter still takes effect, because
        # ``update_cell_type_parameters`` overwrites these from atoh at the
        # first LI step anyway.
        # L0 must come from the run this one descends from, not from the frame
        # it starts at. Both a resume and a fork load someone's archive, so
        # both inherit; a genuinely fresh sheet measures its own.
        # ``inherit_length_unit=False`` re-measures the unit on the frame this
        # run starts from instead. Only do that deliberately: on a settled sheet
        # the mean perimeter is ~9% larger than the initial array's, so the run
        # would silently use a different unit from its own source.
        inherited_L0 = None
        if loaded_from_archive and inherit_length_unit:
            inherited_L0 = _recorded_L0(source_run_name)
            if inherited_L0 is None:
                run_log.warning("could not resolve the length unit through %s;"
                                " this frame's own mean perimeter will be used,"
                                " which on a settled sheet is ~9%% too large",
                                source_run_name)
            else:
                run_log.info("length unit inherited through %s: %.6g",
                             source_run_name, inherited_L0)
        elif loaded_from_archive:
            run_log.info("inherit_length_unit=False: re-measuring the length"
                         " unit on this frame rather than inheriting it")
        elif forked_last_frame and inherit_length_unit:
            inherited_L0 = _recorded_L0(source_run_name)
            if inherited_L0 is None:
                run_log.info("length unit MEASURED on this frame: %s records "
                             "none, so it is the initial array",
                             source_run_name)
            else:
                run_log.info("length unit inherited through %s: %r",
                             source_run_name, inherited_L0)

        resumed_state = None
        if continue_existing_run:
            resumed_state = {el: df.copy() for el, df in sheet.datasets.items()}
        inner = InnerEarModel(sheet, tension=tension, repulsion=repulsion, repulsion_distance=repulsion_distance,
                              repulsion_exp=repulsion_exponent, preferred_area=preferred_area,
                              preferred_area_override=preferred_area_override, contractility=contractility,
                              elasticity=elasticity, shape_index=shape_index,
                              hc_shape_index=hc_shape_index, sc_shape_index=sc_shape_index,
                              bending=(0.0 if bending is None else bending),
                              differentiation_threshold=differentiation_threshold,
                              random_sensitivity=random_sensitivity,
                              l=l, m=m, betaN=betaN, betaD=betaD, inhibition=notch_inhibition,
                              notch_repressor_degradation_ratio=notch_repressor_degradation_ratio,
                              repressor_sensitivity=repressor_sensitivity, atoh_sensitivity=atoh_sensitivity,
                              delta_repressor_degradation_ratio=delta_repressor_degradation_ratio,
                              notch_delta_production_ratio=notch_delta_production_ratio,
                              stress_effectors=stress_effectors, mechanosensitivity=mechanosensitivity,
                              stress_shift=stress_shift,
                              stress_hill_exponent=stress_hill_exponent,
                              notch_sensitivity=notch_sensitivity, atoh_by_repressor=atoh_by_repressor,
                              randomize_notch_delta_levels=randomize_notch_delta_levels,
                              # LI seed arrays initialise the LI state at t=0 ONLY.
                              # A resume continues an existing trajectory whose
                              # notch/delta/repressor levels already live in the
                              # loaded archive — re-seeding them from the initial-
                              # sheet arrays there OVERWRITES the evolved state and
                              # (since the archive's LI can differ from the arrays)
                              # scrambles delta -> atoh -> HC/SC mid-run. So pass
                              # them through only for a FRESH run; on resume force
                              # None to preserve the archive's LI state.
                              notch_levels=(None if continue_existing_run else notch_levels),
                              delta_levels=(None if continue_existing_run else delta_levels),
                              repressor_levels=(None if continue_existing_run else repressor_levels),
                              initial_notch_delta_level=initial_notch_delta_level,
                              length_normalization_factor=inherited_L0,
                              l0_ratio=l0_ratio,
                              random_area_stage=random_area_stage,
                              uniform_delta_level=uniform_delta_level,
                              preferred_area_per_cell=preferred_area_per_cell,
                              dimensionless_stress=dimensionless_stress)
        # record what was used, so anything forked from THIS run inherits it
        _write_L0(name, inner.length_normalization_factor)
        run_log.info("length unit (mean initial perimeter) in use: %.6g",
                     inner.length_normalization_factor)
        run_log.info("l0_ratio = L0/<perimeter> = %.6g  ->  L0 = %.6g",
                     inner.l0_ratio,
                     inner.l0_ratio * inner.length_normalization_factor)
        if resumed_state is not None:
            for element, columns in _restore_derived_columns(inner, resumed_state):
                run_log.info("resume: restored %s %s from the archive",
                             element, ", ".join(columns))
        if preferred_area_per_cell:
            # AFTER the resume restore above, which has just put the archive's
            # prefered_area back (including the zeros that are collapsing a
            # delaminating cell — the call below writes only ``type >= 0``
            # rows, so those survive).
            source, a0 = inner.set_preferred_area_per_cell()
            run_log.info(
                "A0 is per cell, %s: %d cell(s), mean %.6g, min %.6g, "
                "max %.6g, std %.6g",
                ("MEASURED on this frame (it is the initial array)"
                 if source == "measured" else
                 "INHERITED from the loaded frame (the initial array's areas)"),
                a0.size, a0.mean(), a0.min(), a0.max(), a0.std())
        draw_func = inner.get_draw_sheet_method(number_faces=True, number_edges=False, number_vertices=False,
                                                color_by="atoh")
        if not fit_outputs_only:
            fig1, ax1 = draw_func(inner.sheet)
            fig1.savefig(os.path.join(name, "initial.png"))
        # CLEAR IT, then close it. ``plt.close`` only unregisters a figure from
        # pyplot's global manager -- it does not dismantle it. Something else
        # keeps these figures reachable: after one array ``plt.get_fignums()``
        # is 0 while 102 Figures, 102 LineCollections, 13.5k MarkerStyles and
        # 7.3k Line2Ds are still alive, and the count accumulates ACROSS
        # arrays. Each surviving collection holds ~13,456 ``Path`` objects, one
        # per sheet edge, so EVERY SHEET DRAW leaks ~14,000 Paths. An array
        # draws 102 times (100 gif frames plus this still and the finale) and
        # therefore leaks 1,427,796 Paths = 1.32 GB -- measured, and
        # INDEPENDENT of t_end, which is how it was identified.
        #
        # That is what wedged three batch builds, including one where closing
        # the figures (without clearing them) was wrongly believed to have
        # fixed it. After ~12 arrays a worker held 15-16 GB of private commit,
        # six workers committed ~90 GB on a 32 GB box, and the machine spent
        # its time faulting pages off a spinning disk instead of simulating:
        # workers alive at ~0 s CPU per 20 s sample, Modified Page List
        # ~3.2 GB, Pages/sec ~1200, arrays completing at 1/h instead of 16/h.
        # The solver's own stall guards cannot catch it -- they are checked at
        # the top of the step loop, and a process starved by page faults is
        # slow everywhere, including inside the single call it is stuck in.
        #
        # ``clf()`` detaches the axes and every artist on them, so a figure
        # that is still referenced afterwards holds nothing of any size. The
        # same pairing is applied to the finale still below and to every gif
        # frame in history_io.create_gif_safe.
            fig1.clf()
            plt.close(fig1)
        # Pass the archive path so HistoryHdf5 writes each snapshot on the
        # fly; the partial file can be opened in another process while the
        # simulation is still running (useful for diagnosing hangs).
        history_file = os.path.join(name, "history.hf5")
        # Announce the run by its results-folder name on the console (workers'
        # stdout is visible), so a crash mid-fit can be tied to a specific run.
        print("[run] START    %s  (t_end=%g, dt=%g%s)"
              % (os.path.basename(name), t_end, dt,
                 (", resuming from t=%g" % continue_from_time)
                 if continue_existing_run else ""),
              flush=True)
        removal_stop_ids = None
        if ablated_cells and ablation_stop == "removed":
            removal_stop_ids = _ablated_cell_ids(
                inner.sheet, ablated_cells, name, continue_existing_run)
            run_log.info("ablation stop: ends once cells with id %s are removed",
                         removal_stop_ids)
        near_ablation_ids = None
        if steady_state_near_ablation and ablated_cells:
            near_ablation_ids = _ablation_neighbour_ids(inner.sheet, ablated_cells)
            run_log.info("steady state judged on the %d neighbours of the ablated "
                         "cells only", len(near_ablation_ids))
        history = inner.simulate(t_end=t_end, dt=dt, until_steady_state=end_on_steady_state,
                                 stop_when_removed=removal_stop_ids,
                                 steady_state_face_ids=near_ablation_ids,
                                 lateral_inhibition_threshold=li_steady_state_threshold,
                                 only_differentiation=only_differentiation,
                                 random_forces=random_forces, aging_sensitivity=aging_sensitivity,
                                 no_differentiation=no_differentiation,
                                 contact_dependent_differentiation=contact_dependent_differentiation, divisions=divisions,
                                 intercalations=intercalations, delaminations=delaminations, ablated_cells=ablated_cells,
                                 sensitivity_aging_rate=sensitivity_aging_rate,
                                 division_area=division_area, division_rule=division_rule,
                                 division_interval=division_interval,
                                 division_start=division_start,
                                 intercalation_length=intercalation_length,
                                 sharp_angle_threshold=sharp_angle_threshold, verbose_log=verbose_log,
                                 delamination_area=delamination_area, delamination_rate=delamination_rate,
                                 viscosity=viscosity, effectors=effectors, quasi_static=quasi_static,
                                 quasi_static_threshold=quasi_static_threshold, atoh_by_repressor=atoh_by_repressor,
                                 history_file=history_file, save_interval=save_interval,
                                 max_wall_seconds=max_wall_seconds, min_progress_rate=min_progress_rate,
                                 progress_window_seconds=progress_window_seconds,
                                 restore_resume_state=restore_resume_state,
                                 steady_state_statistic=steady_state_statistic,
                                 li_interval=li_interval,
                                 max_relaxation_time=max_relaxation_time,
                                 ablation_time=ablation_time,
                                 continue_from_time=(continue_from_time if continue_existing_run else None))
        # ``inner.save_notch_delta(...)`` USED to write a pickle
        # side-file with the final LI levels for the next run to
        # consume. The HDF5 history now carries the same data on
        # every saved snapshot, so the pickle is redundant. The
        # method itself is kept on InnerEarModel as a stand-alone
        # utility for ad-hoc exports — nothing in the standard
        # run pipeline calls it any more.
        if not fit_outputs_only:
            fig2, ax2 = draw_func(inner.sheet)
            fig2.savefig(os.path.join(name, "finale.png"))
            fig2.clf()               # see the note on fig1 above
            plt.close(fig2)
            inner.save_sheet_labels_to_numpy(inner.sheet, path=os.path.join(name, "labels.npy"))
            inner.save_contact_matrix_to_numpy(inner.sheet, path=os.path.join(name, "contact_matrix.npy"))
        inner.save_face_data_to_df(inner.sheet, path=os.path.join(name, "cell_info.pkl"))
        if not fit_outputs_only:
            gif_func = inner.get_draw_sheet_method(number_faces=False, number_edges=False, number_vertices=False,
                                                   color_by="atoh",
                                                   arrange_sheet=True)
            create_gif_safe(history, os.path.join(name, "movie.gif"), num_frames=movie_frames, draw_func=gif_func)
        run_log.info(_RUN_SUCCESS_MARKER)
        print("[run] FINISHED %s" % os.path.basename(name), flush=True)
        return name
    except BaseException as exc:
        # ``BaseException`` (not ``Exception``) covers Ctrl+C
        # (KeyboardInterrupt) too — the user may stop a stuck run
        # explicitly and still want the partial log to land on disk.
        # ``run_log.exception`` automatically formats the active
        # traceback and writes it through the same handler, so the
        # entire chain is in the file before the raise propagates.
        run_log.exception("%s; traceback follows" % _RUN_CRASH_MARKER)
        print("[run] CRASHED  %s  (%s: %s)"
              % (os.path.basename(name), type(exc).__name__, exc), flush=True)
        raise
    finally:
        # Always flush + detach so that
        #  (a) every record written above is committed to disk, and
        #  (b) a re-run inside the same Python session doesn't keep
        #      writing to the previous run's file.
        _disable_debug_log(log_handler)
    # Return ONLY on the success path. A ``return`` inside the ``finally`` above
    # would silently SWALLOW the exception re-raised in ``except`` (Python
    # gotcha): run() would then hand back its folder name even on a crash, so
    # find_mechanical_parameters' worker never saw the RuntimeError, scored the
    # crashed/degenerate sheet instead of worst-case, and launched the ablation
    # run from a corrupt state. With the return out here, a crash propagates.
    return name

def _create_one_random_array(index, division_area=1.2, name=None,
                             division_rule="area", division_interval=None,
                             division_start=None, t_end=25, seed=None,
                             max_wall_seconds=None, min_progress_rate=None,
                             progress_window_seconds=30.0):
    """Build the random array with the given integer ``index`` (independent
    unit of ``create_random_arrays``). Module-level and picklable for
    ``ProcessPoolExecutor`` — and so a single Azure Batch task can build
    exactly one array.

    ``division_area`` is the area at which a cell divides; 1.2 built every
    array of the production set. ``name`` overrides the folder, which is what
    a variant built at a different ``division_area`` needs so it cannot be
    mistaken for one of them (see :func:`random_array_variant_name`).

    ``max_wall_seconds`` / ``min_progress_rate`` are the solver's stall guards,
    forwarded so a batch build gets the protection every other driver in the
    tree already asks for (ablate_single_hc, ablate_from_strict,
    find_mechanical_parameters). Without them a wedged array pins its worker
    indefinitely: one batch of six sat 4.6 h with no solver step completing and
    had to be killed by hand. Both guards save the history before raising, so a
    stopped array still leaves a usable (truncated) trace rather than nothing,
    and the per-array caller records it as a failure and carries on."""
    print("Running random array %d (%s)"
          % (index, "division_area=%g" % division_area if division_rule == "area"
             else "random division every %g" % division_interval))
    gammaSC = 0.01
    gammaHC_ratio = 10
    alphaHC_ratio = 1
    psigma = 1
    name = run(gammaSC, gammaHC_ratio, alphaHC_ratio, psigma,
               name=name or random_array_name(index),
               division_area=division_area, division_rule=division_rule,
               division_interval=division_interval, division_start=division_start,
               seed=seed,
               max_wall_seconds=max_wall_seconds,
               min_progress_rate=min_progress_rate,
               progress_window_seconds=progress_window_seconds,
               random_forces=True, end_on_steady_state=False, t_end=t_end, dt=0.01, divisions=True,
               no_differentiation=True,
               # Nothing differentiates while an array is being built, so a flat
               # delta is a neutral starting state; the random seed would only
               # be noise that no lateral inhibition ever acts on.
               #
               # ZERO, specifically. Cell type is derived from atoh, which is a
               # Hill function of delta, and the division handler only divides
               # `type == 0`. A flat delta of 0.5 puts atoh at 0.70 -- above the
               # 0.5 differentiation threshold -- so EVERY cell came out type 1
               # and not one division fired in 25 time units, even with 69 cells
               # over the area threshold. delta = 0 gives atoh = 0, so every
               # cell stays an undifferentiated SC and is eligible to divide.
               uniform_delta_level=0.0)
    print("Finished %s" % name)
    return name


def restore_array_run(index, continue_from_time, t_end=None):
    """Resume a ``random_periodic_array{index}`` run from a fold-free time point
    and re-run the tail with the SAME parameters as ``_create_one_random_array``.

    Because the solver now carries the folded-face safety net, the continuation
    will not introduce new self-intersections (cells "growing into each other"),
    so re-extracting the best E17.5 / P0 frames afterwards yields fold-free
    sheets.

    IMPORTANT:
      * This TRUNCATES ``results/random_periodic_array{index}/history.hf5`` at
        ``continue_from_time`` and overwrites everything after it. **Back up the
        archive first** if you want to keep the original (folded) tail.
      * ``continue_from_time`` must be an EXISTING time stamp in the archive
        that is verified fold-free (see the values reported for arrays
        1/2/3/5/7/8).
      * ``restore_resume_state=False``, DELIBERATELY. A resume normally
        continues the original trajectory exactly (from the sidecar beside the
        archive); here that is the one thing we do not want — the point is to
        replace a folded tail with a fresh, fold-free one, and reproducing the
        original continuation would reproduce the fold. The new tail is still
        reproducible, from the seed this run records. Re-run
        ``store_best_time_point_for_random_arrays`` after.
      * ``t_end`` defaults to the archive's current last time (re-run to the
        same end); the cumulative end-time semantics of ``run`` apply.
    """
    name = random_array_name(index)
    if t_end is None:
        hist = HistoryHdf5.from_archive(
            os.path.join(RESULTS_DIR, name, "history.hf5"), eptm_class=VirtualSheet)
        t_end = float(np.max(hist.time_stamps))
    return run(0.01, 10, 1, 1, name=name, initial_sheet_name=name,
               continue_existing_run=True, continue_from_time=continue_from_time,
               restore_resume_state=False,   # a NEW tail is the point; see above
               random_forces=True, end_on_steady_state=False, t_end=t_end, dt=0.01,
               divisions=True, no_differentiation=True)


def random_array_variant_name(index, division_area=None, division_interval=None):
    """Folder name for a random array built under NON-default division rules.

    Kept out of the ``random_periodic_array{index}`` namespace on purpose: the
    production ten are addressed by index all through the pipeline
    (``store_best_time_point_for_random_arrays``, the mechanical fit, the
    tables), and a variant built under different topology rules must not be
    picked up by any of them by accident.

    ``division_interval`` names a RANDOM-rule variant (``_divrand<x>``) and
    takes precedence; ``division_area`` names a threshold variant (``_da<a>``).
    """
    def tag(value):
        return ("%g" % value).replace(".", "p")

    if division_interval is not None:
        return "%s_divrand%s" % (random_array_name(index), tag(division_interval))
    if division_area is None:
        raise ValueError("pass division_area or division_interval")
    return "%s_da%s" % (random_array_name(index), tag(division_area))


#: Base seed for random-array generation. Every array's own seed is derived
#: from this and its index, so the set is reproducible as a whole and each
#: member is reproducible on its own -- rebuild array 7 alone and it is the
#: same array 7, which matters because arrays are built one per Azure Batch
#: task. Pass ``seed=None`` to create_random_arrays to let each run draw (and
#: record) its own independent seed instead; pass a different base for an
#: independent but still index-reproducible set.
DEFAULT_ARRAY_SEED = 20261102


def array_seed(index, base=DEFAULT_ARRAY_SEED):
    """The seed for random array ``index``, or None when ``base`` is None.

    Through SeedSequence rather than ``base + index``: consecutive seeds give
    MT19937 states that are fine in practice but correlated in principle, and
    the arrays are meant to be ten INDEPENDENT samples of the same process.
    """
    if base is None:
        return None
    return int(np.random.SeedSequence([int(base), int(index)])
               .generate_state(1)[0])


def create_random_arrays(n=None, indices=None, n_workers=None,
                         division_area=1.2, names=None,
                         division_rule="area", division_interval=None,
                         division_start=None, t_end=25,
                         seed=DEFAULT_ARRAY_SEED,
                         max_wall_seconds=None, min_progress_rate=None,
                         progress_window_seconds=30.0):
    """Build random arrays by integer index. Pass ``indices`` (e.g. ``[7]`` for
    a single Batch task, or ``range(n)``) or a count ``n`` (shorthand for
    ``range(n)``). The arrays are independent, so they run in parallel across
    ``n_workers`` processes (default ``min(#arrays, cpu_count)``); pass
    ``n_workers=1`` to force serial.

    ``division_area`` (default 1.2), ``division_rule``, ``division_interval``
    and ``division_start`` are passed to every array built here. ``names``,
    when given, is one folder name per index — use
    :func:`random_array_variant_name` for any non-default division rule so the
    result cannot be confused with the production set."""
    if indices is None:
        if n is None:
            raise ValueError("Provide either n or indices")
        indices = range(n)
    indices = list(indices)
    if names is not None:
        names = list(names)
        if len(names) != len(indices):
            raise ValueError("names has %d entries for %d indices"
                             % (len(names), len(indices)))
    args = [{"index": i, "division_area": division_area,
             "name": None if names is None else names[k],
             "division_rule": division_rule,
             "division_interval": division_interval,
             "division_start": division_start,
             "t_end": t_end,
             "seed": array_seed(i, seed),
             "max_wall_seconds": max_wall_seconds,
             "min_progress_rate": min_progress_rate,
             "progress_window_seconds": progress_window_seconds}
            for k, i in enumerate(indices)]
    if n_workers is None:
        n_workers = min(len(indices), os.cpu_count() or 1)
    if n_workers > 1 and len(indices) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            built = list(executor.map(_create_one_random_array_star, args))
    else:
        # **a, not *a: ``args`` holds dicts, and ``*`` unpacks a dict's KEYS,
        # so the serial path used to pass the strings "index",
        # "division_area", ... positionally. It only ever fired for
        # n_workers=1 or a single index -- which is exactly the Azure Batch
        # one-array-per-task case this function documents.
        built = [_create_one_random_array(**a) for a in args]
    return built


def _create_one_random_array_star(args):
    """Unpacking wrapper: ``ProcessPoolExecutor.map``/``submit`` passes one
    argument per task. A dict is passed as keywords, anything else as
    positional arguments."""
    if isinstance(args, dict):
        return _create_one_random_array(**args)
    return _create_one_random_array(*args)


def _initialize_one_differentiated_array(args):
    """Differentiate one initial sheet (independent unit of
    ``initialize_differentiated_arrays``). Module-level + single-argument so
    it is picklable for ``ProcessPoolExecutor``."""
    gammaSC, gammaHC_ratio, alphaHC_ratio, psigma, initial, end_time, dt, continue_existing_run = args
    print("Running on initial sheet:\n%s\nwith initial parameters:\n" % initial,
          "gammaSC=%.2f ,gammaHC_ratio=%.2f ,alphaHC_ratio=%.2f, psigma=%.2f" % (gammaSC, gammaHC_ratio, alphaHC_ratio, psigma))
    name = run(gammaSC, gammaHC_ratio, alphaHC_ratio, psigma, initial_sheet_name=initial,
               continue_existing_run=continue_existing_run, end_on_steady_state=True, t_end=end_time, dt=dt, divisions=False)
    print("Finished running: %s" % name)
    return name




def _psigma_tag(psigma):
    """Folder tag for psigma. 3 decimals when that is EXACT (so the runs
    already computed at 0.015 / 0.030 / 0.045 keep their names and stay
    reusable), otherwise 5 - the K=-0.06 regime needs psigma ~0.002-0.005,
    where 3 decimals would collide."""
    three = "%.3f" % psigma
    return three if abs(float(three) - psigma) < 1e-9 else "%.5f" % psigma


def _run_full_model_one(args):
    """One FULL-model run (lateral-inhibition differentiation + quasi-static
    mechanics, coupled) started from the array's UNDIFFERENTIATED morphology.
    Module-level + single-argument so it is picklable for ProcessPoolExecutor."""
    (initial, gammaSC, gammaHC_ratio, alphaHC_ratio, hc_shape_index, sc_shape_index,
     atoh_sensitivity, notch_sensitivity, repressor_sensitivity, bending,
     line_tension, quasi_static_threshold, t_end, dt, initial_notch_delta_level,
     psigma, preferred_area, save_interval, stress_shift,
     stress_hill_exponent, reuse_existing_run, continue_existing_run,
     name_prefix, l0_ratio) = args
    # psigma (mechanosensitivity) gates delta production by mechanical stress and
    # only matters with stress_dependent=True. psigma=0 -> identical to the
    # no-stress baseline, so it KEEPS the plain ``fullmodel_<array>`` folder name
    # (and reuses the baseline run); psigma>0 gets its own ``_ps<psigma>`` folder.
    stress_dependent = float(psigma) != 0.0
    # %.3f, not %.2f: psigma values differing in the third decimal (0.035 vs
    # 0.045) would otherwise collapse onto the SAME folder. K is in the name
    # too, since it changes the gate as much as psigma does.
    _mtag = "" if stress_hill_exponent is None else "_m%d" % stress_hill_exponent
    # name_prefix exists because the psigma=0 folder name carries NO mechanics,
    # so a run with different mechanics would silently overwrite (or, worse, be
    # reused as) an earlier one. The v2 fit changed the model - contractility
    # instead of perimeter elasticity, no bending, a new A0 - so it must not
    # share "fullmodel_<array>" with the pre-v2 runs already on disk.
    # This name is built by hand rather than by _short_run_folder_name, so the
    # L0/<perimeter> ratio has to be tagged here too -- without it, runs at
    # different l0_ratio would collide and reuse_existing_run would hand back a
    # run made at the wrong coupling. 1.0 keeps the historical names.
    _l0tag = "" if abs(float(l0_ratio) - 1.0) < 1e-9 else "_l0r%.4g" % l0_ratio
    # NOT tagged with the Hill exponent: ~45 readers rebuild these names by
    # hand, and a tag here alone would silently point them at the wrong runs.
    # The archived fullmodel_* runs are l=3, so an l=5 run under the same
    # prefix is REFUSED by run()'s exponent guard -- give new runs a new
    # name_prefix (the readers take it as run_prefix).
    name = ("%s_ps%s_ks%.3f%s%s_%s"
            % (name_prefix, _psigma_tag(psigma), stress_shift, _mtag, _l0tag, initial)
            if stress_dependent else "%s%s_%s" % (name_prefix, _l0tag, initial))
    print("[full model] %s  (gammaSC=%.4g alphaHC=%.4g hc_p0=%.4g sc_p0=%.4g | "
          "pS=%.4g pR=%.4g atoh=%.6g psigma=%.4g)"
          % (name, gammaSC, alphaHC_ratio, hc_shape_index, sc_shape_index,
             notch_sensitivity, repressor_sensitivity, atoh_sensitivity, psigma), flush=True)
    # no_differentiation=False -> differentiation runs; quasi_static is always on
    # inside run(). shape_index=0 because the per-type hc/sc_shape_index carry the
    # target perimeter.
    return run(gammaSC, gammaHC_ratio, alphaHC_ratio, psigma, initial_sheet_name=initial,
               name=name, no_differentiation=False, stress_dependent=stress_dependent,
               end_on_steady_state=True, t_end=t_end, dt=dt, divisions=False,
               shape_index=0.0, hc_shape_index=hc_shape_index,
               sc_shape_index=sc_shape_index, bending=bending, line_tension=line_tension,
               quasi_static_threshold=quasi_static_threshold,
               preferred_area_override=preferred_area,
               save_interval=save_interval, stress_shift=stress_shift,
               stress_hill_exponent=stress_hill_exponent,
               atoh_sensitivity=atoh_sensitivity, notch_sensitivity=notch_sensitivity,
               repressor_sensitivity=repressor_sensitivity,
               # Fresh run: force an undifferentiated U(0, initial_notch_delta_level)
               # seed (ignore any LI columns the loaded morphology carries). Resume:
               # do NOT re-seed — preserve the archive's evolved LI state.
               randomize_notch_delta_levels=(not continue_existing_run),
               initial_notch_delta_level=initial_notch_delta_level,
               reuse_existing_run=(reuse_existing_run or continue_existing_run),
               continue_existing_run=continue_existing_run,
               l0_ratio=l0_ratio)




# Markers run() writes to ``<results_dir>/debug.log``; a re-launched fit reads
# them back to classify an existing run without re-simulating it (see run()'s
# ``reuse_existing_run``). Kept as module constants so the writer (run()) and
# the reader (_classify_existing_run) can't drift apart.
# ---------------------------------------------------------------------------
# Differentiation-score cache.
#
# compare_full_model_differentiation_to_experiments is EXPENSIVE: for each run
# it rescans every recorded frame to find the best-matching initial frame, then
# traces every final HC backwards to its differentiation time. At save_interval
# 0.1 and t_end 100 that is ~1000 frames x 10 runs per psigma point, and it is
# pure re-derivation - the answer only changes when a RUN changes.
#
# So the score is cached against a fingerprint of the runs it was computed from:
# (name, size, mtime) of each history.hf5. Resuming/extending a run rewrites
# that file (see _rewrite_history_for_resume), so a changed fingerprint is
# exactly the signal to recompute. A point whose runs have all settled is never
# extended again, so it always hits the cache on a re-run with a larger t_end -
# which is the case this exists for. A point still short of steady state gets
# extended, its fingerprint moves, and it is correctly recomputed.
_SCORE_CACHE_FILE = "differentiation_score_cache.json"


def _history_fingerprint(model_names):
    """Stat-only identity of a point's runs. Cheap: no HDF5 or log is opened."""
    out = []
    for name in model_names:
        path = os.path.join(RESULTS_DIR, name, "history.hf5")
        try:
            st = os.stat(path)
            out.append([name, int(st.st_size), round(float(st.st_mtime), 3)])
        except OSError:
            out.append([name, None, None])
    return out


def _score_cache_key(stage, psigma, stress_shift, stress_hill_exponent,
                     type_by, threshold, max_number_of_neighbors,
                     grouping="arrays"):
    """Everything that changes the score but is NOT captured by the fingerprint.

    ``grouping`` is in the key because it changes the SCORE SCALE, not just the
    runs: scoring a point's repeats as independent points shrinks SEM_sim by
    ~sqrt(n_repeats) and inflates every chi^2. A cache written under one
    grouping must never be served to the other -- the fingerprint cannot tell
    them apart, since the set of runs is identical.
    """
    return ("%s|ps=%.5f|ks=%.4f|m=%s|by=%s|thr=%.6f|nb=%d|grp=%s"
            % (stage, float(psigma), float(stress_shift),
               "default" if stress_hill_exponent is None else stress_hill_exponent,
               type_by, float(threshold), int(max_number_of_neighbors),
               grouping))


def _load_score_cache():
    import json
    try:
        with open(os.path.join(RESULTS_DIR, _SCORE_CACHE_FILE)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}          # missing or corrupt -> just recompute everything


def _store_score_cache(cache):
    import json
    path = os.path.join(RESULTS_DIR, _SCORE_CACHE_FILE)
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(cache, fh, indent=1)
        os.replace(tmp, path)      # atomic: a killed sweep can't leave it torn
    except OSError:
        pass                       # caching is an optimisation, never fatal


_RUN_SUCCESS_MARKER = "run() finished successfully"
_RUN_CRASH_MARKER = "run() crashed"
# Substrings that appear in a crashing traceback when the failure is INTRINSIC
# to the dynamics (the parameter point is genuinely bad -> worst-case), as
# opposed to an external interruption (disk full, killed process -> resume):
#   - "dt fell below"      : the solver's dt-floor RuntimeError, raised for
#                            non-convergence, a self-intersecting fold, or a
#                            negative-area cell (solvers.py).
#   - "worst-case scoring" : the slow-progress / wall-clock non-progress guard
#                            RuntimeError (solvers.py).
_STALL_SIGNATURES = ("dt fell below", "worst-case scoring")
# Logged by the solver when the steady-state criterion is met (solvers.py), which
# is how a run that SETTLED is told apart from one that merely ran out of t_end.
_STEADY_STATE_MARKER = "steady state reached at t="


def _classify_existing_run(results_dir):
    """Classify a pre-existing run folder as ``"completed"``, ``"stalled"`` or
    ``"interrupted"`` by reading its ``debug.log`` (see run()'s
    ``reuse_existing_run``). Robust to resume-appended logs: the LAST status
    marker wins, so a run that crashed, was resumed and then finished reads as
    ``"completed"``.

    A missing/unreadable log, or one that ends with neither a success nor a
    recognized stall (e.g. the process was killed mid-step), is treated as
    ``"interrupted"`` — the safe default, since the caller falls back to a
    fresh run when there is also no snapshot to resume from."""
    log_path = os.path.join(results_dir, "debug.log")
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return "interrupted"

    last_success = text.rfind(_RUN_SUCCESS_MARKER)
    last_crash = text.rfind(_RUN_CRASH_MARKER)
    if last_success > last_crash:
        # Covers the "no crash at all" case too (last_crash == -1).
        return "completed"
    if last_crash == -1:
        # Neither a success nor a crash marker: the run died without logging an
        # outcome (killed / power loss). Resume-eligible.
        return "interrupted"
    # The most recent outcome is a crash; inspect ITS traceback (everything
    # after the crash marker) for an intrinsic-failure signature.
    tail = text[last_crash:]
    if any(sig in tail for sig in _STALL_SIGNATURES):
        return "stalled"
    return "interrupted"


def _reached_steady_state(results_dir):
    """True when the run's FINAL segment ended by satisfying the steady-state
    criterion rather than simply running out of ``t_end``.

    Only the text after the last crash marker is inspected, so a run that
    settled, was later resumed and then died does not read as settled. A
    missing/unreadable log reads as False — the conservative answer, since the
    caller then extends a run it cannot prove is finished."""
    try:
        with open(os.path.join(results_dir, "debug.log"), "r",
                  encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return False
    # rfind == -1 (no crash) -> text[0:], i.e. the whole log.
    return _STEADY_STATE_MARKER in text[text.rfind(_RUN_CRASH_MARKER) + 1:]


def _latest_archive_time(results_dir):
    """Latest snapshot time in ``<results_dir>/history.hf5``, or ``None`` when
    the archive is missing, empty or unreadable (nothing to resume from)."""
    path = os.path.join(results_dir, "history.hf5")
    if not os.path.isfile(path):
        return None
    try:
        hist = HistoryHdf5.from_archive(path, eptm_class=VirtualSheet)
        stamps = hist.time_stamps
        if len(stamps) == 0:
            return None
        return float(np.max(stamps))
    except Exception:
        return None


def _latest_resumable_time(results_dir):
    """The latest frame of ``<results_dir>/history.hf5`` that has a line in the
    resume sidecar -- the latest frame a resume can continue EXACTLY from --
    or None when no frame has one."""
    import pandas as pd
    import resume_state
    path = os.path.join(results_dir, "history.hf5")
    sidecar = resume_state.sidecar_path(path)
    if not os.path.isfile(path) or not sidecar or not os.path.isfile(sidecar):
        return None
    try:
        stamps = np.unique(pd.read_hdf(path, "face", columns=["time"])["time"].to_numpy())
    except Exception:                                           # noqa: BLE001
        return None
    have = np.array([r["t"] for r in resume_state._iter_records(sidecar)], float)
    for t in stamps[::-1]:
        if have.size and np.min(np.abs(have - t)) <= 1e-9:
            return float(t)
    return None


def _nearest_archive_time(archive_dir, requested):
    """The snapshot time in ``<archive_dir>/history.hf5`` CLOSEST to
    ``requested``, or None when the archive has none.

    A resume has to agree with itself about which frame it starts from.
    ``HistoryHdf5.retrieve`` snaps a requested time to the nearest recorded
    stamp, so the sheet comes from an existing frame -- but the solver clock
    and the archive truncation used the REQUESTED value, which is usually a
    round number and the stamps are not (a step lands just past each save
    boundary, so 0.1-spaced saves sit at 3.51, 3.61, ...). Asking for 3.5 then
    loaded the sheet of frame 3.51, started the clock at 3.50, and dropped
    frame 3.51 as part of the abandoned tail: the continuation ran 0.01 behind
    the original and no frame of it lined up. Snapping the request to the frame
    that will actually be loaded removes all three mismatches at once.
    """
    path = os.path.join(archive_dir, "history.hf5")
    if not os.path.isfile(path):
        return None
    try:
        hist = HistoryHdf5.from_archive(path, eptm_class=VirtualSheet)
        stamps = np.asarray(hist.time_stamps, float)
        if stamps.size == 0:
            return None
        return float(stamps[np.argmin(np.abs(stamps - float(requested)))])
    except Exception:                                          # noqa: BLE001
        return None


def _strip_results_prefix(name):
    """``run`` returns ``<RESULTS_DIR>\\<name>`` on a fresh run but ``<name>`` on
    a cache hit (the directory-already-exists early return). ``load_history_file``
    expects the bare name, so normalize both forms to a prefix-less name. Also
    tolerates a legacy literal ``results`` prefix (e.g. test doubles that return
    ``results/fake``)."""
    norm = os.path.normpath(name)
    for base in (os.path.normpath(RESULTS_DIR), "results"):
        if norm == base:
            return ""
        prefix = base + os.sep
        if norm.startswith(prefix):
            return norm[len(prefix):]
    return name


def _li_levels_kwargs_for_initial_sheet(initial_sheet_name):
    """Resolve the per-cell lateral-inhibition initial-value files that sit
    next to an initial sheet's history archive.

    Looks for ``notch_levels.npy`` / ``delta_levels.npy`` /
    ``repressor_levels.npy`` in ``results/<initial_sheet_name>/`` (the same
    folder as ``history.hf5``). Each array is keyed by ``unique_id`` (entry
    ``i`` -> cell with ``unique_id == i``) and is handed to ``run`` so the
    initial sheet starts from those notch / delta / repressor levels.

    Returns a kwargs dict for ``run``:

    - all three files present  -> the three paths,
    - none present             -> ``{}`` (keep the previous behaviour: use
      whatever LI levels the loaded history carries, else a random seed),
    - some but not all present -> ``FileNotFoundError`` (a partial drop-in
      is almost certainly a mistake, and silently mixing loaded + random
      channels would corrupt the fit's cell-type assignment).
    """
    folder = os.path.join(RESULTS_DIR, initial_sheet_name)
    files = {
        "notch_levels": os.path.join(folder, "notch_levels.npy"),
        "delta_levels": os.path.join(folder, "delta_levels.npy"),
        "repressor_levels": os.path.join(folder, "repressor_levels.npy"),
    }
    present = {kw: path for kw, path in files.items() if os.path.isfile(path)}
    if not present:
        return {}
    if len(present) != len(files):
        missing = [os.path.basename(path)
                   for kw, path in files.items() if kw not in present]
        raise FileNotFoundError(
            f"Incomplete lateral-inhibition initial-value files in {folder}: "
            f"missing {missing}. Provide all of notch_levels.npy, "
            f"delta_levels.npy and repressor_levels.npy, or none."
        )
    return present


def _load_saved_threshold(initial_sheet_name, results_dir=None):
    """Read the per-array cell-type classification threshold written next to a
    model's history archive at ``<RESULTS_DIR>/<initial_sheet_name>/threshold.npy``.

    The threshold is a property of the array, not of a run: it is chosen once
    when the array's differentiation levels are seeded, and every run starting
    from that array classifies cells the same way. Returns the scalar float;
    raises ``FileNotFoundError`` if the file is absent.

    ``results_dir`` defaults to the module-level :data:`RESULTS_DIR`, resolved at
    CALL time (not bound as a default-arg value) so an env override / test
    monkeypatch of ``RESULTS_DIR`` is honoured."""
    if results_dir is None:
        results_dir = RESULTS_DIR
    path = os.path.join(results_dir, initial_sheet_name, "threshold.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "No saved threshold for initial sheet %r at %s. Write one alongside "
            "the array's differentiation levels, or pass the threshold "
            "explicitly instead of asking for the saved one."
            % (initial_sheet_name, path))
    return float(np.load(path))


# The per-term model distributions the worker extracts and the fit's objective
# scores (sum of z**2, z = standardized model-vs-experiment mean discrepancy).
# Kept as one constant so the objective, the pooled comparison, and the JSONL
# trace all agree. The ablation terms are only active when cells are ablated
# (``ablated_cells`` non-empty); roundness is always active.
# v2 (contractility fit): the two absolute roundness terms became ONE HC/SC
# roundness ratio, and the two ablation terms ONE HC/SC ablation ratio. Three
# terms now. extract_model_mechanics still returns the absolute distributions
# for diagnostics; they are just not scored. See _MECHANICS_EXPERIMENTAL_TYPE.
MECHANICS_TERMS = ("roundness_ratio", "ablation_ratio", "shrinkage")
_MECHANICS_ROUNDNESS_TERMS = ("roundness_ratio",)

# History snapshots for a FIT run are recorded every this many units of SIMULATION
# time instead of every solver dt. The objective reads only two frames: the base
# run's LAST (steady-state) frame and the ablation run's FIRST + LAST — all of
# which the solver records unconditionally (the first at entry, the last right
# before the steady-state break), so a coarse interval cannot lose them. Dense
# recording made a single base history ~700 MB and an ablation history ~1.6 GB,
# which filled a 128 GB disk mid-fit; every 10 time units a run was ~15-20 MB.
#
# INFINITE now (2026-11-22): a fit run records its FIRST and LAST frame and
# nothing in between -- exactly the two the solver writes unconditionally (at
# entry, and at whatever ends the run: the steady-state stop, the removal
# stop, t_end, or the frame a stall guard records before raising). Each frame
# is ~5 MB, so this is the floor. The cost: an INTERRUPTED fit run has only
# frame 0 to resume from, so reuse_existing_run effectively re-runs it.
_FIT_SAVE_INTERVAL = float("inf")
_MECHANICS_ABLATION_TERMS = ("ablation_ratio",)
# A degenerate ACTIVE term (no usable model data at a bad parameter point) is
# scored this many sigma so the point gets a large but FINITE penalty — the
# objective is a sum of z**2, so this keeps it comparable instead of NaN/inf.
_WORST_CASE_NSIGMA = 1e3








if __name__ == "__main__":
    # create_random_arrays(10)
    # for stage in ["E17.5", "P0"]:
    #     initialize_differentiated_arrays(0.01,10,1,0, n_workers=5,
    #                                  continue_existing_run=True, end_time=50,dt=0.01, stage=stage)
    # ================= FINAL mechanical fit =================================
    # BENDING replaces line tension. Line tension penalises perimeter LENGTH, so it
    # fought the elongation needed for the experimental roundness (measured: at
    # matched roundness it still left ~10-14 deg bond bend). BoundaryBending
    # penalises CURVATURE only, leaving the perimeter free, which decouples the two.
    # Measured at gammaSC=0.05, p0=1.26 (line tension off):
    #   bending 0    -> HC 0.737 / SC 0.622, bond bend 14.1 deg
    #   bending 0.02 -> HC 0.786 / SC 0.651, bond bend  1.3 deg
    #   bending 0.10 -> HC 0.767 / SC 0.661, bond bend  0.3 deg
    # i.e. 10-100x smoother at essentially unchanged (and near-experimental)
    # roundness. So p0 stays near its original ~1.1-1.5 range, NOT the 1.35-2.0
    # that a strong line tension required. Higher bending also costs run time
    # (stiff term -> smaller dt), so we use the SMALLEST value that is already
    # smooth: kappa = 0.02 (1.3 deg bond bend, and the closest roundness match
    # of the sweep: SC 0.651 vs 0.649 experimental).
    # Flip STAGE to run the other stage.
    STAGE = "E17.5"                       # "E17.5" or "P0"
    _CFG = {
        # x0 order = the fitted params: gammaSC, alphaHC_ratio, hc_p0, sc_p0
        "E17.5": dict(x0=[0.05, 1.03, 1.20, 1.26]),
        "P0":    dict(x0=[0.10, 1.04, 1.28, 1.32]),
    }[STAGE]
    # Imported here rather than at module scope: post_processing is a heavy
    # module and nothing else in run_model needs it.
    from post_processing import initial_morphology_name
    initial_sheets = [initial_morphology_name(i, STAGE) for i in range(10)]
    # ---- TYPE-DEPENDENT SHAPE INDEX parameterisation -----------------------
    # Still exactly 4 fitted parameters (one per comparison term), but the
    # type-dependence moved from gamma to the shape index:
    #     gammaSC, alphaHC_ratio, hc_shape_index, sc_shape_index
    # gammaHC_ratio is FIXED at gammaHC_ratio_fixed (1.0 -> HC and SC share one
    # contractility); it was inert in the previous fits (|rank r| <= 0.10 on all
    # four terms, and the GP lengthscale saturated). Splitting the target
    # perimeter is what lets HC and SC roundness be matched independently.
    #
    # TO REVERT to the historical box, swap the four bound lines below for:
    #     gammaHC_ratio_bounds=(1.0, 1.4),
    #     shape_index_bounds=(1.1, 1.4),
    #     (drop hc_shape_index_bounds / sc_shape_index_bounds)
    # and use x0=[gammaSC, gammaHC_ratio, alphaHC_ratio, shape_index].
    # No other code change is needed - the parameterisation is chosen here.
    find_mechanical_parameters(STAGE, initial_sheets=initial_sheets,
                               indices=None, n_sheets=10,
                               gammaSC_bounds=(0.02, 0.15),
                               gammaHC_ratio_bounds=None,      # -> fixed at 1.0
                               alphaHC_ratio_bounds=(1.00, 1.15),
                               hc_shape_index_bounds=(1.05, 1.55),
                               sc_shape_index_bounds=(1.05, 1.55),
                               ablated_cells=(337, 304, 65, 114), post_ablation_frame=-1,
                               n_calls=60, n_initial_points=25, random_state=0,
                               pval_floor=1e-300,
                               x0=_CFG["x0"], use_saved_threshold=True,
                               type_by="delta_level",
                               min_progress_rate=1e-4, max_wall_seconds=10000, rerun_stalled_runs=False,
                               base_quasi_static_threshold=0.03,
                               ablation_quasi_static_threshold=0.02,
                               line_tension=None,   # replaced by bending
                               bending=0.02,
                               )
