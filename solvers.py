"""Time integration, and the safety nets that stop a run producing nonsense.

:class:`IVPSolver` advances the tissue viscously and, between steps, lets the
topology handler act — splitting long bonds, collapsing short ones, resolving T1
transitions. Because topology changes discontinuously, the step is adaptive: a
step that produces invalid geometry is rejected and retried at a smaller ``dt``.

Two failure modes matter enough to be checked explicitly, and they are not the
same one:

* **Inverted cells** — a face whose signed area has gone negative. Cheap to
  detect and unambiguous.
* **Folded cells** — a face whose perimeter crosses itself while its signed area
  stays POSITIVE, because the two lobes partly cancel. The area test cannot see
  this, yet it is exactly the "cells growing through each other" configuration.
  :func:`count_folded_faces` catches it with a turning-number test, which is
  sound for any simple polygon, convex or not.

A run that cannot take a valid step even at the smallest ``dt`` raises rather
than continuing, so a caller scoring the result never reads a corrupt sheet as
data.

Every recorded snapshot also gets a line of resume state (both RNG streams, the
event order, the model's countdowns, the adaptive ``dt``) in a sidecar beside
the archive, so a run can be CONTINUED reproducibly and not merely replayed
from the start. See :mod:`resume_state`.
"""
import time
import numpy as np
from tyssue.solvers.viscous import EulerSolver, log
from tqdm import tqdm

import resume_state

# Logged when ``stop_when_removed`` ends a run; run_model reads it back to tell
# an ablation run that ended on its protocol from one that ran out of time.
REMOVAL_STOP_MARKER = "ablated cells removed at t="
# Logged by a time-scale-separated run's ablation (ablation_time): the cells are
# tagged (START) and gone (DONE) at one and the same signalling time.
ABLATION_START_MARKER = "ablation start: "
ABLATION_DONE_MARKER = "ablation done: "


def count_folded_faces(eptm, tol=0.3):
    """Number of faces whose polygon has FOLDED OVER ITSELF (self-intersected).

    Detected via the polygon turning number: walking a face's edges in
    ``order`` and summing the signed turn angle between consecutive edge
    vectors gives ``±2π`` (turning number ``±1``) for ANY simple polygon —
    convex or not — and deviates from ``±1`` once the perimeter crosses
    itself. The check is therefore SOUND (a simple polygon is exactly ``±1``
    by the turning-number theorem, so no false positives) and O(Ne).

    This complements the negative-signed-area check: a cell that folds over a
    neighbour keeps a POSITIVE signed area (the two lobes partly cancel), so
    the ``area < 0`` net misses it — yet such a fold is exactly the
    unphysical "cells growing into each other" configuration. ``tol`` is the
    allowed deviation of ``|turning number|`` from 1; 0.3 only flags clear
    self-intersections (turning number near 0) and leaves a wide margin over
    the floating-point error of a simple polygon's exact ``±1``.
    """
    e = eptm.edge_df
    if e.shape[0] == 0:
        return 0
    cols = ["face", "dx", "dy"] + (["order"] if "order" in e.columns else [])
    ed = e[cols]
    ed = ed.sort_values(["face", "order"]) if "order" in e.columns else ed.sort_values(["face"])
    face = ed["face"].to_numpy()
    vx = ed["dx"].to_numpy()
    vy = ed["dy"].to_numpy()
    n = len(face)
    # First index of each contiguous same-face run, and the last edge of each.
    change = np.empty(n, bool)
    change[0] = True
    change[1:] = face[1:] != face[:-1]
    run_start = np.maximum.accumulate(np.where(change, np.arange(n), 0))
    is_last = np.empty(n, bool)
    is_last[:-1] = face[1:] != face[:-1]
    is_last[-1] = True
    # "Next" edge cyclically within the face (the last edge wraps to the first).
    nxt = np.arange(n) + 1
    nxt[is_last] = run_start[is_last]
    wx = vx[nxt]
    wy = vy[nxt]
    ang = np.arctan2(vx * wy - vy * wx, vx * wx + vy * wy)
    starts = np.where(change)[0]
    turn = np.add.reduceat(ang, starts) / (2.0 * np.pi)
    return int(np.count_nonzero(np.abs(np.abs(turn) - 1.0) > tol))


class IVPSolver(EulerSolver):
    def __init__(self,
        inner,
        eptm,
        geom,
        model,
        history=None,
        auto_reconnect=False,
        manager=None,
        bounds=None,
        with_t1=False,
        with_t3=False,
        resume_state_path=None,
    ):
        super().__init__(eptm, geom, model, history, auto_reconnect, manager, bounds, with_t1, with_t3)
        self.inner = inner
        #: Where to write the per-snapshot resume state (None disables it, e.g.
        #: for an in-memory History). See :mod:`resume_state`.
        self.resume_state_path = resume_state_path
        #: Loop scalars restored from a sidecar, consumed once by ``solve``.
        self._resume_loop_state = None
        #: The current loop scalars, refreshed by ``solve`` before each record.
        self._loop_state = None

    def clip_new_pos(self, old_pos, new_pos):
        change_in_pos = new_pos - old_pos
        change_in_pos = np.clip(change_in_pos, *self.bounds)
        return old_pos + change_in_pos

    def _refresh_active_verts(self):
        """Recompute ``eptm.active_verts`` from the current ``is_active``
        column. Required after any topology event that drops or
        renumbers vertices (``reset_index`` invalidates the old
        positional indices stored in ``active_verts``)."""
        if "is_active" in self.eptm.vert_df.columns:
            self.eptm.active_verts = np.where(
                self.eptm.vert_df["is_active"].values
            )[0]

    def _drop_orphan_vertices(self):
        """Rebuild a clean index when some vertex is no longer on any edge.

        ``VirtualSheet``'s antenna-spike healer (run by ``get_opposite`` /
        ``reset_topo``) drops a spike's two half-edges but leaves its tip
        vertex in ``vert_df``. When that happens AFTER a handler's last
        ``reset_index`` -- the intercalation resync calls ``reset_index``
        and then ``get_opposite`` -- the orphan reaches the solver.
        ``active_verts`` is positional (see ``_refresh_active_verts``) while
        ``ode_func`` indexes the gradient by label, and a vertex with no edge
        has no gradient row, so the force evaluation raises "[...] not in
        index" at every dt until the dt floor kills the run (P0 array 7 at
        pT = 0, every seed, t = 6.5).

        ``reset_index`` drops disconnected vertices and renumbers; the rest
        mirrors the intercalation resync. A no-op (one O(Ne) check) on a sheet
        without orphans, so runs that never hit this stay bit-identical.
        Returns the number of vertices dropped."""
        eptm = self.eptm
        edf = eptm.edge_df
        n_used = np.union1d(edf["srce"].to_numpy(), edf["trgt"].to_numpy()).size
        n_orphan = eptm.vert_df.shape[0] - n_used
        if n_orphan <= 0:
            return 0
        eptm.reset_index(order=False)
        if hasattr(eptm, "order_all_edges"):
            eptm.order_all_edges()
            eptm.edge_df.sort_values(["face", "order"], inplace=True)
        eptm.get_opposite()
        eptm.update_num_sides()
        self.geom.update_all(eptm)
        log.info("dropped %d orphan vertex(es) left by a topology event", n_orphan)
        return n_orphan

    def _region_rows(self, face_ids):
        """Boolean mask over the rows of ``(new_pos - pos).reshape(-1, dim)``
        (one row per ACTIVE vertex, in ``active_verts`` order) that are
        vertices of the faces whose persistent ``id`` is in ``face_ids``.
        Used to evaluate the steady-state statistic on a region only."""
        eptm = self.eptm
        labels = eptm.face_df.index[eptm.face_df["id"].isin(list(face_ids))]
        verts = eptm.edge_df.loc[eptm.edge_df["face"].isin(labels), "srce"].unique()
        # the rows of ``current_pos`` are ``vert_df.loc[active_verts]``
        row_labels = eptm.vert_df.loc[eptm.active_verts].index.to_numpy()
        return np.isin(row_labels, verts)

    def _record_at(self, t, dt):
        """Write a history snapshot at simulation time ``t`` and stamp
        the dt that produced the step. The stamp is stored as a column
        on ``face_df`` so it travels through every History backend
        without changes to the archive schema.

        Also writes this frame's RESUME STATE to the sidecar, so every frame
        the archive holds can be continued from exactly, not just replayed
        from t=0. Captured here, at the recording point, because that is the
        one moment the sheet, both RNG streams, the event order and the
        adaptive dt all belong to the same frame.
        """
        if self.history is None:
            return
        self.eptm.face_df["step_dt"] = float(dt)
        self.history.record(time_stamp=t)
        if self.resume_state_path:
            resume_state.write(
                self.resume_state_path, t,
                resume_state.capture(self, self._loop_state),
            )

    def solve(self, tf, dt, on_topo_change=None, topo_change_args=(),
              method=None, quasi_static=False, quasi_static_threshold=0.01,
              max_displacement=None, max_disp_factor=0.25,
              dt_min_factor=0.001, dt_increase_factor=1.1,
              save_interval=None,
              until_steady_state=False,
              lateral_inhibition_threshold=0.0,
              check_mechanical_steady=True,
              check_lateral_inhibition_steady=True,
              steady_state_min_steps=4,
              steady_state_statistic="max",
              tolerate_unavoidable_folds=True,
              max_wall_seconds=None, min_progress_rate=None,
              progress_window_seconds=30.0, stop_when_removed=None,
              li_interval=None, li_step=None, max_relaxation_time=None,
              on_cycle=None, steady_state_face_ids=None,
              ablation_time=None, on_ablate=None):
        """Solves the ODE from the current time to tf with ADAPTIVE dt
        and edge-crossing safety nets.

        ABLATION IN A TIME-SCALE-SEPARATED RUN (``ablation_time``,
        ``on_ablate``). Removal is a mechanical event, so on the signalling
        clock it is instantaneous. When the loop reaches the cycle at
        ``ablation_time`` and that cycle's mechanics has relaxed, it (1) records
        the relaxed PRE-ablation frame, (2) calls ``on_ablate()``, which tags
        the cells and returns their persistent ``id`` values, and (3) goes on
        relaxing with the signalling clock standing still, until none of those
        ids is left AND the relaxation criterion has held again for
        ``steady_state_min_steps`` steps. Only then does the cycle's
        lateral-inhibition step run, on the geometry without the cell. The
        cycle's own relaxed record (``on_cycle``) is written after the removal,
        and its history frame is NOT written again: the pre-ablation frame
        already holds that time stamp. A relaxation that reaches
        ``max_relaxation_time`` while the cells are still present raises: an
        ablation that did not happen must never be scored as one that did.
        The run must start strictly BEFORE ``ablation_time`` (a resume from
        the frame at ``ablation_time`` itself cannot tell whether the ablation
        has been done), and ``ablation_time`` lies on the cycle grid.

        TIME-SCALE SEPARATION (``li_interval``). Mechanical relaxation takes
        minutes and Notch signalling hours, so the hybrid model treats the
        mechanics as instantaneous on the signalling time scale. With
        ``li_interval`` set, the run is a sequence of cycles:

          1. relax the mechanics, lateral inhibition frozen, until the
             vertex-speed statistic (``steady_state_statistic``) has stayed
             below ``quasi_static_threshold`` for ``steady_state_min_steps``
             consecutive accepted steps -- the criterion the mechanical fit
             relaxes its base run to;
          2. record the frame (every ``save_interval`` of signalling time,
             and always the last);
          3. call ``li_step()``, which integrates the lateral-inhibition
             equations over ``li_interval`` on the frozen, relaxed geometry
             and updates each cell's mechanical parameters from its Delta.

        The clock (``prev_t``, every frame's time stamp, ``tf``) is then
        SIGNALLING time, ``k * li_interval`` after k cycles: the mechanical
        time a relaxation takes does not advance it. Every recorded cycle
        frame is therefore a relaxed tissue paired with the levels it
        relaxed to, and the run always goes to ``tf`` (the steady-state
        stop and the per-step quasi-static trigger do not apply).
        ``max_relaxation_time`` caps one relaxation in mechanical time; a
        cycle that reaches it logs a warning and moves on. The wall-clock
        and progress guards measure MECHANICAL time in this mode, since a
        crawling dt is a mechanical failure. ``on_cycle(t)``, when given, is
        called on EVERY relaxed cycle, saved or not, just before its frame is
        recorded and its lateral-inhibition step taken -- the hook the compact
        per-cycle record (:mod:`cycle_record`) is written through.

        Each accepted iteration advances the sheet with a single explicit
        forward-Euler step (see the body for why this is exact for this
        position-independent mechanics RHS). ``method`` is accepted for
        backward compatibility but no longer used.

        Parameters
        ----------
        tf : float
            final simulation time. When ``until_steady_state`` is True
            this becomes a safety CAP — the solver will stop earlier
            once the steady-state criteria are met.
        dt : float
            INITIAL time step. The solver may shrink dt when a step
            would move a vertex too far (and slowly ratchet it back
            toward this value on subsequent successful steps).
        max_displacement : float, optional
            Hard cap on the per-step maximum vertex displacement. If
            None (default), derived from ``max_disp_factor`` times
            ``eptm.minimal_bond_length`` so a vertex can't move more
            than a fraction of the shortest edge in one step.
        max_disp_factor : float, default 0.25
            Used to derive ``max_displacement`` when none is given.
        dt_min_factor : float, default 0.001
            Smallest dt the solver will try, expressed as a fraction
            of the initial dt. If a step is rejected and the next dt
            would fall below this floor, ``RuntimeError`` is raised.
        dt_increase_factor : float, default 1.1
            After every successful step, multiply dt by this factor
            (capped at the initial dt) to recover the original cadence
            once the dynamics calm down.
        save_interval : float, optional
            Wall-clock simulation-time interval between history
            snapshots. Defaults to the history's ``save_every`` if set,
            otherwise to the initial dt. Snapshots happen at constant
            time intervals regardless of iteration count.
        until_steady_state : bool, default False
            When True, stop the simulation as soon as the enabled
            steady-state criteria are all met (positions and/or
            lateral-inhibition levels barely change between iterations).
            ``tf`` becomes a wall-clock cap on the maximum simulation
            time.
        lateral_inhibition_threshold : float, default 0.0
            Per-step maximum allowed change in ``notch_level``,
            ``delta_level`` and ``repressor_level`` before the
            lateral-inhibition system is considered steady. Only used
            when ``until_steady_state`` AND
            ``check_lateral_inhibition_steady`` are True. The check is
            ``max(|new - old|) < threshold`` taken over all three
            level columns (whichever exist on ``face_df``).
        check_mechanical_steady : bool, default True
            Whether the mechanical steady-state criterion (positions
            change less than ``quasi_static_threshold``) participates
            in the steady-state decision. Set to False when the caller
            wants to halt purely on lateral-inhibition convergence.
        check_lateral_inhibition_steady : bool, default True
            Whether the lateral-inhibition convergence criterion
            participates in the decision. Set to False when the caller
            wants to halt purely on mechanical equilibrium.

        Rejection criteria (B + C in the discussion):
          - B (displacement): if max(|new_pos - pos|) > max_displacement
            the step is rejected without being applied; dt is halved.
          - C (negative area): after the candidate position is applied,
            if any face has a negative signed area (edge crossing
            flipped its orientation) the positions are reverted; dt is
            halved.

        steady_state_min_steps : int, default 4
            How many CONSECUTIVE accepted steps must satisfy the
            steady-state criteria before the run halts. The default
            of 4 means "no significant change for more than 3 steps".
            The streak resets to zero whenever a step fails the
            criteria, a topology change occurs, OR a step is rejected
            (displacement / negative-area / solver failure) — so a
            single transient blip restarts the count. Set to 1 to
            recover the old "halt on the first steady step" behaviour.
        steady_state_statistic : {"max", "median"}, default "max"
            Which statistic of the per-step vertex velocity the mechanical
            criterion compares with ``quasi_static_threshold``.

            ``"max"`` (the historical test) is the largest velocity
            COMPONENT over all active vertices. It does not converge: on
            the E17.5 arrays it falls to a median of ~0.02-0.03 by t~20
            and stays there to t=50, with spikes of 0.1-0.5 from T1s and
            virtual vertices, so any cutoff stops on the first quiet
            stretch, whenever that happens to come, and a strict one
            never fires.

            ``"median"`` is the median over active vertices of the
            per-vertex SPEED |dx|/dt (Euclidean norm). It reports the
            bulk of the tissue rather than its single fastest vertex,
            so a local rearrangement cannot hold it up or reset it, and
            it decays smoothly (~5e-3 at t=5, ~2e-3 at t=20, ~1e-3 at
            t=35 on the same arrays). It is the one a strict criterion
            can use.

            Only the steady-state STOP reads this; the quasi-static
            differentiation trigger keeps its own per-component test.
        stop_when_removed : iterable of int, optional
            Face ``id`` values (the persistent cell identity, not the
            per-frame index). When given, the run stops at the first
            accepted step after which none of these cells is left in
            the tissue, and that state is recorded as the final frame.
            This is how an ablation run ends when it should mirror the
            experiment, which measures the neighbours once the hole has
            closed. It is independent of ``until_steady_state``; ``tf``
            stays a cap, and reaching it with one of the cells still
            present logs a warning.

        Steady-state detection
        ----------------------
        When ``until_steady_state`` is True, after every ACCEPTED step
        we evaluate:

          - mech_ok = ``max(|new_pos - old_pos|)/dt < quasi_static_threshold``
                     (``"max"``), or ``median_v(|new_v - old_v|)/dt <
                     quasi_static_threshold`` (``"median"``)
                     (only when ``check_mechanical_steady``)
          - li_ok   = ``max(|new_levels - old_levels|) < lateral_inhibition_threshold``
                     (only when ``check_lateral_inhibition_steady``)

        Both default to ``True`` when their flag is False (i.e. they
        don't gate the decision). Whichever criteria are enabled must
        all hold to stop. A topology change in the same step always
        forces ``li_ok = False`` (face counts can't be compared
        meaningfully across divisions / delaminations).

        The run only halts once these criteria have held for
        ``steady_state_min_steps`` consecutive accepted steps — a
        single in-between step that drifts (or a rejected step, or a
        division / delamination / T1) resets the counter, so brief
        excursions can't trigger a premature stop.
        """
        if steady_state_statistic not in ("max", "median"):
            raise ValueError(
                "steady_state_statistic must be 'max' or 'median', not %r"
                % (steady_state_statistic,))
        tss = li_interval is not None
        if tss:
            li_interval = float(li_interval)
            if not li_interval > 0:
                raise ValueError("li_interval must be positive, not %r"
                                 % (li_interval,))
            if li_step is None:
                raise ValueError("li_interval needs li_step, the callable "
                                 "that integrates lateral inhibition over it")
            if until_steady_state or quasi_static:
                raise ValueError(
                    "li_interval replaces both the steady-state stop and the "
                    "quasi-static trigger: a time-scale-separated run goes to "
                    "tf, and the mechanics is relaxed before every "
                    "lateral-inhibition step anyway")
            # Frames fall on the cycle grid, so the save interval must be a
            # whole number of cycles.
            if save_interval is None:
                save_every_cycles = 1
            else:
                save_every_cycles = int(round(float(save_interval) / li_interval))
                if (save_every_cycles < 1 or abs(save_every_cycles * li_interval
                                                 - float(save_interval))
                        > 1e-9 * max(1.0, float(save_interval))):
                    raise ValueError(
                        "save_interval %r is not a whole number of "
                        "li_interval %r cycles" % (save_interval, li_interval))
            save_interval = save_every_cycles * li_interval
        abl_pending = ablation_time is not None
        abl_cycle = None
        if abl_pending:
            if not tss:
                raise ValueError("ablation_time is for a time-scale-separated "
                                 "run (li_interval); other runs ablate through "
                                 "the event manager")
            if on_ablate is None:
                raise ValueError("ablation_time needs on_ablate, the callable "
                                 "that tags the cells and returns their ids")
            if stop_when_removed is not None:
                raise ValueError("ablation_time and stop_when_removed are two "
                                 "ways of ending on a removal; pass one")
            abl_cycle = int(round(float(ablation_time) / li_interval))
            if abs(abl_cycle * li_interval - float(ablation_time)) > 1e-9 * max(
                    1.0, float(ablation_time)):
                raise ValueError("ablation_time %r is not a multiple of "
                                 "li_interval %r" % (ablation_time, li_interval))
            if abl_cycle * li_interval > float(tf) + 1e-9:
                raise ValueError("ablation_time %r is after tf %r"
                                 % (ablation_time, tf))
        abl_wait_ids = None        # ids still to be removed after the tagging
        abl_done_cycle = None      # the cycle whose history frame is not repeated
        removal_ids = (None if stop_when_removed is None
                       else np.asarray(list(stop_when_removed), dtype=np.int64))
        if removal_ids is not None and "id" not in self.eptm.face_df.columns:
            raise ValueError("stop_when_removed needs the face 'id' column to "
                             "track cells across topology changes")
        initial_dt = float(dt)
        dt = initial_dt
        dt_min = initial_dt * dt_min_factor

        # Default save interval: match the History's existing save_every
        # if set, otherwise save every initial dt (one snapshot per
        # "nominal" time step).
        if save_interval is None:
            inner_save_every = getattr(self.history, "save_every", None)
            save_interval = float(inner_save_every) if inner_save_every else initial_dt
        # Disable History's internal index-based throttle so OUR
        # constant-time scheduler controls when to record.
        if self.history is not None and hasattr(self.history, "save_every"):
            self.history.save_every = None

        # Derive the per-step displacement cap from the shortest edge.
        if max_displacement is None:
            min_bond = getattr(self.eptm, "minimal_bond_length", None)
            if min_bond is None or min_bond <= 0:
                min_bond = 0.05  # fallback
            max_displacement = max_disp_factor * float(min_bond)

        self.eptm.settings["dt"] = dt
        self.eptm.settings["initial_dt"] = initial_dt
        last_differentiation_t = -dt  # only for quasi-static mode
        self._drop_orphan_vertices()
        self._refresh_active_verts()

        # Which lateral-inhibition columns exist on this sheet? Only
        # populated when the caller asked for an LI steady-state check.
        # Sampling once here (before the loop) is fine because these
        # columns aren't dropped mid-simulation — divisions only ADD
        # rows, delaminations REMOVE them, neither drops a column.
        if until_steady_state and check_lateral_inhibition_steady:
            li_cols = [
                c for c in ("notch_level", "delta_level", "repressor_level")
                if c in self.eptm.face_df.columns
            ]
        else:
            li_cols = []

        current_t = float(self.prev_t)
        next_save_t = current_t + save_interval

        # Number of CONSECUTIVE accepted steps that have satisfied the
        # steady-state criteria. We only halt once this reaches
        # ``steady_state_min_steps`` — a single drifting / rejected /
        # topology-changing step resets it to zero.
        steady_streak = 0

        # Time-scale separation state. In this mode ``steady_streak`` counts
        # the relaxation's consecutive steady steps (the steady-state stop it
        # normally serves is off), so every rejected step already resets it.
        #   tss_cycle       - cycles completed; the clock is tss_cycle*li_interval
        #   tss_relax_t     - mechanical time spent in the current relaxation
        #   tss_relax_steps - accepted steps in the current relaxation
        #   tss_mech_t      - mechanical time over the whole run
        #   tss_capped      - relaxations that hit max_relaxation_time
        #   tss_li_pending  - 1 when the frame being recorded is RELAXED and
        #                     its lateral-inhibition step has not run yet
        tss_cycle = tss_relax_steps = tss_capped = 0
        tss_relax_t = tss_mech_t = 0.0
        tss_li_pending = 0
        if tss:
            tss_cycle = int(round(current_t / li_interval))
            if abs(tss_cycle * li_interval - current_t) > 1e-9 * max(1.0, current_t):
                raise ValueError(
                    "a time-scale-separated run starts on its cycle grid: t=%r "
                    "is not a multiple of li_interval %r"
                    % (current_t, li_interval))

        # --- RESUME: continue the loop where the original run left off ---
        # Restored HERE, after the nominal arguments have fixed ``initial_dt``,
        # ``dt_min`` and the ratchet ceiling, so a resume inherits the adaptive
        # STATE without inheriting a floored dt as its new nominal step.
        # Without this a resume takes a different first step from the one the
        # original run took at this time (it restarts at the nominal dt, having
        # possibly been pinned 1000x smaller), saves on a different grid, and
        # needs ``steady_state_min_steps`` fresh steady steps however many it
        # had already accumulated.
        _resumed = self._resume_loop_state
        self._resume_loop_state = None          # consume it; one solve, one use
        if _resumed:
            dt = float(_resumed.get("next_dt", _resumed.get("dt", dt)))
            next_save_t = float(_resumed.get("next_save_t", next_save_t))
            steady_streak = int(_resumed.get("steady_streak", steady_streak))
            last_differentiation_t = float(
                _resumed.get("last_differentiation_t", last_differentiation_t))
            if tss:
                tss_relax_t = float(_resumed.get("tss_relax_t", 0.0))
                tss_relax_steps = int(_resumed.get("tss_relax_steps", 0))
                tss_mech_t = float(_resumed.get("tss_mech_t", 0.0))
                tss_capped = int(_resumed.get("tss_capped", 0))
                tss_li_pending = int(_resumed.get("tss_li_pending", 0))
            self.eptm.settings["dt"] = dt
            log.info("resuming the solver loop at t=%g with dt=%g, "
                     "next save at %g, steady streak %d",
                     current_t, dt, next_save_t, steady_streak)

        def _record(t, dt_now):
            """Snapshot the loop scalars, then record. ``_record_at`` writes
            them to the resume sidecar along with the RNGs and the event
            order; they are read off the live loop here so there is exactly
            one place that knows what the loop's state is.

            ``next_save_t`` is normalised to the next boundary STRICTLY after
            ``t``, which is the invariant the save branch below restores right
            after it records -- but it records first, so the raw variable is
            one boundary stale at exactly the call that matters most for a
            resume. Normalising here keeps every call site canonical, and a
            resume therefore saves on the same grid instead of adding a frame
            the original run does not have.
            """
            nst = float(next_save_t)
            if save_interval and save_interval > 0:
                while nst <= float(t):
                    nst += save_interval
            self._loop_state = {
                # The step the NEXT iteration will take, not the one that
                # produced this frame: the ratchet below runs AFTER the record,
                # so the raw dt is one ratchet stale. (``step_dt`` on face_df
                # still carries the dt that produced the step -- that is what
                # analysis reads.) At the initial record dt is initial_dt, where
                # the ratchet is a no-op, so this is exact there too.
                "next_dt": min(float(dt_now) * dt_increase_factor, initial_dt),
                "next_save_t": nst,
                "steady_streak": int(steady_streak),
                "last_differentiation_t": float(last_differentiation_t),
            }
            if tss:
                self._loop_state.update({
                    "tss_relax_t": float(tss_relax_t),
                    "tss_relax_steps": int(tss_relax_steps),
                    "tss_mech_t": float(tss_mech_t),
                    "tss_capped": int(tss_capped),
                    "tss_li_pending": int(tss_li_pending),
                })
            self._record_at(t, dt_now)

        def _li_cycle():
            """Integrate lateral inhibition over one interval and move the
            clock to the next grid point. The clock is recomputed from the
            cycle count, never accumulated, so it cannot drift off the grid."""
            nonlocal tss_cycle, current_t, tss_li_pending
            nonlocal tss_relax_t, tss_relax_steps, steady_streak
            li_step()
            tss_cycle += 1
            current_t = tss_cycle * li_interval
            self.prev_t = current_t
            tss_li_pending = 0
            tss_relax_t = 0.0
            tss_relax_steps = 0
            steady_streak = 0

        # Record the initial state.
        _record(current_t, dt)

        # Baseline number of self-intersecting (folded) faces. The fold safety
        # net (check C2 below) rejects a step only if it INCREASES this count —
        # i.e. the mechanics introduces a NEW fold — rather than rejecting any
        # absolute fold. Some saved initial sheets already contain a few folded
        # cells (a pre-existing degeneracy); an absolute check would reject
        # every step and the run could never start. We still forbid the
        # mechanics from making things worse, and allow it to improve.
        prev_folded = count_folded_faces(self.eptm)

        # Non-progress safety net (optional; for parameter fits). A pathological
        # parameter region can make the run CRAWL — dt pinned tiny by buckling
        # spikes, the sharp-corner collapse churning every step — so it would
        # take hours/days to reach tf. Rather than burn that time, bail with a
        # RuntimeError (which find_mechanical_parameters scores worst-case).
        # Two independent limits, both default OFF:
        #   max_wall_seconds   - hard cap on total solve() wall-clock time.
        #   min_progress_rate  - floor on SIMULATION-time advanced per wall-clock
        #                        second, measured over a sliding window; catches
        #                        "stuck at a tiny dt / progressing very slowly"
        #                        EARLY, before the full wall-clock budget.
        #
        # With time-scale separation the guards read MECHANICAL time: the
        # signalling clock stands still during a relaxation, which is not a
        # stall, while a dt pinned at its floor is one whichever clock says so.
        def _progress_clock():
            return tss_mech_t if tss else current_t

        _start_wall = time.monotonic()
        _progress_wall = _start_wall
        _progress_sim = _progress_clock()

        stopped_on_removal = False
        tss_done = False
        _tss_eps = 1e-9 * li_interval if tss else 0.0
        # A time-scale-separated resume from a cycle frame: the original run
        # recorded the relaxed tissue and went straight on to its
        # lateral-inhibition step, so the continuation does the same rather
        # than relax an already relaxed tissue a second time. A frame already
        # at tf is the finished run's last; there is nothing left to do.
        if abl_pending and tss_cycle >= abl_cycle:
            raise ValueError(
                "the run starts at t=%g, not before its ablation_time %g: a "
                "frame at or after that time cannot say whether the ablation "
                "was done (resume from an earlier frame, or from this one "
                "without ablation_time if it is already done)"
                % (current_t, float(ablation_time)))
        if tss and tss_li_pending:
            if current_t >= tf - _tss_eps:
                tss_done = True
            else:
                log.info("resume: the frame at t=%g is relaxed; taking its "
                         "lateral-inhibition step", current_t)
                _li_cycle()
        pbar = tqdm(total=max(tf - current_t, 0.0), unit="t", smoothing=0.05)
        try:
            while (tss and not tss_done) or (not tss and current_t < tf):
                if max_wall_seconds is not None or min_progress_rate is not None:
                    _now = time.monotonic()
                    if (max_wall_seconds is not None
                            and _now - _start_wall > max_wall_seconds):
                        log.warning("stopping at t=%g: wall-clock budget %.0fs "
                                    "exceeded (elapsed %.0fs)", current_t,
                                    max_wall_seconds, _now - _start_wall)
                        _record(current_t, dt)
                        raise RuntimeError(
                            f"simulation exceeded its wall-clock budget "
                            f"({max_wall_seconds:g}s) at t={current_t:g} of "
                            f"tf={tf:g}; stopping for worst-case scoring")
                    if (min_progress_rate is not None
                            and _now - _progress_wall >= progress_window_seconds):
                        _rate = (_progress_clock() - _progress_sim) / (_now - _progress_wall)
                        if _rate < min_progress_rate:
                            log.warning("stopping at t=%g: progress %.3g sim-time/s "
                                        "over last %.0fs < floor %.3g", current_t,
                                        _rate, _now - _progress_wall, min_progress_rate)
                            _record(current_t, dt)
                            raise RuntimeError(
                                f"simulation progressing too slowly ({_rate:.3g} "
                                f"sim-time/s < {min_progress_rate:g}) over the last "
                                f"{_now - _progress_wall:.0f}s at t={current_t:g}; "
                                f"stopping for worst-case scoring")
                        _progress_wall = _now
                        _progress_sim = _progress_clock()
                pos = self.current_pos
                # Which rows of ``pos`` belong to the region the steady state
                # is judged on, taken NOW, from the same vertex set ``pos``
                # describes: topology events later in the step change the
                # vertex count, and a mask built afterwards would not fit.
                region_rows = (None if steady_state_face_ids is None
                               else self._region_rows(steady_state_face_ids))
                # Snapshot lateral-inhibition levels at the START of
                # the iteration so the post-manager comparison sees
                # the FULL change (mechanics + differentiation step).
                # Only captured when we'll actually use it — keeps the
                # default code path zero-overhead.
                if li_cols:
                    old_li = self.eptm.face_df[li_cols].to_numpy().copy()
                else:
                    old_li = None
                try:
                    # Explicit forward-Euler step.
                    #
                    # ``ode_func`` (the mechanics RHS) reads the CURRENT
                    # sheet geometry and ignores the position argument an
                    # ODE integrator would feed it — it never calls
                    # ``set_pos`` to move the sheet to an intermediate RK
                    # stage. With a position-independent RHS every stage of
                    # an adaptive integrator returns the identical vector,
                    # so the exact integral over (0, dt) collapses to a
                    # single Euler step ``new = pos + dt * f(pos)``. The
                    # previous implementation called ``solve_ivp`` here,
                    # which evaluated the (expensive) gradient ~8 times per
                    # accepted step to recompute the very same constant —
                    # this gives a bit-for-bit equivalent result (verified
                    # to ~1e-16) with ONE gradient evaluation per step.
                    dot_r = self.ode_func(0.0, pos)
                    new_pos = pos + dt * dot_r
                except Exception as exc:  # numerical failure in the gradient
                    log.debug(
                        "force evaluation failed at t=%g (dt=%g): %s; shrinking dt",
                        current_t, dt, exc,
                    )
                    dt *= 0.5
                    steady_streak = 0  # a failed step breaks the steady run
                    if dt < dt_min:
                        raise RuntimeError(
                            f"dt fell below {dt_min:.3e} (initial {initial_dt:.3e}) "
                            f"after force-evaluation failure at t={current_t:g}: {exc}"
                        )
                    continue

                # --- B: per-step displacement check ---
                # Compute per-vertex displacement (max abs component) so
                # we can identify WHICH vertex is moving too fast.
                delta = (new_pos - pos).reshape(-1, self.eptm.dim)
                per_vert_disp = np.abs(delta).max(axis=1)
                worst_idx = int(per_vert_disp.argmax())
                disp = float(per_vert_disp[worst_idx])
                # active_verts holds positional indices into vert_df; the
                # vertex LABEL is what the user actually wants to look up.
                if worst_idx < len(self.eptm.active_verts):
                    worst_vert_label = int(self.eptm.active_verts[worst_idx])
                else:
                    worst_vert_label = worst_idx
                if disp > max_displacement:
                    dt *= 0.5
                    steady_streak = 0  # rejected step breaks the steady run
                    if dt < dt_min:
                        # Also report the worst-offending vertex when we
                        # finally give up so the user can inspect it.
                        try:
                            wx = float(self.eptm.vert_df.iloc[worst_idx]["x"])
                            wy = float(self.eptm.vert_df.iloc[worst_idx]["y"])
                            pos_msg = f" at ({wx:.4f}, {wy:.4f})"
                        except Exception:
                            pos_msg = ""
                        _record(current_t, dt)
                        raise RuntimeError(
                            f"dt fell below {dt_min:.3e} (initial {initial_dt:.3e}) "
                            f"at t={current_t:g}: vertex {worst_vert_label}{pos_msg} "
                            f"moved {disp:.3e} (cap {max_displacement:.3e})"
                        )
                    # Upgraded from DEBUG to WARNING so the user sees
                    # which vertex is the troublemaker without enabling
                    # debug logging.
                    log.debug(
                        "step rejected at t=%g: vertex %d moved %.3e (cap %.3e); dt -> %.3e",
                        current_t, worst_vert_label, disp, max_displacement, dt,
                    )
                    continue

                # Optional legacy clipping (kept for back-compat with
                # callers who set self.bounds explicitly).
                if self.bounds is not None:
                    new_pos = self.clip_new_pos(pos, new_pos)
                self.set_pos(new_pos)

                # --- C: negative-area safety net ---
                # If an edge crossed through a face, that face's signed area
                # flips sign. Revert and retry with smaller dt. EXCEPTION: a
                # DELAMINATING cell (type == -1) is deliberately collapsing to
                # zero/negative area on its way to removal by the delamination
                # handler, so a negative area there is expected, not an edge
                # crossing. Ignore those — otherwise the inherited inversion
                # (created by the manager, present at the start of the next
                # step) is rejected on every retry down to the dt floor and the
                # run dies before the manager can remove the cell.
                neg_area = self.eptm.face_df["area"] < 0
                if "type" in self.eptm.face_df.columns:
                    neg_area = neg_area & (self.eptm.face_df["type"] != -1)
                if neg_area.any():
                    dt *= 0.5
                    steady_streak = 0  # rejected step breaks the steady run
                    if dt < dt_min:
                        _record(current_t, dt)
                        raise RuntimeError(
                            f"dt fell below {dt_min:.3e} (initial {initial_dt:.3e}) "
                            f"at t={current_t:g}: edge crossing produced negative area"
                        )
                    log.debug(
                        "step rejected at t=%g: negative face area detected; "
                        "dt -> %.3e", current_t, dt,
                    )
                    self.set_pos(pos)  # restore previous positions
                    continue

                # --- C2: self-intersecting (folded) face safety net ---
                # A cell that folds over a neighbour keeps a POSITIVE signed
                # area, so check C above misses it. Detect the fold from the
                # polygon turning number. We only react to a step that ADDS a
                # fold (count rises above the running baseline) — several saved
                # initial sheets already carry a few folded cells, which must
                # not block the run.
                #
                # A new fold is one of two kinds: TRANSIENT (caused by too large
                # a step — a smaller step wouldn't cross) or INHERENT (the
                # tissue is genuinely overlapping in this configuration). We
                # shrink dt to dodge the transient kind; but if the fold
                # survives all the way down to the dt floor it is inherent, and
                # shrinking further would only deadlock the run. In a full
                # differentiation run such folds are long-lived yet harmless —
                # they form and persist for many steps and resolve later as the
                # tissue develops (divisions / rearrangements via the topology
                # manager below), exactly as before this safety net existed — so
                # by default we TOLERATE them at the floor and carry on. A
                # mechanics-only parameter search, where a fold means cells
                # over-packed past the available area and nothing will resolve
                # it, can opt into the strict behaviour
                # (tolerate_unavoidable_folds=False) so dt collapse raises and
                # the caller can score those parameters as a failure.
                n_folded = count_folded_faces(self.eptm)
                new_folds = n_folded - prev_folded
                if new_folds > 0:
                    if dt * 0.5 >= dt_min:
                        # Retry with a smaller step — might dodge the crossing.
                        self.set_pos(pos)  # restore the last good positions
                        dt *= 0.5
                        steady_streak = 0  # rejected step breaks the steady run
                        log.debug(
                            "step rejected at t=%g: %d new self-intersecting "
                            "face(s) (%d total); dt -> %.3e",
                            current_t, new_folds, n_folded, dt,
                        )
                        continue
                    if not tolerate_unavoidable_folds:
                        _record(current_t, dt)
                        raise RuntimeError(
                            f"dt fell below {dt_min:.3e} (initial "
                            f"{initial_dt:.3e}) at t={current_t:g}: a step "
                            f"introduced {new_folds} new self-intersecting "
                            f"face(s) ({n_folded} total; cells folding / "
                            f"overlapping)"
                        )
                    log.debug(
                        "fold-floor at t=%g: tolerating %d unavoidable self-"
                        "intersecting face(s) (%d total); relying on tissue "
                        "development / topology to resolve",
                        current_t, new_folds, n_folded,
                    )
                    # Fall through and accept the step with the floored dt; the
                    # dt ratchet grows it back on subsequent calm steps.

                # Step accepted. With time-scale separation a mechanical step
                # advances only the mechanical clocks; the signalling clock
                # moves in whole cycles (_li_cycle).
                if tss:
                    tss_relax_t += dt
                    tss_mech_t += dt
                    tss_relax_steps += 1
                else:
                    current_t += dt
                self.eptm.settings["dt"] = dt
                self.prev_t = current_t
                # New baseline (mechanics only — refreshed again after the
                # manager below, since topology events can change the count).
                prev_folded = n_folded

                # NOTE on periodic boundaries: the per-step displacement below
                # (new_pos - pos) is already correct even for a periodic sheet and
                # needs NO minimum-image handling. new_pos = pos + dt*f(pos) is the
                # raw forward-Euler step and is never re-wrapped, and an accepted
                # step moves less than max_displacement (~ max_disp_factor *
                # min_bond_length << box/2), so the difference is the vertex's true
                # motion, never an apparent full-box jump. (Min-image would only be
                # needed when differencing two INDEPENDENTLY-wrapped positions —
                # e.g. across saved history frames — which this is not; and it must
                # NOT be applied here, since folding could mask a genuine blow-up.)

                # Topology events / differentiation / random forces.
                if self.manager is not None:
                    if quasi_static:
                        if (np.abs(pos - new_pos) < quasi_static_threshold).all():
                            # One-shot: it does NOT re-append itself, and the
                            # interval since the last differentiation is baked
                            # into the closure rather than passed as a kwarg.
                            # Tag it so a resume can tell it apart from the
                            # per-step differentiation (same inner function
                            # name) and rebuild it with the same interval —
                            # see resume_state.restore_manager.
                            _one_shot_dt = current_t - last_differentiation_t
                            _one_shot = (
                                self.inner.lateral_inhibition_model
                                .get_length_dependent_differentiation_function(
                                    dt=_one_shot_dt,
                                    quasi_static=True,
                                )
                            )
                            _one_shot.__name__ = \
                                resume_state.QUASI_STATIC_DIFFERENTIATION
                            _one_shot._resume_dt = float(_one_shot_dt)
                            self.manager.append(_one_shot)
                            last_differentiation_t = current_t
                    self.eptm.update_after_each_time_step()
                    self.manager.execute(self.eptm)
                    self.geom.update_all(self.eptm)
                    self._drop_orphan_vertices()
                    self._refresh_active_verts()
                    self.manager.update()
                    # Topology events (T1 / division / delamination / virtual
                    # vertex changes) can add or remove folds, so re-baseline
                    # the fold count against the post-manager state.
                    prev_folded = count_folded_faces(self.eptm)

                # Capture the topology-change flag BEFORE the handler
                # below resets it — the steady-state check (further
                # down) needs to know whether this step changed the
                # topology, since divisions/delaminations break the
                # element-wise old/new LI comparison.
                topo_changed_this_step = bool(self.eptm.topo_changed)
                if self.eptm.topo_changed:
                    # The specific topological events (T1 / division / ... ) log
                    # themselves via log_topo_event; a bare "topology changed"
                    # per step was redundant noise, so it was removed.
                    if on_topo_change is not None:
                        on_topo_change(*topo_change_args)
                    self.eptm.topo_changed = False

                # --- Removal stop (the ablation protocol) ---
                # After the manager, so a removal made THIS step counts, and
                # before the steady-state test, which it overrides.
                if removal_ids is not None and not np.isin(
                        removal_ids,
                        self.eptm.face_df["id"].to_numpy(np.int64)).any():
                    log.info("%s%g: none of the cells %s is left; stopping",
                             REMOVAL_STOP_MARKER, current_t,
                             removal_ids.tolist())
                    removal_ids = None        # reported; the record follows
                    _record(current_t, dt)
                    stopped_on_removal = True
                    break

                # --- Time-scale separation: relaxed? then one LI cycle ---
                if tss:
                    if steady_state_statistic == "median":
                        relax_stat = float(np.median(np.linalg.norm(
                            (new_pos - pos).reshape(-1, self.eptm.dim),
                            axis=1))) / dt
                    else:
                        relax_stat = float(np.abs(new_pos - pos).max()) / dt
                    if relax_stat < quasi_static_threshold:
                        steady_streak += 1
                    else:
                        steady_streak = 0
                    relaxed = steady_streak >= steady_state_min_steps
                    capped = (not relaxed and max_relaxation_time is not None
                              and tss_relax_t >= max_relaxation_time)
                    if abl_pending and tss_cycle == abl_cycle and (relaxed or capped):
                        # The cycle at the ablation time has relaxed: keep that
                        # PRE-ablation frame, tag the cells, and relax again.
                        tss_li_pending = 1
                        _record(current_t, dt)
                        abl_wait_ids = np.asarray(list(on_ablate()), dtype=np.int64)
                        abl_pending = False
                        abl_done_cycle = tss_cycle
                        tss_li_pending = 0
                        tss_relax_t = 0.0
                        tss_relax_steps = 0
                        steady_streak = 0
                        relaxed = capped = False
                        log.info("%scycle %d, LI time %g: pre-ablation frame "
                                 "recorded; ablated ids %s, relaxing until "
                                 "they are gone", ABLATION_START_MARKER,
                                 tss_cycle, current_t, abl_wait_ids.tolist())
                    elif abl_wait_ids is not None:
                        # Removal in progress on a stopped signalling clock.
                        _ids = self.eptm.face_df["id"].to_numpy(np.int64)
                        if np.isin(abl_wait_ids, _ids).any():
                            if (max_relaxation_time is not None
                                    and tss_relax_t >= max_relaxation_time):
                                raise RuntimeError(
                                    "ablated cell(s) %s still present after %g "
                                    "mechanical time units (the relaxation cap) at "
                                    "LI time %g: the ablation did not complete"
                                    % (abl_wait_ids[np.isin(abl_wait_ids, _ids)]
                                       .tolist(), tss_relax_t, current_t))
                            relaxed = capped = False
                        else:
                            log.info("%scycle %d, LI time %g: cells %s removed "
                                     "after %g mechanical time units",
                                     ABLATION_DONE_MARKER, tss_cycle, current_t,
                                     abl_wait_ids.tolist(), tss_relax_t)
                            abl_wait_ids = None
                            steady_streak = 0       # a fresh relaxation, on the new geometry
                            relaxed = capped = False
                    if relaxed or capped:
                        if capped:
                            tss_capped += 1
                            log.warning(
                                "cycle %d (t=%g): relaxation reached its cap of "
                                "%g mechanical time units with the %s vertex "
                                "speed at %.3g (cutoff %g); taking the "
                                "lateral-inhibition step anyway",
                                tss_cycle, current_t, max_relaxation_time,
                                steady_state_statistic, relax_stat,
                                quasi_static_threshold)
                        log.info("cycle %d: t=%g relaxed in %g mechanical time "
                                 "(%d steps)%s", tss_cycle, current_t,
                                 tss_relax_t, tss_relax_steps,
                                 " [capped]" if capped else "")
                        final = current_t >= tf - _tss_eps
                        tss_li_pending = 1
                        if on_cycle is not None:
                            on_cycle(current_t)
                        if ((final or tss_cycle % save_every_cycles == 0)
                                and tss_cycle != abl_done_cycle):
                            _record(current_t, dt)
                        if final:
                            tss_done = True
                            break
                        _li_cycle()
                    try:
                        pbar.update(current_t - pbar.n)
                    except Exception:
                        pbar.disable = True
                    dt = min(dt * dt_increase_factor, initial_dt)
                    continue

                # --- Steady-state stop ---
                # Evaluated only when the caller opted in. Both
                # criteria default to "satisfied" when their flag is
                # disabled, so the AND combination falls back to the
                # single enabled check (or to "stop immediately" if
                # the caller enabled neither — which is silly but
                # explicitly the user's call).
                if until_steady_state:
                    if check_mechanical_steady:
                        # Raw (new_pos - pos) is periodicity-correct — see the
                        # NOTE where the step is accepted above.
                        if steady_state_statistic == "median":
                            # pos is ravelled (x0, y0, x1, y1, ...): one row
                            # per active vertex, then its speed. With
                            # ``steady_state_face_ids`` only the vertices of
                            # those faces count (all of them if the region has
                            # no vertex left).
                            disp = (new_pos - pos).reshape(-1, self.eptm.dim)
                            if region_rows is not None and region_rows.any():
                                disp = disp[region_rows]
                            mech_stat = float(np.median(np.linalg.norm(
                                disp, axis=1))) / dt
                        else:
                            mech_stat = float(np.abs(new_pos - pos).max()) / dt
                        mech_ok = bool(mech_stat < quasi_static_threshold)
                    else:
                        mech_stat = float("nan")
                        mech_ok = True

                    if check_lateral_inhibition_steady and li_cols:
                        new_li = self.eptm.face_df[li_cols].to_numpy()
                        if topo_changed_this_step or new_li.shape != old_li.shape:
                            # Topology changed → face row count
                            # differs, element-wise compare is
                            # meaningless. Wait for things to settle.
                            li_ok = False
                        else:
                            li_ok = bool(
                                np.abs(new_li - old_li).max()
                                < lateral_inhibition_threshold
                            )
                    elif check_lateral_inhibition_steady:
                        # Caller asked for LI check but the sheet
                        # carries none of the LI columns — that's a
                        # configuration error, so don't pretend things
                        # are steady on no data. Treat as never-steady.
                        li_ok = False
                    else:
                        li_ok = True

                    # Require the criteria to hold for several
                    # CONSECUTIVE accepted steps. One drifting step
                    # (or a topology change, which forces li_ok=False)
                    # resets the streak, so a brief lull can't trigger
                    # a premature halt.
                    if mech_ok and li_ok:
                        steady_streak += 1
                    else:
                        steady_streak = 0

                    if steady_streak >= steady_state_min_steps:
                        log.info(
                            "steady state reached at t=%g after %d "
                            "consecutive steady steps (mech_ok=%s, li_ok=%s; "
                            "%s vertex speed %.3g < %g)",
                            current_t, steady_streak, mech_ok, li_ok,
                            steady_state_statistic, mech_stat,
                            quasi_static_threshold,
                        )
                        # Record this state before breaking so the
                        # history's final frame is the steady-state
                        # snapshot.
                        _record(current_t, dt)
                        break

                # --- Constant-time history saving ---
                # Save when we cross one or more save_interval boundaries,
                # using the actual current_t as the timestamp. If a large
                # dt skipped multiple boundaries, save once at current_t
                # (the state hasn't changed across those skipped points).
                if current_t >= next_save_t:
                    _record(current_t, dt)
                    # Advance past the current point so we don't double-save.
                    while next_save_t <= current_t:
                        next_save_t += save_interval

                # Ratchet dt back toward the initial value as things calm down.
                dt = min(dt * dt_increase_factor, initial_dt)

                # tqdm progress in SIMULATION time, not iterations. The bar is
                # purely cosmetic — and on Windows a console write can fail
                # intermittently with OSError [Errno 22], which previously
                # killed multi-hour runs. A display failure must NEVER abort the
                # simulation, so swallow anything tqdm raises (and stop updating
                # it once it has broken, to avoid retrying every step).
                try:
                    pbar.update(current_t - pbar.n)
                except Exception:
                    pbar.disable = True
        finally:
            try:
                pbar.close()
            except Exception:
                pass

        if removal_ids is not None and not stopped_on_removal:
            log.warning("reached tf=%g with cell(s) %s still present: the "
                        "removal stop never fired", tf,
                        removal_ids[np.isin(removal_ids, self.eptm.face_df[
                            "id"].to_numpy(np.int64))].tolist())

        if tss:
            log.info("time-scale separation: %d lateral-inhibition cycle(s) of "
                     "%g to t=%g, %g mechanical time in all, %d relaxation(s) "
                     "capped", tss_cycle, li_interval, current_t, tss_mech_t,
                     tss_capped)
            if tss_done:
                # The last cycle frame was recorded relaxed, at tf; recording
                # again here would only rewrite it.
                return

        # Make sure the final state is always recorded, even if it
        # doesn't land on a save boundary.
        _record(current_t, dt)


