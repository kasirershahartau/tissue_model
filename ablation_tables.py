"""The data of one HC-ablation run, as three tables, against its control.

An ablation run is a COPY of a control resumed with one HC ablated at the
control's t0 (``run(ablation_time=...)``): up to t0 the two are the same
trajectory, the pre-ablation frame at t0 is in the ablation run's archive, and
from t0 on the ablation run differs from the control only through the cell it
lost. ``run_tables`` reads both and writes, for everything the analysis could
ask afterwards:

``events``  one row per fate change of a cell between t0 and t0 + window, in
            the ablation run, in the control, and the control's events missing
            under ablation: ``direction`` forward (SC -> HC, a differentiation)
            or reverse (HC -> SC), where the cell is, how far from the ablated
            cell (min-image, in L0, in lattice units and in cell diameters, and
            in contact hops), when it changed, what state it was in at t0 and at
            the event, and whether the control had the same event (``is_excess``
            = an ablation event the control does not have).
``cells``   one row per cell at risk (every cell but the ablated one) in every
            run, with its outcome -- none / forward / reverse / transient /
            removed -- so any per-distance-bin probability can be rebuilt
            without a simulation. The control's rows are measured from the same
            (virtual) site, which is the null the ablation's are compared to.
``runs``    one row per run.

THE RULE. A cell differentiated only if it is an SC at t0 and an HC at
t0 + window; a cell that switches and switches back did not, and is a
``transient`` (reported, never an event). Reverse is the mirror image. This is
:func:`cell_measures.calc_endpoint_transitions`, the rule the fit scores with:
the control's forward and reverse counts here equal its (test_ablation_tables).
There are no boundary cells on the periodic sheet, so no boundary filter.

Distances are measured on the PRE-ablation frame at t0, from the ablated
cell's centroid, minimum-image on the periodic box.
"""
import numpy as np
import pandas as pd

DIRECTIONS = ("forward", "reverse")
_TOL = 1e-6


def min_image(dx, dy, Lx, Ly):
    """Minimum-image displacement on a periodic box."""
    return dx - Lx * np.round(dx / Lx), dy - Ly * np.round(dy / Ly)


def contact_hops(contact, source_pos):
    """Contact-graph distance (number of cell-cell steps) from one cell, by
    breadth-first search on a boolean contact matrix; -1 where unreachable."""
    adj = np.asarray(contact) > 0
    hops = np.full(adj.shape[0], -1, dtype=int)
    hops[source_pos] = 0
    frontier = np.array([source_pos])
    d = 0
    while frontier.size:
        d += 1
        nxt = np.unique(np.nonzero(adj[frontier].any(axis=0))[0])
        nxt = nxt[hops[nxt] < 0]
        hops[nxt] = d
        frontier = nxt
    return hops


def neighbour_counts(contact, is_hc):
    """(HC neighbours, SC neighbours) of every row of a contact matrix."""
    adj = np.asarray(contact) > 0
    np.fill_diagonal(adj, False)
    hc = np.asarray(is_hc, bool)
    return (adj[:, hc].sum(axis=1), adj[:, ~hc].sum(axis=1))


def delta_series(cycles, t_from, t_to):
    """(times, ids, matrix): every cell's Delta on every cycle in
    [t_from, t_to]; NaN where the cell is not in that cycle."""
    cells = cycles._cells
    cells = cells[(cells["time"] >= t_from - _TOL) & (cells["time"] <= t_to + _TOL)]
    wide = cells.pivot_table(index="time", columns="id", values="delta_level",
                             aggfunc="first")
    return wide.index.to_numpy(float), wide.columns.to_numpy(np.int64), wide.to_numpy(float)


def classify(times, ids, delta, start_hc, threshold):
    """Fate of each cell over the counting period, by the END-POINT rule.

    ``start_hc`` maps cell id -> HC at t0. Returns a DataFrame indexed by id:
    ``end_state`` (HC / SC / gone at the last cycle), ``outcome``, the number of
    threshold crossings, the time of the first crossing, and ``t_event`` --
    the first cycle of the cell's final uninterrupted run in its end state."""
    hc = delta > threshold
    gone = np.isnan(delta)
    rows = {}
    for j, cid in enumerate(ids):
        if cid not in start_hc:
            continue                                   # not a cell at t0
        s0 = bool(start_hc[cid])
        if gone[-1, j]:
            rows[cid] = dict(end_state="gone", outcome="removed", n_crossings=0,
                             t_first_crossing=np.nan, t_event=np.nan)
            continue
        col, present = hc[:, j], ~gone[:, j]
        valid = np.nonzero(present)[0]
        c = col[valid]
        # the series starts from the t0 state the caller supplies, not the first
        # cycle: a crossing between t0 and the first cycle would otherwise hide
        chain = np.concatenate([[s0], c])
        flips = np.nonzero(chain[1:] != chain[:-1])[0]
        s1 = bool(c[-1])
        if s0 == s1:
            outcome = "transient" if flips.size else "none"
        else:
            outcome = "forward" if (s1 and not s0) else "reverse"
        t_event = np.nan
        if outcome in DIRECTIONS:
            k = len(c) - 1
            while k > 0 and c[k - 1] == s1:
                k -= 1
            t_event = float(times[valid[k]])
        rows[cid] = dict(end_state="HC" if s1 else "SC", outcome=outcome,
                         n_crossings=int(flips.size),
                         t_first_crossing=(float(times[valid[flips[0]]])
                                           if flips.size else np.nan),
                         t_event=t_event)
    return pd.DataFrame.from_dict(rows, orient="index")


def pre_frame_table(pre, ablated_id, threshold):
    """Everything about every cell at t0 from the PRE-ablation full frame."""
    fd = pre.face_df
    ids = fd["id"].to_numpy(np.int64)
    contact = np.asarray(pre.get_contact_matrix())
    uid = fd["unique_id"].to_numpy(int)
    contact = contact[np.ix_(uid, uid)]
    is_hc = fd["delta_level"].to_numpy(float) > threshold
    n_hc, n_sc = neighbour_counts(contact, is_hc)
    pos = np.nonzero(ids == ablated_id)[0]
    if pos.size != 1:
        raise ValueError("the ablated id %s is not a face of the pre-ablation frame"
                         % (ablated_id,))
    Lx, Ly = float(pre.Lx), float(pre.Ly)
    x, y = fd["x"].to_numpy(float), fd["y"].to_numpy(float)
    dx, dy = min_image(x - x[pos[0]], y - y[pos[0]], Lx, Ly)
    t = pd.DataFrame({
        "id": ids, "unique_id": uid, "x": x, "y": y, "dx": dx, "dy": dy,
        "distance_lattice": np.hypot(dx, dy),
        "hop_distance": contact_hops(contact, pos[0]),
        "delta0": fd["delta_level"].to_numpy(float),
        "notch0": fd["notch_level"].to_numpy(float),
        "repressor0": fd["repressor_level"].to_numpy(float),
        "atoh0": fd["atoh_level"].to_numpy(float),
        "area0": fd["area"].to_numpy(float),
        "perimeter0": fd["perimeter"].to_numpy(float),
        "num_sides0": fd["num_sides"].to_numpy(int),
        "start_hc": is_hc, "n_hc_neighbours0": n_hc, "n_sc_neighbours0": n_sc,
    }).set_index("id", drop=False)
    site = dict(ablated_x=float(x[pos[0]]), ablated_y=float(y[pos[0]]),
                ablated_unique_id=int(uid[pos[0]]),
                ablated_area=float(fd["area"].iloc[pos[0]]),
                ablated_num_sides=int(fd["num_sides"].iloc[pos[0]]),
                ablated_delta=float(fd["delta_level"].iloc[pos[0]]),
                box_Lx=Lx, box_Ly=Ly)
    return t, site


def _state_at(cycles, t, threshold):
    """(id -> delta, id -> HC neighbours, id -> face stress, area, perimeter) at
    a cycle."""
    fr = cycles.retrieve(t)
    fd = fr.face_df
    ids = fd["id"].to_numpy(np.int64)
    is_hc = fd["delta_level"].to_numpy(float) > threshold
    n_hc, _ = neighbour_counts(fr.get_contact_matrix(), is_hc)
    return pd.DataFrame({"delta": fd["delta_level"].to_numpy(float),
                         "area": fd["area"].to_numpy(float),
                         "perimeter": fd["perimeter"].to_numpy(float),
                         "face_stress": fd["face_stress"].to_numpy(float),
                         "n_hc_neighbours": n_hc}, index=ids)


def run_tables(pre, ablation_cycles, control_cycles, t0, window, threshold, L0,
               meta, ablated_id):
    """The three tables for one ablation run against its control.

    ``pre``: the ablation run's PRE-ablation full frame at t0. ``*_cycles``: the
    runs' CycleHistory. ``meta``: identity fields copied onto every row (run
    name, array, pT, k, seeds ...). ``ablated_id``: the persistent id."""
    pre_t, site = pre_frame_table(pre, ablated_id, threshold)
    pre_t = pre_t.drop(index=ablated_id)
    diameter = 2.0 * np.sqrt(float(pre_t["area0"].mean()) / np.pi)
    pre_t["distance_L0"] = pre_t["distance_lattice"] / L0
    pre_t["distance_cell_diameters"] = pre_t["distance_lattice"] / diameter
    st0 = _state_at(control_cycles, t0, threshold)
    pre_t["face_stress0"] = st0["face_stress"].reindex(pre_t.index).to_numpy()
    # Is the fork faithful? Up to the ablation the run IS the control, so the
    # pre-ablation frame's Delta must be the control's cycle at t0, cell for cell.
    # Recorded, not asserted: a nonzero value says the two runs were not the same
    # trajectory, and every "excess" is then suspect.
    both = pre_t.index.intersection(st0.index)
    fork_diff = (float(np.max(np.abs(pre_t.loc[both, "delta0"].to_numpy(float)
                                     - st0.loc[both, "delta"].to_numpy(float))))
                 if len(both) else float("nan"))
    fork_cells_differ = int(len(pre_t.index.symmetric_difference(
        st0.index.drop(ablated_id, errors="ignore"))))
    # both runs are classified from the SAME start map (the pre-ablation frame,
    # without the ablated cell, which has no end state to compare)
    fates_a = _fates_df(pre_t, ablation_cycles, t0, window, threshold)
    fates_c = _fates_df(pre_t, control_cycles, t0, window, threshold)
    end = t0 + window
    st_a, st_c = _state_at(ablation_cycles, end, threshold), _state_at(control_cycles, end, threshold)

    base = {k: v for k, v in meta.items()}
    base.update(site)
    base.update(t0=float(t0), window=float(window), L0=float(L0),
                cell_diameter=float(diameter), threshold=float(threshold),
                ablated_id=int(ablated_id), fork_max_abs_delta_diff=fork_diff,
                fork_cells_differ=fork_cells_differ)

    def per_cell(fates, kind, st_end, cycles_for_event):
        t = pre_t.join(fates, how="left")
        t["outcome"] = t["outcome"].fillna("removed")
        t["end_state"] = t["end_state"].fillna("gone")
        t["run_type"] = kind
        for c, v in base.items():
            t[c] = v
        t["delta_end"] = st_end["delta"].reindex(t.index).to_numpy()
        t["area_end"] = st_end["area"].reindex(t.index).to_numpy()
        t["n_hc_neighbours_end"] = st_end["n_hc_neighbours"].reindex(t.index).to_numpy()
        t["at_risk"] = np.where(t["start_hc"], "HC", "SC")
        return t.reset_index(drop=True)

    cells_a = per_cell(fates_a, "ablation", st_a, ablation_cycles)
    cells_c = per_cell(fates_c, "control", st_c, control_cycles)

    ev_c = {d: set(cells_c.loc[cells_c["outcome"] == d, "id"]) for d in DIRECTIONS}
    ev_a = {d: set(cells_a.loc[cells_a["outcome"] == d, "id"]) for d in DIRECTIONS}

    def event_rows(cells, direction, kind, cycles, in_other):
        sel = cells[cells["outcome"] == direction].copy()
        if sel.empty:
            return sel.assign(direction=direction)
        sel["direction"] = direction
        sel["dt_since_t0"] = sel["t_event"] - t0
        sel["in_control"] = sel["id"].isin(ev_c[direction])
        sel["in_ablation"] = sel["id"].isin(ev_a[direction])
        # the state at the moment of the event, from the cycle record
        rows = {}
        for t_ev, grp in sel.groupby("t_event"):
            s = _state_at(cycles, float(t_ev), threshold)
            for cid in grp["id"]:
                rows[cid] = s.loc[cid]
        ev = pd.DataFrame(rows).T
        sel["delta_event"] = sel["id"].map(ev["delta"])
        sel["area_event"] = sel["id"].map(ev["area"])
        sel["perimeter_event"] = sel["id"].map(ev["perimeter"])
        sel["face_stress_event"] = sel["id"].map(ev["face_stress"])
        sel["n_hc_neighbours_event"] = sel["id"].map(ev["n_hc_neighbours"])
        return sel

    parts = []
    for d in DIRECTIONS:
        a = event_rows(cells_a, d, "ablation", ablation_cycles, ev_c[d])
        a["is_excess"] = ~a["in_control"] if len(a) else a.get("in_control")
        a["event_kind"] = "ablation"
        c = event_rows(cells_c, d, "control", control_cycles, ev_a[d])
        if len(c):
            c["is_excess"] = False
            c["event_kind"] = "control"
        lost = c[~c["in_ablation"]].copy() if len(c) else c
        if len(lost):
            lost["event_kind"] = "ablation_lost"
        parts += [a, c, lost]
    events = pd.concat([p for p in parts if len(p)], ignore_index=True) \
        if any(len(p) for p in parts) else pd.DataFrame()

    def count(cells, o):
        return int((cells["outcome"] == o).sum())
    run_row = dict(base)
    run_row.update(
        n_cells_at_risk=len(cells_a), n_hc_at_risk=int(cells_a["start_hc"].sum()),
        n_sc_at_risk=int((~cells_a["start_hc"]).sum()),
        **{"ablation_%s" % o: count(cells_a, o)
           for o in ("forward", "reverse", "transient", "removed")},
        **{"control_%s" % o: count(cells_c, o)
           for o in ("forward", "reverse", "transient", "removed")},
        excess_forward=len(ev_a["forward"] - ev_c["forward"]),
        excess_reverse=len(ev_a["reverse"] - ev_c["reverse"]),
        lost_forward=len(ev_c["forward"] - ev_a["forward"]),
        lost_reverse=len(ev_c["reverse"] - ev_a["reverse"]))
    cells = pd.concat([cells_a, cells_c], ignore_index=True)
    return events, cells, pd.DataFrame([run_row])


def _fates_df(pre_t, cycles, t0, window, threshold):
    """The fate table of one run over (t0, t0 + window]. t0's own cycle is the
    pre-ablation relaxed state, its Delta unchanged by the removal (the
    lateral-inhibition step has not run), so the series starts at the next one;
    the t0 state itself is ``pre_t``'s."""
    times, ids, delta = delta_series(cycles, t0, t0 + window)
    if abs(times[-1] - (t0 + window)) > _TOL:
        raise ValueError("the run ends at %g, before t0 + window = %g"
                         % (times[-1], t0 + window))
    keep = times > t0 + _TOL
    return classify(times[keep], ids, delta[keep], pre_t["start_hc"].to_dict(),
                    threshold)
