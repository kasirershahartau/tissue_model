"""The per-cycle record of a time-scale-separated run: everything the
differentiation scoring reads, at every lateral-inhibition cycle, in a few
tens of MB instead of a full frame (~5 MB) per cycle.

``cycles.h5`` beside ``history.hf5`` holds two tables, one row per cell (or
contact) per cycle, each with a ``time`` column:

  cells     id, notch_level, delta_level, repressor_level, atoh_level,
            area, perimeter, face_stress
  contacts  id_a, id_b, length    (every non-zero entry of the contact
                                   matrix, both directions)

A row is written for every cycle, on the RELAXED tissue, just before that
cycle's lateral-inhibition step -- the state a cycle frame of the archive
holds. ``face_stress`` is ``InnerEarModel.get_face_stress`` over the
lateral-inhibition model's stress effectors, in lattice units and NOT
normalised: the mechanosensitivity gate divides it by
``LateralInhibitionModel.stress_scale()`` -- L0 in phase 1, alpha_SC L0^4 with
``dimensionless_stress`` (every pT fit v3 run). L0 is in the run's l0.txt.

:class:`CycleHistory` reads the file back behind the two calls the scoring
makes on a history -- ``time_stamps`` and ``retrieve(t)`` -- and each
retrieved frame offers what the scoring reads from a sheet: ``face_df``, an
``edge_df`` that marks no cell as boundary (the sheets are periodic), and
``get_contact_matrix()`` indexed by row position. So
``compare_full_model_differentiation_to_experiments`` runs on it unchanged.
"""
import logging
import os

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CYCLES_FILE = "cycles.h5"
CELL_COLUMNS = ("notch_level", "delta_level", "repressor_level", "atoh_level",
                "area", "perimeter")
_TOL = 1e-9


def cycles_path(history_file):
    """``<dir>/cycles.h5`` beside ``<dir>/history.hf5`` (None for None)."""
    if not history_file:
        return None
    return os.path.join(os.path.dirname(os.fspath(history_file)), CYCLES_FILE)


def _frame_tables(t, sheet, face_stress=None):
    fd = sheet.face_df
    cells = pd.DataFrame({"time": np.full(len(fd), float(t)),
                          "id": fd["id"].to_numpy(np.int64)})
    for c in CELL_COLUMNS:
        cells[c] = (fd[c].to_numpy(np.float64) if c in fd.columns
                    else np.full(len(fd), np.nan))
    cells["face_stress"] = (np.full(len(fd), np.nan) if face_stress is None
                            else np.asarray(face_stress, np.float64))
    # contact matrix in ROW order: it is indexed by unique_id, which within one
    # frame is the row position (see VirtualSheet.get_contact_matrix)
    uids = fd["unique_id"].to_numpy(int)
    m = np.asarray(sheet.get_contact_matrix())[np.ix_(uids, uids)]
    i, j = np.nonzero(m)
    ids = cells["id"].to_numpy()
    contacts = pd.DataFrame({"time": np.full(i.size, float(t)),
                             "id_a": ids[i], "id_b": ids[j],
                             "length": m[i, j].astype(np.float64)})
    return cells, contacts


class CycleWriter:
    """Appends one cycle at a time. A fresh run deletes any old file; a resume
    keeps the rows up to ``resume_time`` and drops the abandoned tail, and a
    cycle written again at an existing time replaces the earlier rows (as
    ``HistoryHdf5.record`` does), so a resume never duplicates a cycle."""

    def __init__(self, path, resume_time=None):
        self.path = path
        self.last_t = None
        if resume_time is None:
            if os.path.isfile(path):
                os.remove(path)
        elif os.path.isfile(path):
            with pd.HDFStore(path, "a") as store:
                for key in ("cells", "contacts"):
                    if key in store:
                        store.remove(key, where="time > %r" % (float(resume_time) + _TOL))
                if "cells" in store:
                    t = store.select_column("cells", "time")
                    self.last_t = float(t.max()) if len(t) else None

    def write(self, t, inner):
        sheet = inner.sheet
        stress = None
        lim = getattr(inner, "lateral_inhibition_model", None)
        if lim is not None and getattr(lim, "stress_effectors", None):
            try:
                stress = inner.get_face_stress(lim.stress_effectors)
            except Exception as exc:                       # noqa: BLE001
                log.debug("face stress not recorded at t=%g: %s", t, exc)
        cells, contacts = _frame_tables(t, sheet, stress)
        with pd.HDFStore(self.path, "a", complevel=5, complib="blosc") as store:
            if self.last_t is not None and float(t) <= self.last_t + _TOL:
                for key in ("cells", "contacts"):
                    if key in store:
                        store.remove(key, where="time >= %r" % (float(t) - _TOL))
            store.append("cells", cells, data_columns=["time"], index=False)
            store.append("contacts", contacts, data_columns=["time"], index=False)
        self.last_t = float(t)


def write_from_history(history, path, sheet_hook=None):
    """Build a ``cycles.h5`` from a full archive, one row set per frame -- for
    checking the record against runs that saved every cycle, and for
    converting them. Face stress is not available from a frame (it needs the
    model), so that column is NaN."""
    if os.path.isfile(path):
        os.remove(path)
    with pd.HDFStore(path, "a", complevel=5, complib="blosc") as store:
        for t in np.unique(history.time_stamps):
            sheet = history.retrieve(t)
            sheet.arrange_sheet_from_history()
            if sheet_hook is not None:
                sheet_hook(sheet)
            cells, contacts = _frame_tables(t, sheet)
            store.append("cells", cells, data_columns=["time"], index=False)
            store.append("contacts", contacts, data_columns=["time"], index=False)


class _Frame:
    """What the scoring reads from one retrieved sheet."""

    def __init__(self, cells, contacts):
        cells = cells.reset_index(drop=True)
        self.face_df = cells.drop(columns=["time"]).copy()
        self.face_df["unique_id"] = np.arange(len(self.face_df))
        # no unpaired edge: find_non_boundary_cells keeps every cell, as on the
        # periodic sheet itself
        self.edge_df = pd.DataFrame({"face": np.zeros(1, int),
                                     "opposite": np.zeros(1, int)})
        pos = pd.Series(np.arange(len(cells)), index=cells["id"].to_numpy())
        n = len(cells)
        m = np.zeros((n, n))
        m[pos.loc[contacts["id_a"].to_numpy()].to_numpy(),
          pos.loc[contacts["id_b"].to_numpy()].to_numpy()] = contacts["length"].to_numpy()
        self._m = m

    def arrange_sheet_from_history(self):
        pass

    def get_contact_matrix(self):
        return self._m


class CycleHistory:
    """A ``cycles.h5`` read back as the scoring sees a history."""

    def __init__(self, path):
        self.path = path
        with pd.HDFStore(path, "r") as store:
            self._cells = store.select("cells")
            self._contacts = store.select("contacts")
        self.time_stamps = np.unique(self._cells["time"].to_numpy())
        self._cells_by_t = {t: g for t, g in self._cells.groupby("time", sort=True)}
        self._contacts_by_t = {t: g for t, g in self._contacts.groupby("time", sort=True)}

    def _key(self, t):
        ts = self.time_stamps
        k = int(np.argmin(np.abs(ts - float(t))))
        if abs(ts[k] - float(t)) > 1e-6 * max(1.0, abs(float(t))):
            raise KeyError("no cycle at t=%r in %s" % (t, self.path))
        return ts[k]

    def retrieve(self, t):
        k = self._key(t)
        return _Frame(self._cells_by_t[k],
                      self._contacts_by_t.get(k, self._contacts.iloc[:0]))


def load_cycle_history(name, results_dir=None):
    from history_io import RESULTS_DIR
    return CycleHistory(os.path.join(results_dir or RESULTS_DIR, name, CYCLES_FILE))
