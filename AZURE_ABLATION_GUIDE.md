# Running the HC ablation (hybrid model) on Azure

One job: for P0, ablate one randomly chosen HC at the control's t0 in the
hybrid model, record the differentiation (SC → HC) and reverse (HC → SC)
events of the next 40 time units with their distance from the ablated cell, and
compare them with the control (the un-ablated run). Done for pT = 0 and for the
best pT of the pT fit. The pT fit's guide, [AZURE_PT_FIT_GUIDE.md](AZURE_PT_FIT_GUIDE.md),
explains the VM, the disk, the code upload and the watcher; this guide only says
what is different. Read its §0–§3 first.

**It runs on the spot VM `MechFitSpot`.** A spot VM can be evicted at any time,
so the pass is a systemd unit (`ablate.service` → `ablate_spot.sh`) that starts
at boot and continues where it stopped, and a watcher on your PC
(`watch_ablate_spot.sh`) restarts the VM after an eviction and deallocates it
when the pass is done. Nothing runs in a terminal.

**Conventions.** `[LOCAL]` is Windows `cmd` on your machine; `[VM]` is bash on
the VM. **Never** upload or commit `SimulationsVM_key.pem`; never commit
csv/xlsx; never edit code on the VM while a pass runs. `*.sh` is gitignored:
the new scripts need `git add -f ablate_spot.sh watch_ablate_spot.sh`.

## 0. What this run is

- **Controls (read, never re-run).** The pT fit's own repeat-1 runs of the 10 P0
  arrays: pT = 0 in `/data/results`, the best pT in `/data/reproduce` (the
  `--reproduce` pass, §9 of the pT guide, which saves a full frame every time
  unit). Each holds its resume state at every full frame, so a copy of it can be
  resumed exactly.
- **An ablation run** is a **copy of a control folder resumed** from its last full
  frame before t0 (`run(continue_existing_run=True, ablation_time=t0, ablated_cells=[id])`).
  It continues the control's own trajectory, keeps the relaxed pre-ablation frame
  at t0, removes the cell **instantly on the signalling clock** (the cycle waits
  until the cell is gone and the tissue has relaxed again, then takes its
  lateral-inhibition step), and runs to t0 + 40. It saves a full frame every
  time unit and a `cycles.h5` row every cycle.
- **Which cell.** The HCs at t0 (Delta above `pD`, from the control's record),
  sorted by persistent `id`, in a permutation seeded by (pT, array). Slot k of
  5 takes element k − 1; a slot whose run **fails** is retried with the next
  element of its stride (at most twice). An **eviction is never a failure**.
- **Size.** 10 arrays × 5 slots × 2 pT = **100 runs**, one core each. Each is a
  copy of its control (the pre-t0 frames) plus 40 time units: expect ~100–300 MB
  a run. **Measure it in the pilot (§3)** and compare with `df -h /data`.
- **Events** are counted by the end-point rule of the fit: SC at t0 and HC at
  t0 + 40 is a differentiation; HC at t0 and SC at t0 + 40 a reverse
  differentiation, counted separately; a cell that crosses and comes back is a
  *transient* and is neither. There are no boundary cells on the periodic sheet.
- **Distances** are minimum-image centroid distances on the pre-ablation frame
  at t0, in L0 (the original initial array's mean perimeter, `l0.txt`), also in
  lattice units, cell diameters and contact hops.
- **Tables** (per run, `tables/<run>.pkl`): `events` (every fate change with its
  distance, time and state, flagged `is_excess` when the control lacks it, and
  the control's events the ablation lost), `cells` (every cell at risk with its
  outcome, for the ablation and for the control from the same site), `runs`.

## 1. Before you start

1. **The pT fit is finished and its best pT chosen**, and its `--reproduce`
   pass for that pT ended with `reproduced N of N identically; failed none;
   differ none` (keep its log: `/data/ptfit.log` or what you redirected).
2. **A committed code tree** (`git status --short` prints nothing), with
   `run_model.py`, `solvers.py`, `inner_ear_model.py`, `ablate_hybrid.py`,
   `ablation_tables.py`, `verify_controls.py` and the three spot files
   committed. The ablation reproduces a control only on code that behaves like
   the code that made it for every run that does **not** ablate: the changes
   here add an optional path (`ablation_time`) and leave the others alone, and
   the pilot (§3) proves it on the VM.
3. **Space.** `df -h /data` against §0, with the two pT passes' runs still on
   it. If it is short, download and clean the pT fit's non-control runs first
   (ask before deleting anything).
4. **The pT fit is not running**, and `ptfit.service` is disabled (§2).

## 2. Prepare the VM

[LOCAL] start it (`az vm start -g Simulations -n MechFitSpot`); [VM] disable the
pT unit, move the pT fit's code aside, and upload the committed tree as in the
pT guide §3.3 into `~/tissue_model`:

```bash
sudo systemctl disable --now ptfit
mv ~/tissue_model ~/tissue_model_ptfit
```

Then, after the upload (`CODE_COMMIT` included, the `.sh`/`.service` files with
no `\r`):

```bash
sudo cp ~/tissue_model/ablate.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable ablate
touch /data/ABLATE_ENABLED
```

## 3. The pilot (do not skip it)

It answers three questions before the 100 runs: is a fork identical to its
control up to the ablation, does the ablation complete, and what does an
eviction cost? [VM], interactively, results in a **separate** directory:

```bash
export TISSUE_RESULTS_DIR=/data/ablation_pilot
mkdir -p $TISSUE_RESULTS_DIR && cd ~/tissue_model
python verify_controls.py --mechanics mech_v3.json --pt 0 BEST \
    --results /data/results --results-for BEST=/data/reproduce \
    --reproduce-log /data/ptfit.log --out /data/verify_controls.json
python ablate_hybrid.py --controls /data/verify_controls.json \
    --mechanics mech_v3.json --arrays 0 --ablations 1 --workers 2 --tag _pilot
```

Check, in `/data/ablation_pilot/tables/`:

- `runs.fork_max_abs_delta_diff == 0.0` and `fork_cells_differ == 0` for every
  pilot run: the pre-ablation frame **is** the control's cycle at t0. Anything
  else means the fork is not the control's trajectory: stop and say so.
- `debug.log` of the run has `ablation start:` and `ablation done:` lines at the
  same LI time (the removal's mechanical time is on the second).
- The pilot's wall-clock, its folder size (`du -sh`) and the number of workers
  the VM's memory allows (370 MB each was the mechanical fit's figure).

**The eviction test.** Start the same command again with `--ablations 1`
(a new `--tag _pilot2`), `kill -9` its worker twice: once in the first minutes
(**before** the ablation: its folder is deleted and made again from the control)
and once after `ablation done:` and a later frame (it **resumes** from that
frame). Run it to the end; `cmp` the two runs' `cycles.h5` with the undisturbed
pilot's: they must be identical (`h5diff`, or compare `CycleHistory` tables).

## 4. The pass

[VM] The pass file; `BEST` is the pT, the directories are the ones above:

```bash
cat > /data/ablate_pass.conf <<'EOF'
PASS=ablate
pass_commands() {
    python -u verify_controls.py --mechanics mech_v3.json --pt 0 BEST \
        --results /data/results --results-for BEST=/data/reproduce \
        --reproduce-log /data/ptfit.log --out /data/verify_controls.json &&
    python -u ablate_hybrid.py --controls /data/verify_controls.json \
        --mechanics mech_v3.json --workers 46
}
EOF
sudo systemctl start ablate
```

[LOCAL] the watcher, detached as in the pT guide §7:

```bat
start "ablate spot watcher" /min "C:\Program Files\Git\bin\bash.exe" "%CD%\watch_ablate_spot.sh"
```

It logs to `%USERPROFILE%\ablate_spot_watch\watch.log`: `EVICTED #n`,
`RESTART_OK after N s down`, `PROGRESS pass=ablate runs=<done> …` every ~10 min,
and `PASS_DONE -- deallocating`.

**After an eviction** nothing needs doing: the VM restarts, `ablate.service`
starts the pass, `verify_controls` and `ablate_hybrid` run again and skip what is
done (`ablate_hybrid_state.jsonl` is the record), a run cut short after its
ablation resumes from its latest frame, and one cut short before it is made
again from a fresh copy. Look at it with:

```bash
python ablate_hybrid.py --controls /data/verify_controls.json --mechanics mech_v3.json --dry-run
```

which prints, per control, its 5 slots as `done`, `todo` or `exhausted`.

## 5. When it is done

1. `grep PASS_ /data/ablate.log` shows `PASS_EXIT ablate 0`; the dry run shows
   every slot `done`. An `exhausted` slot is reported, not hidden: every candidate
   cell failed. Say so; do not just rerun.
2. [VM] `python analyse_ablation_hybrid.py --results /data/ablation --out /data/ablation_analysis`
   (counts of excess and lost events, distance distributions, bootstrap
   intervals, the pT comparison), then `python plot_ablation_hybrid.py
   /data/ablation_analysis --out /data/ablation_hybrid.png`.
3. **Download** `/data/ablation` (the runs and `tables/`), `verify_controls.json`,
   `ablate_hybrid_state.jsonl`, `ablate.log`, the analysis files. One transfer of
   everything; a download cut short by an eviction is resumed (`rsync`).
4. Deallocate (the watcher does), and only then tear anything down.

## 6. Troubleshooting

| What you see | What it means |
|---|---|
| `CODE_COMMIT differs from /data/ablation/CODE_COMMIT` | The code changed between restarts of this pass. Restore the tree the pass started with. |
| `verify_controls` exits 1 | A control is missing something a fork needs: it prints which (usually a missing resume-state record, or a repeat 1 that was replaced). Nothing is run. |
| `the ablation did not complete` | The cell was still there after the relaxation cap. The run is recorded `failed` and its slot moves to its next candidate cell. |
| `fork_max_abs_delta_diff` ≠ 0 | The fork is not the control's trajectory. Stop; do not analyse. |
| `RESTART_FAILED (spot capacity?)` | As in the pT guide: the watcher keeps retrying, nothing is lost. |
