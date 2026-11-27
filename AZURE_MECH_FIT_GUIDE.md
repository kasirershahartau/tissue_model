# Running the v3 mechanical grid fit on Azure

One job, start to finish: `grid_fit_mechanics_v3.py` (coarse grid, score, fine
grid, score) on a single Azure VM, then retrieval of the results and teardown.
It replaces the old `AZURE_GUIDE.md`. The pT fit has its own guide,
[AZURE_PT_FIT_GUIDE.md](AZURE_PT_FIT_GUIDE.md).

**Conventions.** `[LOCAL]` blocks are Windows `cmd` on your machine. `[VM]`
blocks are bash on the VM. In `cmd` typed at the prompt, loop variables are
`%d`; inside a `.bat` file they must be `%%d`.

**One directory for everything.** All mechanical-fit data lives in
`D:\Kasirer\model_results\mechanical_parameters_fit` locally and in
`/data/mechanical_parameters_fit` on the VM: its own copy of the 20 initial
arrays with their LI sidecars, every run folder, the records, grids, targets,
scores and logs. `grid_fit_mechanics_v3.py` run on Windows uses the local
directory by default; on the VM `TISSUE_RESULTS_DIR` points at the other (§3.4).
The originals in `D:\Kasirer\model_results` are not used and not modified.

**Never**
- upload or commit `SimulationsVM_key.pem`;
- commit csv/xlsx files;
- edit the code on the VM while the fit runs (§6).

## 0. What this run is

| | |
|---|---|
| Fits | α̃_HC, Γ̃_SC, R_γ = Γ̃_HC/Γ̃_SC per stage (E17.5, P0), scored as in SI section 7 |
| One simulation | one pattern at one grid point: a mechanics-only base run to steady state, then a fork that ablates 4 separated HCs and stops once all 4 are removed |
| One grid | 5 × 5 × 5 points × 10 patterns × 2 stages = 2,500 simulations |
| Whole fit | coarse + fine = **5,000 simulations** |
| VM | `Standard_F48s_v2`, pay-as-you-go (not Spot), 46 workers |
| Wall-clock | **~27 h** (18–37 h) |
| Disk | ~20 MB per simulation, **~100 GB** in total, 512 GiB disk |
| RAM | ≤ 370 MB per worker, ~17 GB of 96 |
| Cost | **~$55** compute (~$100 if it ran the whole 48 h), plus the disk while it exists |

Every simulation is independent, so this fit uses every core you rent
(unlike the old `find-mech`).

## 1. Before renting anything (local)

### 1.1 The LI patterns must exist

Each of the 20 `initial_array_<rank>_for_{E17,P0}` folders in the fit
directory needs `notch_levels.npy`, `delta_levels.npy`, `repressor_levels.npy`
and `threshold.npy` (p_D), from Michal's LI-only fit on **these** extracts at
Hill exponent 5. The driver exits rather than fall back to a random delta.

They come from `best_repeat_per_morphology.json` in the fit directory
(one record per morphology: the best repeat's final N, D, R levels and its
threshold). Done on 2026-11-26:

```bat
rem copy the 20 arrays into the fit directory (once), then:
python extract_li_sidecars.py            rem checks lengths and unique_id; writes nothing
python extract_li_sidecars.py --write    rem writes the 80 files and li_sidecars_manifest.json
```

pS and pR differ per morphology; they are recorded in the manifest and are not
used by the mechanical fit.

[LOCAL] This prints nothing when all 80 files are present:

```bat
for /d %d in (D:\Kasirer\model_results\mechanical_parameters_fit\initial_array_*_for_*) do @for %f in (notch_levels.npy delta_levels.npy repressor_levels.npy threshold.npy) do @if not exist "%d\%f" echo MISSING %d\%f
```

Do not go further until it is silent.

### 1.2 Commit the code

The run must come from a committed tree, so that one hash identifies the code
that produced the fit. Re-scoring and replaying (§9) are only exact at that
commit.

```bat
git status --short
```

Must print nothing. If it does, commit first (you decide when; I do not commit
unasked).

### 1.3 Quota and tools

- **Fsv2 vCPU quota ≥ 48** in your region: Portal → Quotas → "Standard FSv2
  Family vCPUs". Request an increase if it is lower; this can take a day.
- Azure CLI installed and `az login` done. An `ssh`/`scp` client (Windows 10
  has one).
- Region: `israelcentral` was used before. It lacks `az vm auto-shutdown`,
  which is why the VM deallocates itself (§5.3).

## 2. Provision

[LOCAL]

```bat
set RG=Simulations
set LOC=israelcentral
set VM=MechFitVM

az group create -n %RG% -l %LOC%
az vm create -g %RG% -n %VM% --image Ubuntu2204 --size Standard_F48s_v2 --os-disk-size-gb 128 --data-disk-sizes-gb 512 --admin-username azureuser --generate-ssh-keys
```

Keep the `publicIpAddress` it prints. Use the real address and no angle
brackets (`cmd` reads `<` and `>` as redirection):

```bat
set IP=20.0.0.1
```

**Let the VM stop itself.** A system-assigned identity, scoped to this one VM,
lets the VM deallocate itself when the chain ends, however it ends:

```bat
for /f "usebackq delims=" %i in (`az vm identity assign -g %RG% -n %VM% --query systemAssignedIdentity -o tsv`) do set OID=%i
for /f "usebackq delims=" %i in (`az vm show -g %RG% -n %VM% --query id -o tsv`) do set VMID=%i
echo %OID%
echo %VMID%
az role assignment create --assignee-object-id %OID% --assignee-principal-type ServicePrincipal --role "Virtual Machine Contributor" --scope %VMID%
```

Both `echo`s must print a value first. If `%OID%` is empty the identity was
assigned on an earlier attempt: read it with
`az vm show -g %RG% -n %VM% --query identity.principalId -o tsv`.

> `sudo poweroff` leaves the VM *Stopped*, which **still bills compute**. Only
> `az vm deallocate` stops the meter.

## 3. Prepare the VM

[LOCAL] `ssh azureuser@%IP%`, then on the VM:

### 3.1 Mount the data disk

```bash
lsblk                                # the 512 GiB disk; usually /dev/sdc
sudo mkfs.ext4 -F /dev/sdc           # use the name lsblk showed
sudo mkdir -p /data && sudo mount /dev/sdc /data
sudo chown -R azureuser:azureuser /data
mkdir -p /data/mechanical_parameters_fit               # AFTER the mount, or the mount hides it
echo "UUID=$(sudo blkid -s UUID -o value /dev/sdc) /data ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab
df -h /data                          # ~500G available
ls -ld /data/mechanical_parameters_fit                 # owned by azureuser
```

### 3.2 Tools and the conda environment

```bash
sudo apt-get update && sudo apt-get install -y git imagemagick tmux
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/mc.sh
bash ~/mc.sh -b -p ~/miniconda
source ~/miniconda/etc/profile.d/conda.sh
conda config --add channels conda-forge
conda config --set solver libmamba
```

**Do not use `environment.yml`.** It is a Windows export (UTF-16, `win-64`
build strings, `pywin32`), and it cannot be solved on Linux. Build the
environment from the package names, at the versions in use locally:

```bash
conda create -y -n tyssue -c conda-forge python=3.10 \
    numpy=2.2 scipy pandas=2.3 matplotlib-base pytables openpyxl pytest \
    vispy ipyvolume scikit-image networkx quantities tqdm requests ipywidgets \
    numexpr pillow bqplot pythreejs traittypes ipython
```

The visualisation stack is needed even headless: importing a `tyssue.draw`
submodule imports `ipyvolume` and `vispy`. `pytables` (not `h5py`) is what
every run saves its history through. `statsmodels` and the other statistics
packages are **not** needed by this fit.

### 3.3 Upload the code (LOCAL)

Use the filtered copy, never `scp -r .`, which would carry the private key up
(and 110 MB of `.git`):

```bat
robocopy . %TEMP%\tm_upload /E /XD .git __pycache__ .idea .pytest_cache /XF *.pem /NFL /NDL /NJH /NJS
git rev-parse HEAD > %TEMP%\tm_upload\CODE_COMMIT
scp -r %TEMP%\tm_upload azureuser@%IP%:~/tissue_model
rd /s /q %TEMP%\tm_upload
```

The vendored `tyssue\src` comes with it. **The stock PyPI tyssue does not
work** with this project (`change of datatype in edge table`). Do not use
`git archive`: it ships only the last commit.

### 3.4 Environment variables (VM)

Write them into `~/.bashrc`; a tmux pane is a fresh shell and gets nothing from
an `export` typed elsewhere.

```bash
cat >> ~/.bashrc <<'EOF'
source ~/miniconda/etc/profile.d/conda.sh
export PYTHONPATH="$HOME/tissue_model:$HOME/tissue_model/tyssue/src"
export TISSUE_RESULTS_DIR=/data/mechanical_parameters_fit
export EXPERIMENTAL_DATA_DIR=$HOME/experimental
export MPLBACKEND=Agg
EOF
source ~/.bashrc
grep -c TISSUE_RESULTS_DIR ~/.bashrc     # must print 1
```

Without `TISSUE_RESULTS_DIR` on Linux the fit writes into a relative folder
literally named `D:\kasirer\model_results` on the OS disk. (On Windows the
script defaults to the local fit directory.)

### 3.5 Azure CLI on the VM, for the self-deallocation

```bash
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
az login --identity
az vm show -g Simulations -n MechFitVM --query provisioningState -o tsv    # Succeeded
```

If the last command is refused, the role assignment in §2 is missing.

## 4. Upload the inputs (LOCAL, ~1.1 GB)

```bat
rem the 20 arrays WITH their LI files (~0.2 GB); cmd does not expand wildcards for scp
for /d %d in (D:\Kasirer\model_results\mechanical_parameters_fit\initial_array_*_for_E17) do scp -r "%d" azureuser@%IP%:/data/mechanical_parameters_fit/
for /d %d in (D:\Kasirer\model_results\mechanical_parameters_fit\initial_array_*_for_P0) do scp -r "%d" azureuser@%IP%:/data/mechanical_parameters_fit/

rem the experimental data (0.9 GB)
scp -r "C:\Users\Kasirer\Phd\mouse_ear_project\papers\Dynamic lateral inhibition in the utricle\Experimental Data" azureuser@%IP%:~/experimental

rem the circular-ablation workbook (shrinkage and stress targets): it lives in the
rem sibling "Raw Data" folder, and must go INSIDE ~/experimental
scp "C:\Users\Kasirer\Phd\mouse_ear_project\papers\Dynamic lateral inhibition in the utricle\Raw Data\circular_ablation_raw_data(figure 3 +E4).xlsx" azureuser@%IP%:~/experimental/
```

Confirm, on the VM:

```bash
ls -d /data/mechanical_parameters_fit/initial_array_*_for_* | wc -l                                  # 20
ls /data/mechanical_parameters_fit/initial_array_*_for_*/{notch_levels,delta_levels,repressor_levels,threshold}.npy | wc -l   # 80
ls ~/experimental | head
```

Nothing else is needed: the fit reads no phase-1 result.

## 5. Verify before spending anything (VM, ~15 min)

```bash
conda activate tyssue && cd ~/tissue_model
```

**(a) The vendored tyssue and the HDF5 backend**

```bash
python -c "import tyssue; print(tyssue.__file__)"      # must be under ~/tissue_model/tyssue/src
python -c "import pandas as pd, numpy as np, tempfile, os; p=os.path.join(tempfile.mkdtemp(),'t.h5'); pd.DataFrame({'a':np.arange(3.0)}).to_hdf(p,key='x'); print('HDFStore ok')"
python -c "import grid_fit_mechanics_v3, mechanics_eval, post_processing; print('imports ok')"
```

A `ModuleNotFoundError` here means a package is missing from §3.2: install it
with `conda install -n tyssue -c conda-forge <name>`.

**(b) The experimental targets** — the numbers the whole score is measured against:

```bash
python -c "import mechanics_scoring as ms
for s in ('E17.5','P0'):
    print(s, {k: tuple(round(x, 4) for x in v[:2]) + (v[2],) for k, v in ms.experimental_targets(s).items()})"
```

Must print exactly:

```
E17.5 {'roundness_ratio': (1.2453, 0.0541, 3), 'ablation_ratio': (0.8142, 0.1494, 2), 'shrinkage': (0.9249, 0.005, 14), 'stress': (0.309, 0.0457, 14)}
P0 {'roundness_ratio': (1.1955, 0.0059, 3), 'ablation_ratio': (0.8659, 0.0358, 3), 'shrinkage': (0.9219, 0.0114, 14), 'stress': (0.2004, 0.0191, 14)}
```

A `FileNotFoundError` naming `circular_ablation_raw_data` means the workbook
upload in §4 was missed.

**(c) The tests** (~3.5 min; they need no results data)

```bash
python -m pytest test_periodic.py -q -k "MechanicsScoring or AblationTargets or FitOutputsSeedsAndScores or HillExponentFive or LateralInhibitionRatesFromTheSI or AblationStopsWhenTheCellsAreRemoved or MedianSpeedSteadyState or FitRunsKeepFirstAndLastFrame"
```

All must pass. The count was 49 when this was last measured, and may have
grown; only failures matter.

**(d) The resolved fit, running nothing**

```bash
python grid_fit_mechanics_v3.py --dry-run
```

It checks every pattern's sidecars and p_D, then prints, per stage:
λ_exp (0.9249 for E17.5, 0.9219 for P0); the 25 per-pair Γ̄_SC values; a line
`125 grid point(s) x 10 pattern(s); 1250 simulation(s) to run, 0 already
recorded`; and for each pattern its p_D, the 4 ablated ids, their hop
separation (≥ 5) and their HC/SC neighbour counts. The ablated HCs are taken from those
with at least one HC neighbour when four well-separated ones exist
(`prefer_hc_neighbours`), so nearly every count should be ≥ 1. A pattern with
few such HCs (P0 array 2 has only 2) still gets cells with none, and the
ablation ratio then rests on few cells.

**(e) One real simulation, end to end** (~10–15 min)

```bash
python -u grid_fit_mechanics_v3.py --stage E17.5 --initials initial_array_0_for_E17 \
    --alpha-hc 4 --r-gamma 4 --gamma-sc 0.01 --tag _smoke --workers 1
python -c "import json; r=json.loads(open('/data/mechanical_parameters_fit/grid_fit_mechanics_v3_E17.5_smoke.jsonl').readline()); print({k: r.get(k) for k in ('failed','ablated_removed','roundness_ratio','ablation_ratio','lambda_squared','stress','base_seed','ablation_seed')})"
du -sh /data/mechanical_parameters_fit/fit_*            # 2 folders, ~10 MB each
rm /data/mechanical_parameters_fit/grid_fit_mechanics_v3_*_smoke*
```

Must show `failed: False`, `ablated_removed: True`, finite observables and both
seeds. This is also the first real timing on this VM: compare with the
~520 s per simulation assumed in §0.

## 6. Never edit the tree while the fit runs

Worker pools are rebuilt every 138 tasks, so an edit reaches new workers but
not the parent, and the fit dies with `not enough values to unpack`. Edit a
copy. Finished simulations are kept, so a restart loses only the work in
flight.

## 7. Pilot: the four corners (~2 h, recommended)

The four corner (α̃_HC, R_γ) pairs at all five Γ̃_SC values, on both stages:
400 simulations. It includes the stiffest and softest corners, which are the
likeliest to stall.

```bash
tmux new -s pilot
source ~/miniconda/etc/profile.d/conda.sh; conda activate tyssue; cd ~/tissue_model
time python -u grid_fit_mechanics_v3.py --alpha-hc 2 10 --r-gamma 2 10 --tag _pilot --workers 46 2>&1 | tee /data/pilot.log
grep -c 'FAILED$' /data/pilot.log
```

Use `'FAILED$'`: one line per failed simulation (a crash also prints a
`sheet FAILED <error>` line, which a bare `FAILED` would count twice).

**It costs nothing extra.** Its run folders have the same names as the coarse
grid's corners, and finished runs are reused, so those 400 take seconds each in
§8.

**Reading its wall-clock** (the full fit is ~12.5 pilots, and the corners are
the slowest points, so this is conservative):
- **under ~3.5 h**: both grids fit in 48 h; carry on to §8;
- **over ~3.5 h**: run the coarse grid alone (the first two commands of §8),
  look at the scores, and decide on the fine grid then.

**Failures.** A run that hits the 1,500 s cap is recorded as `FAILED`, and
that pattern drops out of its point's mean. A failure here and there is
expected; one point failing on most patterns is a parameter corner that cannot
reach steady state, not a setup problem.

## 8. The real fit

```bash
tmux new -s mechfit
source ~/miniconda/etc/profile.d/conda.sh; conda activate tyssue; cd ~/tissue_model
echo "$PYTHONPATH" && echo "$TISSUE_RESULTS_DIR" && echo "$EXPERIMENTAL_DATA_DIR"
cp ~/tissue_model/CODE_COMMIT /data/mechanical_parameters_fit/       # travels with the records

{ python -u grid_fit_mechanics_v3.py --workers 46 \
  && python -u grid_fit_mechanics_v3.py --score-only \
  && python -u grid_fit_mechanics_v3.py --fine --workers 46 \
  && python -u grid_fit_mechanics_v3.py --score-only ; } 2>&1 | tee -a /data/mech_fit_v3.log ; \
  az vm deallocate -g Simulations -n MechFitVM --no-wait
```

- `--stage both` is the default: each grid runs E17.5 and then P0.
- The `&&`s stop the chain at the first failing step. The `;` before
  `az vm deallocate` makes the VM stop however the chain ends, so billing stops
  with the work. Nothing is lost: the log and records sit on the data disk.
- Detach with `ctrl-b d`, reattach with `tmux attach -t mechfit`.

**The fine grid.** `--fine` is centred on the best-ranked (E17.5, P0) pair of
the **coarse points only**, read from the records, never from the scores file.
It refuses to start until both stages' coarse grids are complete (every point ×
pattern recorded, failures included). If a resumed `--fine` would build a
different grid from the one already on disk
(`grid_fit_mechanics_v3_finegrid_<stage>.json`), it stops rather than start a
second one.

**Watch it**, from a second shell:

```bash
wc -l /data/mechanical_parameters_fit/grid_fit_mechanics_v3_E17.5.jsonl /data/mechanical_parameters_fit/grid_fit_mechanics_v3_P0.jsonl
grep -c 'FAILED$' /data/mech_fit_v3.log
df -h /data ; free -g
```

Line counts per stage file: **1,250** when its coarse grid is done, **2,500**
when its fine grid is done. Records are appended as each simulation finishes.

**Resuming** after any interruption: `az vm start -g Simulations -n MechFitVM`
(the disk remounts from fstab), then rerun the whole command above in a new
`tmux`. Recorded (point, pattern) pairs are skipped, failed ones included (a
failure is a result, not a retry). An interrupted run resumes from its folder,
or is re-run if it has no snapshot. `--fine` re-derives the same centre.

## 9. Retrieve the results (before any teardown)

Two levels; download both.

| | size | is enough to |
|---|---|---|
| (a) the records: `grid_fit_mechanics_v3_*`, the log, `CODE_COMMIT` | ~50 MB | recompute J_mech, or change the score's formula, weighting or terms |
| (b) the run folders: base and ablation run of every simulation, two frames each | ~100 GB | re-measure observables the records do not hold |

Each record holds the parameters, both seeds, the observables and the raw data
the score is computed from, so (a) is enough for the score as defined.

### 9.1 Package (VM)

```bash
cd /data/mechanical_parameters_fit
python - <<'EOF'
import glob, json, os
runs = set()
for path in glob.glob("grid_fit_mechanics_v3_*.jsonl"):
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            runs.update(x for x in (r.get("base_run"), r.get("ablation_run")) if x)
runs = sorted(r for r in runs if os.path.isdir(r))   # a crashed run may have no folder
open("/data/runs.txt", "w").write("\n".join(runs) + "\n")
print(len(runs), "run folders")                       # up to 10,000
EOF
cp /data/mech_fit_v3.log .
ls grid_fit_mechanics_v3_* mech_fit_v3.log CODE_COMMIT > /data/records.txt
tar -cf /data/mech_fit_v3_records.tar -T /data/records.txt
tar -cf /data/mech_fit_v3_runs.tar -T /data/runs.txt      # ~100 GB, 15-30 min
cd /data && sha256sum mech_fit_v3_records.tar mech_fit_v3_runs.tar > mech_fit_v3.sha256
```

### 9.2 Download and check (LOCAL)

The runs archive is ~100 GB of egress: Azure bills about $0.08/GB beyond its
free allowance (check your region), and the transfer takes hours, so use a
window you can leave open. D: has ~1.1 TB free.

```bat
set L=D:\Kasirer\model_results\mechanical_parameters_fit
mkdir "%L%"
scp azureuser@%IP%:/data/mech_fit_v3.sha256 "%L%"
scp azureuser@%IP%:/data/mech_fit_v3_records.tar "%L%"
scp azureuser@%IP%:/data/mech_fit_v3_runs.tar "%L%"
certutil -hashfile "%L%\mech_fit_v3_records.tar" SHA256
certutil -hashfile "%L%\mech_fit_v3_runs.tar" SHA256
type "%L%\mech_fit_v3.sha256"
```

Compare the two hashes with the file's lines by eye. Only then:

```bat
tar -xf "%L%\mech_fit_v3_records.tar" -C "%L%"
tar -xf "%L%\mech_fit_v3_runs.tar" -C "%L%"
del "%L%\mech_fit_v3_records.tar" "%L%\mech_fit_v3_runs.tar"
```

The archives unpack into the fit directory itself. The records overwrite the
local grid, target and score files of the same names (a local `--dry-run`
writes them); the real run's copies are the ones to keep. Never end a `cmd` path
with a backslash before a quote (`\"` is read as an escaped quote).

### 9.3 Re-score from the records (LOCAL)

From the `tissue_model` folder, checked out at the commit in `CODE_COMMIT`:

```bat
set L=D:\Kasirer\model_results\mechanical_parameters_fit
set TISSUE_RESULTS_DIR=%L%     rem optional: the script defaults to this directory on Windows
set PYTHONPATH=%CD%;%CD%\tyssue\src
set MPLBACKEND=Agg
copy "%L%\grid_fit_mechanics_v3_scores.json" "%L%\scores_from_vm.json"
conda run -n tyssue python grid_fit_mechanics_v3.py --score-only
conda run -n tyssue python -c "import json; a=json.load(open(r'%L%\scores_from_vm.json')); b=json.load(open(r'%L%\grid_fit_mechanics_v3_scores.json')); print('ranking identical' if a['ranked_pairs']==b['ranked_pairs'] else 'RANKING DIFFERS')"
```

Compare `ranked_pairs`, not the whole file. A changed score is a change to
`mechanics_scoring.py` followed by the same command.

### 9.4 Re-measure from the run folders, simulating nothing

```bat
conda run -n tyssue python grid_fit_mechanics_v3.py --re-extract
conda run -n tyssue python grid_fit_mechanics_v3.py --score-only --tag _reextract
```

It re-measures every record from its two run folders through the function the
fit scored it with, prints `identical` or the differing fields per simulation,
and exits 1 if anything differs. Failed records carry over unchanged. A new
observable is a change to `extract_model_mechanics` / `terms_from_runs`
followed by this.

### 9.5 Re-run one grid point with its recorded seeds

Every record has `base_seed` and `ablation_seed`. `--replay` re-runs one
simulation with them and prints `REPLAY IDENTICAL` (exit 0) or `REPLAY DIFFERS
in [...]` (exit 1).

The replay must run into a results dir that **does not hold the original
runs** (the seed is not in the folder name, so they would be reused). The
driver refuses that case. Replay on the VM when exact identity matters:
same-platform, same-commit replay is bit-identical; Linux → Windows has not
been tested.

[VM]

```bash
mkdir -p /data/mechanical_parameters_fit/replay
for d in /data/mechanical_parameters_fit/initial_array_*_for_*; do ln -s "$d" /data/mechanical_parameters_fit/replay/; done
# the point key of each stage's best pair
python -c "import json; p=json.load(open('/data/mechanical_parameters_fit/grid_fit_mechanics_v3_scores.json'))['ranked_pairs'][0]; print(p['E17.5']); print(p['P0'])"
# one simulation (~10 min); copy the key exactly, it is matched as a string
TISSUE_RESULTS_DIR=/data/mechanical_parameters_fit/replay python -u grid_fit_mechanics_v3.py \
    --replay "aHC=4.0000|gSC=0.01234|Rg=6.0000" --stage E17.5 \
    --initial initial_array_3_for_E17 --from /data/mechanical_parameters_fit
```

(The key above is an example.) To replay the same simulation again, first
delete its two folders (`base_run`, `ablation_run` in the record) from
`/data/mechanical_parameters_fit/replay`.

## 10. The deliverable for the pT fit

From the best (E17.5, P0) pair in `grid_fit_mechanics_v3_scores.json`, write a
JSON `{stage: {alphaHC, gammaSC, R_gamma}}` for
`pt_fit_v3.py --mechanics`. A0 is per cell, so it is not a parameter.

## 11. Tear down (only after §9 is downloaded and verified)

```bat
rem deallocate stops COMPUTE only; the disk keeps billing
az vm deallocate -g %RG% -n %VM%
rem removes the VM AND the disk
az group delete -n %RG% --yes
```

The 512 GiB disk bills until `az group delete`, whether or not the VM runs.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `change of datatype in edge table` | The stock tyssue is imported. `PYTHONPATH` must put `~/tissue_model/tyssue/src` first (§3.4); check §5a. |
| Results in a folder named `D:\kasirer\model_results` under the repo | `TISSUE_RESULTS_DIR` not set in that shell. It must be in `~/.bashrc` (§3.4). |
| `conda: command not found` in tmux | `source ~/miniconda/etc/profile.d/conda.sh` first. |
| `not enough values to unpack` mid-run | The tree was edited during the run (§6). Restore it and rerun the same command; finished runs are reused. |
| `FileNotFoundError ... circular_ablation_raw_data` | The workbook is not inside `~/experimental` (§4). |
| `ModuleNotFoundError` (vispy, tqdm, ...) | A package is missing from the env (§3.2); `conda install -n tyssue -c conda-forge <name>`. |
| Conda hangs solving | `conda config --set solver libmamba`; kill a stuck solve with `pkill -f "conda.*install"`. |
| Run died `not in index` or with an empty face | Known topology fragility at stiff corners. It is recorded as `FAILED`; many failures at one point mean that corner cannot reach steady state. |
| `scp: realpath /data/mechanical_parameters_fit/: No such file` | `/data/mechanical_parameters_fit` was created before the mount. Redo §3.1 after mounting. |
| VM gone mid-run | `az vm start -g Simulations -n MechFitVM` and rerun §8's command. |
| Disk filling | `df -h /data`; expect ~100 GB in total. If it is far above that, stop and look before it fills 512 GiB. |

## 13. Re-running with the steady-state ablation rule (2026-11-27)

`ABLATION_STOP = "steady_near"` in `grid_fit_mechanics_v3.py`: each ablation run
relaxes until the median vertex speed of the cells touching the ablated ones
is below 0.001 (4 steps in a row), and the score reads its last frame. The
first fit stopped each ablation the moment the 4 cells were gone ("removed").
The base runs are unchanged, so every finished base run is reused.

- Use a **new tag** (e.g. `--tag _ssnear`) on every command, including
  `--score-only`, `--fine` and `--dry-run`. Records, grids, targets and scores
  then go to new files and the first fit's files stay as they are.
- `--dry-run --tag _ssnear` must say `0 base run(s)` are missing for the coarse
  grid; the ablation runs are new (the folder name carries the rule).
- The fine grid is centred on the NEW best coarse pair, so its base runs mostly
  do not exist yet and are simulated too.
- Disk: about 10 MB per ablation run (first and last frame only).
