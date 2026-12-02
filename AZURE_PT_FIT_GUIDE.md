# Running the pT fit (hybrid model, v3) on Azure

One job: `pt_fit_v3.py` simulates the full hybrid model (mechanics plus lateral
inhibition) over a list of mechanosensitivity values pT, and scores each pT
against the differentiation experiments. This guide takes it from the finished
mechanical fit to the chosen pT. The mechanical fit has its own guide,
[AZURE_MECH_FIT_GUIDE.md](AZURE_MECH_FIT_GUIDE.md); its provisioning and setup
steps are the same, and are repeated here so this guide stands alone.

**It runs on the spot VM `MechFitSpot`**, the one the Γ̃ mechanical fit
finished on (about a fifth of the on-demand price). A spot VM can be evicted at
any time, so no pass runs in a terminal: each pass is a systemd unit
(`ptfit.service` → `pt_fit_spot.sh`) that starts at boot and continues where it
stopped, and a watcher on your PC (`watch_pt_spot.sh`) restarts the VM after an
eviction and deallocates it when the pass is done. The Γ̃ fit ran this way
through 3 evictions in 46 h.

**Conventions.** `[LOCAL]` is Windows `cmd` on your machine; `[VM]` is bash on
the VM. At the `cmd` prompt a loop variable is `%d`; in a `.bat` file `%%d`.

**Never** upload or commit `SimulationsVM_key.pem`; never commit csv/xlsx
files; never edit the code on the VM while a pass runs.

## 0. What this run is

- **Model.** Each cycle relaxes the mechanics, lateral inhibition frozen, to
  median vertex speed < 1e-3 for 4 steps. It then integrates the
  lateral-inhibition equations for a fixed 0.1 signalling-time units on the
  relaxed geometry. The run ends at a fixed `T_END` = **55** (the pT = 0
  pass put the latest t0 at 9.3, and 9.3 + 40 = 49.3; its runs went to 60 and
  are scored to 55).
- **Parameters.** The lateral-inhibition values are fixed in the code
  (`FIT_LI`: pS 0.35, pR 0.55, pD 0.47165) and are the **same for both
  stages**; E17.5 and P0 differ only in their initial arrays and mechanics.
- **Scoring.** Each run's initial frame t0 is the frame whose HC:HC / HC:SC
  pair composition best matches the experiments' first frames, among frames
  with t0 + 40 inside the run (SI Eq. 33). A cell **differentiated** only if
  it is an SC at t0 and an HC at t0 + 40; switching and switching back does not
  count. Reverse differentiation (HC at t0, SC at t0 + 40) is reported
  separately and is in no score. The objective is score1 + score2 (J_initial +
  J_diff, SI Eq. 45) summed over both stages, with each array's repeats
  averaged first; **one pT serves both stages**. A stage gets **+1e6 once** if
  any of its arrays shows no differentiation in all of its repeats. Score 3 is
  recorded, not fitted. Every run is scored up to `--t-end` only.
- **Repeats.** Every (array, pT) is scored on exactly 3 runs that reached
  `--t-end`. A failed run is replaced by repeat 4, 5, 6 (at most three
  replacements), and the scoring takes the first three finished in order.
  Seeds are derived from (stage, array, repeat), **not** from pT: every pT
  starts from the same initial levels (common random numbers).
- **Size.** One pT value = 10 arrays × 3 repeats × 2 stages = **60 runs**, one
  core each. The pT grid is **arithmetic**: a coarse pass of equally spaced
  values (`--pt-grid`), then a fine pass at 10× the resolution around the best
  coarse value (`--fine-around`). Finished runs are reused, so every later
  pass only simulates what is new. **The chosen coarse grid is pT = 0.004 …
  0.011 in steps of 0.001** (`--pt-grid 0.004 0.011 8`: 8 values, 480 runs),
  wider than the script's proposal (0.00484 … 0.00677): the two stages'
  stresses differ about twofold, so the proposal barely gated E17.5.
- **Storage.** A run keeps `cycles.h5` (what the scoring reads, ~70 MB) and a
  full frame every 5 time units plus its last, for inspection and resumes:
  on the order of 100–150 MB a run, under ~10 GB per pT value. pT = 0 runs
  keep a full frame **every time unit** (~300 MB a run), and so does the
  reproduction of the best pT (§9).
- **The pT = 0 baseline is run locally first** (60 runs), before any VM: it
  measures seconds and disk per run, sets `T_END`, and gives the stress
  distributions that choose the coarse grid (`pt_stress_by_class.py`).
  Wall-clock per pT value on the VM is then roughly
  `ceil(60 / 46) × seconds_per_run` (two waves of 46 workers).

## 1. Inputs that must exist before you rent anything

1. **The mechanical fit's result**, the best (E17.5, P0) pair as a JSON
   `{stage: {alphaHC, gammaTilde, R_gamma}}` (in
   `D:\kasirer\model_results\mechanical_parameters_fit`). `gammaTilde` is the
   dimensionless Γ̃_SC; each array runs at gammaSC = Γ̃ L0² of that array,
   exactly as in the fit. A file with a raw `gammaSC` instead is used as it is.
   Other fields (J, χ², a mean gammaSC beside `gammaTilde`) are ignored. A0 is
   per cell, so it is not in the file. Layout (illustrative numbers, **not** the
   answer):

   ```json
   {"E17.5": {"alphaHC": 11.0, "gammaTilde": 0.0025, "R_gamma": 8.5},
    "P0":    {"alphaHC": 4.5,  "gammaTilde": 0.0017, "R_gamma": 5.0}}
   ```

   Save it as `mech_v3.json` in the `tissue_model` folder. Its sha256 goes into
   `pt_fit_v3_invocations.jsonl` with every pass. **The Γ̃ fit's file is
   `mech_v3_gn_best_pair.json`** (sha256 `f3f5c2e0fe62342a…`), made from
   `mech_v3_gn_best_pair_raw.json`: E17.5 (17.5, 0.00339624, 10), P0 (6.25,
   0.00217483, 5). Its Γ̃ L0² reproduces the fit's gammaSC on all 20 patterns.
2. **The lateral-inhibition values** need no input: `FIT_LI` in
   `pt_fit_v3.py` holds pS 0.35, pR 0.55, pD 0.47165 (Hill exponent 5, the SI
   rates), the same for both stages; pD is also each cell's Atoh1 half-max for
   the mechanics. `--li` overrides them, with a warning.
3. **The 20 initial arrays** `initial_array_<rank>_for_{E17,P0}` in
   `D:\kasirer\model_results`. The pT fit starts each run from the morphology
   and draws its own random initial levels, U(0, 0.01), so it does **not** need
   the LI sidecar files that the mechanical fit needs.
4. **The local pT = 0 pass** (60 runs, scored) and the coarse grid it gives
   (`python pt_stress_by_class.py`, §7).
5. **A committed code tree** (`git status --short` prints nothing). One hash
   then identifies the code behind the result, and replays are exact only at
   that commit.
6. **Spot (low-priority) vCPU quota ≥ 48** in your region (Portal → Quotas →
   "Total Regional Low-priority vCPUs"; it was 350 for the Γ̃ fit).
7. Azure CLI installed and `az login` done.

## 2. Provision

[LOCAL] **Reuse the spot VM `MechFitSpot`** (deallocated; Standard_F48s_v2,
Spot with eviction policy *Deallocate* and no price cap, ~$0.45/h; `/data`
mounted from fstab; conda env built):

```bat
set RG=Simulations
set VM=MechFitSpot
set IP=51.4.113.206
az vm start -g %RG% -n %VM%
```

The IP is the static `MechFitSpotPublicIP`; it does not change between starts
or evictions. **Deallocate it after every step** (`az vm deallocate -g %RG% -n
%VM%`), and before asking anything that leaves it idle.

- **It is the only VM.** The on-demand `MechFitVM` was deleted on 2026-12-01
  (3 evictions in the Γ̃ fit's 46 h did not justify a fallback); there is no
  on-demand fallback.
- **`/data` is the 512 GiB data disk**, cleaned on 2026-12-01 (~0.4 GB used):
  it keeps the 20 `initial_array_*_for_*` folders and the mechanical fits'
  summary files; every run folder was downloaded and verified first, then
  removed. Ask before deleting anything else there. Check `df -h /data`
  against the pass's size (§0) before every pass.
- **The mechanical fit's unit `mechfit.service`** is still installed and
  enabled; it is gated off by `/data/FIT_GN_DONE`. §3.5 disables it.
- **`~/tissue_model` holds the Γ̃ fit's code**; §3.3 moves it aside.

Only if the VM is gone, create a new spot VM:

```bat
set LOC=israelcentral
az group create -n %RG% -l %LOC%
az vm create -g %RG% -n %VM% --image Ubuntu2204 --size Standard_F48s_v2 --priority Spot --eviction-policy Deallocate --max-price -1 --public-ip-sku Standard --os-disk-size-gb 128 --data-disk-sizes-gb 256 --admin-username azureuser --generate-ssh-keys
```

and set `IP` to the `publicIpAddress` it printed, with no angle brackets (`cmd`
reads `<` and `>` as redirection). 256 GiB is plenty if the per-run estimate
holds; make it larger if the local pT = 0 pass says otherwise. Then do all of §3.

Optionally let the VM stop itself when no watcher runs (`SELF_DEALLOCATE=1`
in the pass conf, §7; `az vm auto-shutdown` does not exist in
`israelcentral`). The watcher (§7) makes this unnecessary:

```bat
for /f "usebackq delims=" %i in (`az vm identity assign -g %RG% -n %VM% --query systemAssignedIdentity -o tsv`) do set OID=%i
for /f "usebackq delims=" %i in (`az vm show -g %RG% -n %VM% --query id -o tsv`) do set VMID=%i
echo %OID%
echo %VMID%
az role assignment create --assignee-object-id %OID% --assignee-principal-type ServicePrincipal --role "Virtual Machine Contributor" --scope %VMID%
```

Both `echo`s must print a value. If `%OID%` is empty, read the identity with
`az vm show -g %RG% -n %VM% --query identity.principalId -o tsv`.

> `sudo poweroff` leaves the VM *Stopped*, which still bills compute. Only
> `az vm deallocate` stops the meter.

## 3. Prepare the VM

[LOCAL] `ssh azureuser@%IP%`, then on the VM. Use Windows' own
`C:\Windows\System32\OpenSSH\ssh.exe`/`scp.exe` (Git Bash's ssh cannot use the
Windows ssh-agent).

**On `MechFitSpot`, 3.1 and 3.2 are already done**: check `df -h /data` shows
the 512 GiB disk and `conda env list` shows `tyssue`, then go to §3.3.

**3.1 Mount the data disk** (a new VM only)

```bash
lsblk                                # the data disk; usually /dev/sdc
sudo mkfs.ext4 -F /dev/sdc           # the name lsblk showed
sudo mkdir -p /data && sudo mount /dev/sdc /data
sudo chown -R azureuser:azureuser /data
mkdir -p /data/results               # AFTER the mount, or the mount hides it
echo "UUID=$(sudo blkid -s UUID -o value /dev/sdc) /data ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab
df -h /data
```

**3.2 Tools and the conda environment** (a new VM only)

```bash
sudo apt-get update && sudo apt-get install -y git imagemagick tmux
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/mc.sh
bash ~/mc.sh -b -p ~/miniconda
source ~/miniconda/etc/profile.d/conda.sh
conda config --add channels conda-forge
conda config --set solver libmamba
conda create -y -n tyssue -c conda-forge python=3.10 \
    numpy=2.2 scipy pandas=2.3 matplotlib-base pytables openpyxl pytest \
    vispy ipyvolume scikit-image networkx quantities tqdm requests ipywidgets \
    numexpr pillow bqplot pythreejs traittypes ipython
```

Do not use `environment.yml`: it is a Windows export and cannot be solved on
Linux. `pytables` (not `h5py`) is what every run saves its history through, and
the visualisation stack is needed even headless (`tyssue.draw` imports it).
`statsmodels` is not needed by this fit.

**3.3 Upload the code** [LOCAL]. First, on the VM, move the Γ̃ fit's code
aside (keep it: it is what made the mechanical fit's runs):

```bash
mv ~/tissue_model ~/tissue_model_gn
```

Then upload the committed tree. Use the filtered copy; plain `scp -r .` would
carry the private key and 110 MB of `.git`:

```bat
robocopy . %TEMP%\tm_upload /E /XD .git __pycache__ .idea .pytest_cache /XF *.pem /NFL /NDL /NJH /NJS
git rev-parse HEAD > %TEMP%\tm_upload\CODE_COMMIT
scp -r %TEMP%\tm_upload azureuser@%IP%:~/tissue_model
rd /s /q %TEMP%\tm_upload
```

This carries the vendored `tyssue\src`, `mech_v3.json` and the spot files
(`pt_fit_spot.sh`, `ptfit.service`). The stock PyPI tyssue does not work with
this project. `.gitattributes` keeps the `.sh`/`.service` files LF in a
Windows checkout; on the VM, `grep -c $'\r' ~/tissue_model/pt_fit_spot.sh
~/tissue_model/ptfit.service` must print 0 for both (else `sed -i 's/\r$//'`
them).

**3.4 Environment variables** (VM), for the interactive checks of §5–§6 (the
pass itself sets its own in `pt_fit_spot.sh`). On `MechFitSpot` first look:
`grep -n 'conda.sh\|PYTHONPATH\|TISSUE_RESULTS_DIR\|EXPERIMENTAL_DATA_DIR\|MPLBACKEND' ~/.bashrc`;
add only what is missing, so each appears once. On a new VM write them all:

```bash
cat >> ~/.bashrc <<'EOF'
source ~/miniconda/etc/profile.d/conda.sh
export PYTHONPATH="$HOME/tissue_model:$HOME/tissue_model/tyssue/src"
export TISSUE_RESULTS_DIR=/data/results
export EXPERIMENTAL_DATA_DIR=$HOME/experimental
export MPLBACKEND=Agg
EOF
source ~/.bashrc
grep -c TISSUE_RESULTS_DIR ~/.bashrc     # must print 1
```

**3.5 The restartable unit** (VM). Retire the mechanical fit's unit and
install the pT one, **enabled but idle**: it starts only once `/data/PT_FIT_ENABLED`
and `/data/pt_pass.conf` exist (§7), so the setup boots of §5–§6 run nothing.

```bash
sudo systemctl disable --now mechfit
sudo cp ~/tissue_model/ptfit.service /etc/systemd/system/ptfit.service
sudo systemctl daemon-reload
sudo systemctl enable ptfit
systemctl is-enabled ptfit mechfit       # enabled, disabled
ls /data/PT_FIT_ENABLED /data/pt_pass.conf   # both absent until §7
```

Re-copy the unit (and `daemon-reload`) whenever a new code upload changes it.

Optional, only for `SELF_DEALLOCATE=1`: the Azure CLI on the VM with a
managed identity allowed to deallocate it (`curl -sL
https://aka.ms/InstallAzureCLIDeb | sudo bash`, the role assignment above,
then `az login --identity` and `az vm show -g Simulations -n MechFitSpot
--query provisioningState -o tsv` prints `Succeeded`).

## 4. Upload the inputs (LOCAL, ~1.1 GB)

**On `MechFitSpot` both are already there**: the 20 initial arrays the
mechanical fit ran from are on `/data` (find them with `ls -d
/data/*/initial_array_*_for_*`), and the experimental data is in
`~/experimental`. Copy the arrays into place instead of uploading:
`mkdir -p /data/results && cp -r /data/*/initial_array_*_for_* /data/results/`.
On a new VM upload them:

```bat
for /d %d in (D:\Kasirer\model_results\initial_array_*_for_E17) do scp -r "%d" azureuser@%IP%:/data/results/
for /d %d in (D:\Kasirer\model_results\initial_array_*_for_P0) do scp -r "%d" azureuser@%IP%:/data/results/
scp -r "C:\Users\Kasirer\Phd\mouse_ear_project\papers\Dynamic lateral inhibition in the utricle\Experimental Data" azureuser@%IP%:~/experimental
```

On the VM, confirm `ls -d /data/results/initial_array_*_for_* | wc -l` prints 20.

## 5. Verify before spending anything (VM)

```bash
conda activate tyssue && cd ~/tissue_model
python -c "import tyssue; print(tyssue.__file__)"          # under ~/tissue_model/tyssue/src
python -c "import pt_fit_v3, post_processing; print('imports ok')"
python -m pytest test_periodic.py -q -k "TimeScaleSeparation or DifferentiationWindow or PtFitV3Driver or PtStressByClass or CycleRecord or HillExponentFive"
```

All selected tests must pass. If `import post_processing` complains about
`statistical_analysis`, say so: this fit is not expected to need it, and that
would be a finding, not something to work around.

The resolved plan, running nothing (the chosen coarse grid, §0):

```bash
python pt_fit_v3.py --pt-grid 0.004 0.011 8 --mechanics mech_v3.json --t-end 55 --dry-run
```

It prints `li {'pS': 0.35, 'pR': 0.55, 'pD': 0.47165} | pT [...] | window 40 |
li_interval 0.1 | t_end 55 | 480 run(s)`, each stage's mechanics, and the 480
run folder names (`hyb3_<array>_pT<pt>_r<repeat>_<hash>`) with their seeds.
Check the `li`, the pT list, the mechanics and the run count. The hash covers
the model, so changing any parameter makes new folders rather than silently
reusing old ones.

## 6. Cross-platform check (one local pT = 0 run replayed on the VM)

The cost, run length and t0 come from the local pT = 0 pass, so there is no
VM pilot. What the VM must show first is that it reproduces a local run. Upload
one local pT = 0 run folder and the local `pt_fit_v3_runs.jsonl` into
`/data/local_pt0`, then:

```bash
mkdir -p /data/replay
for d in /data/results/initial_array_*_for_*; do ln -s "$d" /data/replay/; done
NAME=hyb3_...           # the uploaded run's folder name
TISSUE_RESULTS_DIR=/data/replay python -u pt_fit_v3.py --replay "$NAME" --from /data/local_pt0
```

- `REPLAY IDENTICAL`: Windows and Linux agree bit for bit. The local pT = 0
  runs can be uploaded into `/data/results` and reused as the pT = 0 point.
- `REPLAY DIFFERS`: run pT = 0 on the VM too (add `0` to the first pass), so
  every point the fit compares comes from one platform. Record which.

An eviction during the replay (one run, interactive) just loses it: after the
restart delete `/data/replay/$NAME` and run it again. Delete `/data/replay` and
`/data/local_pt0` afterwards, and deallocate.

## 7. The real pass

**Choosing the coarse grid** (locally, after the pT = 0 pass is scored):

```bat
conda run -n tyssue python pt_stress_by_class.py
```

It splits every cell of the pT = 0 runs' scoring windows into SC0 (no HC
neighbour), SC1, SC2+ and HC, prints each class's dimensionless-stress
percentiles per stage and pooled, says whether the classes are ordered
SC0 < SC1 < SC2+ < HC, and proposes **10 equally spaced pT from SC0's 10th
percentile to SC1's median** (pooled, since one pT serves both stages), with
the mean gate (the fraction of Delta production kept) of every class at every
grid value. The aim is a pT that holds down SC0 only. The user approves the
grid before the pass (chosen: 0.004 … 0.011 by 0.001, §0); `--grid` tabulates the gate on any other list.

**How a pass runs on the spot VM.** A pass is the file `/data/pt_pass.conf`:
a name `PASS` and a function `pass_commands` holding the commands (joined with
`&&`). `ptfit.service` runs `pt_fit_spot.sh` at every boot; it reads the conf,
exits at once if `/data/PT_PASS_DONE_<PASS>` exists, and otherwise runs (or
continues) the pass, appending to `/data/pt_fit.log`. Success writes the
marker. Nothing in it depends on a terminal, so an eviction loses only the work
in flight: finished runs are reused and an interrupted run resumes on its
original trajectory. The script refuses to start if `CODE_COMMIT` differs from
the one the first pass copied into `/data/results` (the code changed between
passes).

**The coarse pass** (8 values, 480 runs). [VM] write the conf, enable, start:

```bash
cat > /data/pt_pass.conf <<'EOF'
PASS=coarse
pass_commands() {
    python -u pt_fit_v3.py --pt-grid 0.004 0.011 8 --mechanics mech_v3.json \
        --t-end 55 --workers 46 &&
    python -u pt_fit_v3.py --pt-grid 0.004 0.011 8 --mechanics mech_v3.json \
        --t-end 55 --score-only
}
EOF
touch /data/PT_FIT_ENABLED
sudo systemctl start ptfit
systemctl is-active ptfit && tail -3 /data/pt_fit.log    # active, PASS_(RE)START coarse
```

Then [LOCAL] start the watcher detached (Git Bash on the PC; it must keep
running for the whole pass, so it is detached from any terminal):

```bat
start "pt spot watcher" /min "C:\Program Files\Git\bin\bash.exe" "%CD%\watch_pt_spot.sh"
```

(from the `tissue_model` folder; it runs in its own minimised window, which
outlives the `cmd` you started it from; leave that window open). It logs to `%USERPROFILE%\pt_spot_watch\watch.log`:
`STATE`, `EVICTED #n`, `RESTART_OK after N s down`, every ~10 min a
`PROGRESS pass=… runs=… svc=… load=… disk=…`, and at the end `PASS_DONE --
deallocating` / `DEALLOCATED, watcher exits`. If the PC restarts, start it
again. To stop the VM on purpose mid-pass, first create `stop` in that folder
(else the watcher takes it for an eviction and restarts it).

Add pT = 0 to the score with `--pt 0 ...` only if §6 said the local runs
were reused or pT = 0 was run here.

**The fine pass.** With BEST the coarse pass's best pT and STEP its spacing
(0.001): 10× the resolution over BEST ± STEP/2, i.e. BEST and 10
new values (another 600 runs; BEST is reused). Start the VM, then:

```bash
cat > /data/pt_pass.conf <<'EOF'
PASS=fine
pass_commands() {
    python -u pt_fit_v3.py --fine-around BEST STEP --mechanics mech_v3.json \
        --t-end 55 --workers 46 &&
    python -u pt_fit_v3.py --fine-around BEST STEP --mechanics mech_v3.json \
        --t-end 55 --score-only --tag _fine
}
EOF
sudo systemctl start ptfit
```

and start the watcher again (it exited after the coarse pass).

If BEST is the first or last coarse value, extend the coarse grid in that
direction before refining (a new `PASS` name, e.g. `coarse2`).

- Use the same `--mechanics` and `--t-end` in the simulate and score
  commands, and on every later pass.
- `--workers 46` leaves two cores for the OS, the HDF5 writes and the scoring
  parent.
- A `PASS` name is used once: its marker makes every later boot skip it. To
  re-run a pass, delete its marker.
- Without the watcher (PC off for the night), add `SELF_DEALLOCATE=1` to the
  conf (needs the optional part of §3.5): the VM then deallocates itself when
  the pass ends, but an eviction is not restarted until you start the VM.

**Watch it** [VM]:

```bash
systemctl status ptfit --no-pager | head -5
journalctl -u ptfit --since today | tail          # starts, restarts, exits
grep -E 'PASS_|FIT_' /data/pt_fit.log             # (re)starts and the end
grep -c '^\[pT fit\] DONE' /data/pt_fit.log
grep    '^\[pT fit\] FAILED' /data/pt_fit.log
wc -l /data/results/pt_fit_v3_runs.jsonl
df -h /data ; free -g
```

A failure is recorded and does not stop the pass (`ok: False` with the error in
`pt_fit_v3_runs.jsonl`). After the pass, every (array, pT) short of three
finished runs gets a replacement repeat (`[pT fit] N replacement repeat(s)`),
up to three; a point still short is printed as `INCOMPLETE`. A run that
crashes is deterministic (its seed is fixed), so retrying it is pointless; the
replacement is a new repeat. Several failures at one pT is a signal to look at
it.

**Resuming** after an eviction is automatic: the watcher restarts the VM and
`ptfit.service` continues the pass. By hand: `az vm start -g Simulations -n
MechFitSpot`; the unit starts by itself at boot. Finished runs are reused. An
interrupted run is resumed only from a frame whose resume state was saved, so
its continuation is its original trajectory. A line of
`pt_fit_v3_runs.jsonl` cut short by the eviction is skipped by every reader.

**Scores.** `/data/results/pt_fit_v3_scores<tag>.json` holds, per pT and stage:
the J_initial / J_diff terms, `J` (their sum plus the penalty), `penalty`
and `arrays_without_differentiation`, `complete` and `incomplete_arrays`,
`per_array` (its scored runs and their forward and reverse counts),
`forward_total` / `reverse_total`, `n_arrays`, `n_runs`; and per pT the
`objective` (the stages' J summed) and `complete`. A stage with no finished
runs is `null` and its pT's objective is `nan`. Compare only `complete`
points: a different repeat count changes the scores.

## 8. Retrieve the results (before any teardown)

| | size | is enough to |
|---|---|---|
| (a) the records: `pt_fit_v3_runs*.jsonl`, `pt_fit_v3_scores*.json`, `pt_fit_v3_invocations*.jsonl`, the log, `CODE_COMMIT` | small | see the scores, costs and seeds; rescore only with (b) |
| (b) the run folders `hyb3_*` | tens of GB | rescore (needs each run's `cycles.h5`), inspect frames, replay |

Rescoring needs the run folders, because the observables are read from each
run's `cycles.h5`; the records hold only inputs, seeds and timings.

On the spot VM an eviction can cut the packing or a download short: the
`sha256` check below catches it; re-run the step that was cut. For tens of GB,
split the runs tar into parts and download them in parallel, as the Γ̃ fit's
`runs_gn.tar.part_*` were (each part's sha256 verified before unpacking).

[VM]

```bash
cd /data/results
ls hyb3_* -d > /data/runs.txt
cp /data/pt_fit.log .
ls pt_fit_v3_runs*.jsonl pt_fit_v3_scores*.json pt_fit_v3_invocations*.jsonl pt_fit.log CODE_COMMIT > /data/records.txt
tar -cf /data/pt_fit_records.tar -T /data/records.txt
tar -cf /data/pt_fit_runs.tar -T /data/runs.txt
cd /data && sha256sum pt_fit_records.tar pt_fit_runs.tar > pt_fit.sha256
du -h pt_fit_runs.tar
```

[LOCAL] Egress is billed (about $0.08/GB beyond the free allowance; check your
region) and large transfers take hours. If you only need the chosen pT, tar just
its folders (their names contain `_pT<value>_`).

```bat
set L=D:\kasirer\model_results\pt_fit_v3_vm
mkdir "%L%"
scp azureuser@%IP%:/data/pt_fit.sha256 "%L%"
scp azureuser@%IP%:/data/pt_fit_records.tar "%L%"
scp azureuser@%IP%:/data/pt_fit_runs.tar "%L%"
certutil -hashfile "%L%\pt_fit_records.tar" SHA256
certutil -hashfile "%L%\pt_fit_runs.tar" SHA256
type "%L%\pt_fit.sha256"
```

Compare the hashes with the file's lines by eye, then:

```bat
tar -xf "%L%\pt_fit_records.tar" -C "%L%"
tar -xf "%L%\pt_fit_runs.tar" -C "%L%"
del "%L%\pt_fit_records.tar" "%L%\pt_fit_runs.tar"
```

**Rescore locally** (from the `tissue_model` folder at the `CODE_COMMIT`
commit; pass the same `--mechanics`, `--t-end` and pT list):

```bat
set TISSUE_RESULTS_DIR=D:\kasirer\model_results\pt_fit_v3_vm
set PYTHONPATH=%CD%;%CD%\tyssue\src
set MPLBACKEND=Agg
conda run -n tyssue python pt_fit_v3.py --pt-grid 0.004 0.011 8 --mechanics mech_v3.json --t-end 55 --score-only
```

`--score-only` reads the experimental data from `EXPERIMENTAL_DATA_DIR`, which
defaults to the local copy.

## 9. Replay one run, and reproduce the chosen pT

Every run records its seed. `--replay` re-runs it from that seed into a results
dir that does **not** hold the original (else it would be reused), then compares
the compact record and every shared full frame bit for bit. It prints
`REPLAY IDENTICAL` (exit 0) or `REPLAY DIFFERS` (exit 1). Same platform and
commit are expected to be bit-identical; §6 tests Windows → Linux.

`--save-interval X` saves a full frame every X (a whole number of 0.1 cycles),
`--dense` every cycle; neither changes the dynamics (the replay checks that).

**Reproducing the best pT.** Its runs must end up with the same data as the
pT = 0 runs: a full frame every time unit. `--reproduce PT` re-runs every run
that pT was **scored** on (from the scores file in `--from`), into the current
results dir, with a full frame every time unit, and checks each against its
original. Run it on the platform that made the runs, unless §6 found the two
platforms identical. About 60 × 300 MB = ~18 GB.

[VM]

```bash
mkdir -p /data/reproduce
for d in /data/results/initial_array_*_for_*; do ln -s "$d" /data/reproduce/; done
cat > /data/pt_pass.conf <<'EOF'
PASS=reproduce
pass_commands() {
    TISSUE_RESULTS_DIR=/data/reproduce python -u pt_fit_v3.py --reproduce BEST \
        --from /data/results --workers 46 --tag _fine
}
EOF
sudo systemctl start ptfit
```

(drop `--tag _fine` if BEST came from the coarse scores), and start the
watcher. Like a pass it survives evictions: `--reproduce` resumes its own
partial runs in `/data/reproduce` instead of refusing them. It ends with
`reproduced N of N identically; failed none; differ none`; anything else
exits non-zero, so the marker is not written and the unit retries (at most 3
times an hour): read the log rather than letting it loop. For
one run: `--replay "$NAME" --from /data/results [--save-interval 1]`. Replay
needs the same code commit and the run's record in `pt_fit_v3_runs*.jsonl`
inside `--from`. To replay a run again, first delete its folder from the
target dir.

## 10. Tear down (only after §8 is downloaded and verified)

```bat
rem deallocate stops COMPUTE only; the disks and static IPs keep billing
az vm deallocate -g %RG% -n %VM%
```

[VM, before that] `rm /data/PT_FIT_ENABLED` and `sudo systemctl disable
ptfit`, so a later boot runs nothing.

**Do not `az group delete`**: the group also holds the OS disk, the 512 GiB
data disk with the initial arrays and the mechanical fits' summaries, the
static IP and the shared NSG. Delete resources one by one, and only after the user has confirmed
the backups of everything on `/data` and asked for it.

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `--mechanics is required` | Pass the best-pair JSON (§1.1); the lateral-inhibition values are built in. |
| `... was made with seed S, not this repeat's T` | The folder predates the derived seeds (or came from elsewhere). It is not this repeat: move it away, do not reuse it. |
| `INCOMPLETE ... array(s) ...` in the scores | An (array, pT) has fewer than 3 finished runs after three replacements. Do not rank that pT against complete ones; look at the errors. |
| `WARNING: lateral-inhibition values ... differ from FIT_LI` | `--li` was given. Drop it unless the change is intended. |
| `ModuleNotFoundError` (vispy, tqdm, ...) | A package is missing from §3.2: `conda install -n tyssue -c conda-forge <name>`. |
| `change of datatype in edge table` | The stock tyssue is imported; check `PYTHONPATH` (§3.4, §5). |
| Output in a folder named `D:\kasirer\model_results` under the repo | `TISSUE_RESULTS_DIR` not set in that shell; it must be in `~/.bashrc`. |
| `conda: command not found` in an ssh shell | `source ~/miniconda/etc/profile.d/conda.sh` first. |
| Scores are `null` / `nan` for a stage | No finished run has a `cycles.h5` for that (pT, stage): check `pt_fit_v3_runs.jsonl` for `ok: False` and its `error`. |
| Many runs report capped relaxations (`capped`) | The mechanics could not reach steady state within 100 mechanical units; suspect the mechanical parameters. |
| Scores jump between passes | `--li`, `--mechanics` or `--t-end` differed between passes: the folder names (hashed over the model) then differ, and old runs were not reused; or the scoring end moved. |
| `--replay` / `--reproduce` refuses | The target dir already holds the run, or the initial array is missing there (§9). |
| `not enough values to unpack` mid-run | The tree was edited while a pass ran. Restore it and rerun the same command. |
| Disk filling | `df -h /data`; compare with the local pT = 0 pass's per-run size before the next pass. |
| Watcher log: `EVICTED #n`, then `RESTART_OK` | Normal on spot; the unit continues the pass at boot. Check `grep PASS_ /data/pt_fit.log` shows a new `PASS_(RE)START`. |
| `RESTART_FAILED (spot capacity?)` for hours | Spot capacity is gone in the region (never seen in the Γ̃ fit). There is no on-demand VM: wait, the watcher keeps retrying; nothing is lost, the pass continues once the VM starts. |
| `AZ_QUERY_FAILED` in the watcher log | This PC cannot reach management.azure.com (it happened for ~4 h during the Γ̃ fit); the VM may be fine (`SSH_CHECK` lines say so), but an eviction will not be restarted until az works again. |
| `svc=failed` / `journalctl -u ptfit` shows 3 quick restarts | The pass fails deterministically (conf error, `CODE_COMMIT differs …`, a bug); systemd gives up after 3 starts an hour. Read `/data/pt_fit.log`, fix, `sudo systemctl reset-failed ptfit && sudo systemctl start ptfit`. |
| A run that was in flight at an eviction fails on resume with an HDF5 error | The kill left its `cycles.h5` or archive unreadable. Delete that run's folder and restart the unit: its seed is fixed, so it re-runs from scratch onto the same trajectory (no replacement repeat needed). |
| `$'\r': command not found` from `pt_fit_spot.sh` | CRLF endings: `sed -i 's/\r$//' ~/tissue_model/pt_fit_spot.sh ~/tissue_model/ptfit.service` (§3.3). |
| The VM starts by itself after you deallocated it | The watcher is still running: create `stop` in its log folder, or end it. |
