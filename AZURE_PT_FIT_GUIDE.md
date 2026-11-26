# Running the pT fit (hybrid model, v3) on Azure

One job: `pt_fit_v3.py` simulates the full hybrid model (mechanics plus lateral
inhibition) over a list of mechanosensitivity values pT, and scores each pT
against the differentiation experiments. This guide takes it from the finished
mechanical fit to the chosen pT. The mechanical fit has its own guide,
[AZURE_MECH_FIT_GUIDE.md](AZURE_MECH_FIT_GUIDE.md); its provisioning and setup
steps are the same, and are repeated here so this guide stands alone.

**Conventions.** `[LOCAL]` is Windows `cmd` on your machine; `[VM]` is bash on
the VM. At the `cmd` prompt a loop variable is `%d`; in a `.bat` file `%%d`.

**Never** upload or commit `SimulationsVM_key.pem`; never commit csv/xlsx
files; never edit the code on the VM while a pass runs.

## 0. What this run is

- **Model.** Each cycle relaxes the mechanics, lateral inhibition frozen, to
  median vertex speed < 1e-3 for 4 steps. It then integrates the
  lateral-inhibition equations for a fixed 0.1 signalling-time units on the
  relaxed geometry. The run ends at a fixed `T_END` (provisional: 60).
- **Scoring.** Each run's initial frame t0 is the frame whose HC:HC / HC:SC
  pair composition best matches the experiments' first frames, among frames
  with t0 + 40 inside the run. Differentiation events are counted in
  [t0, t0 + 40]. The objective is score1 + score2 (J_initial + J_diff, SI
  Eq. 45), summed over both stages, with each array's repeats averaged first.
  Score 3 is recorded, not fitted.
- **Size.** One pT value = 10 arrays × 3 repeats × 2 stages = **60 runs**, one
  core each. There is no automatic refinement: you give a list of pT values,
  look at the scores, and run another list around the best. Finished runs are
  reused, so every later pass only simulates what is new.
- **Storage.** A run keeps `cycles.h5` (what the scoring reads, ~70 MB) and a
  full frame every 5 time units plus its last, for inspection and resumes.
  Budget on the order of 100–150 MB a run, i.e. under ~10 GB per pT value.
  This is an estimate; the pilot (§6) measures it.
- **Cost and wall-clock are not yet measured at v3.** The old phase-1 sweep's
  figures do not apply (different model, different run length). The pilot
  gives the seconds per run; then wall-clock per pT value is roughly
  `ceil(60 / 46) × seconds_per_run` (two waves of 46 workers).

## 1. Inputs that must exist before you rent anything

1. **The mechanical fit's result**, as a JSON `{stage: {alphaHC, gammaSC, R_gamma}}`
   from the best (E17.5, P0) pair in `grid_fit_mechanics_v3_scores.json`
   (in `D:\Kasirer\model_results\mechanical_parameters_fit`). A0 is
   per cell, so it is not in the file. Layout (the numbers are the v2
   placeholders, **not** the answer):

   ```json
   {"E17.5": {"alphaHC": 3.5,   "gammaSC": 0.0105, "R_gamma": 6.746},
    "P0":    {"alphaHC": 1.757, "gammaSC": 0.0105, "R_gamma": 3.851}}
   ```

   Save it as `mech_v3.json` in the `tissue_model` folder.
2. **The E17.5 lateral-inhibition values** pS, pR, pD at Hill exponent 5 and
   the SI rates. They are used for both stages, and pD is also each cell's
   Atoh1 half-max for the mechanics. Known so far: pS = 0.35, pR = 0.55;
   **pD is still pending**. The scoring refuses to run without `--li`.
3. **The 20 initial arrays** `initial_array_<rank>_for_{E17,P0}` in
   `D:\Kasirer\model_results`. The pT fit starts each run from the morphology
   and draws its own random initial levels, so it does **not** need the LI
   sidecar files that the mechanical fit needs.
4. **A committed code tree** (`git status --short` prints nothing). One hash
   then identifies the code behind the result, and replays are exact only at
   that commit.
5. **Fsv2 vCPU quota ≥ 48** in your region (Portal → Quotas → "Standard FSv2
   Family vCPUs"); an increase can take a day.
6. Azure CLI installed and `az login` done.

## 2. Provision

[LOCAL] Reuse the mechanical fit's VM if it still exists (it needs `/data`
mounted, the env and the variables of §3, then skip to §4). Otherwise:

```bat
set RG=Simulations
set LOC=israelcentral
set VM=PtFitVM

az group create -n %RG% -l %LOC%
az vm create -g %RG% -n %VM% --image Ubuntu2204 --size Standard_F48s_v2 --os-disk-size-gb 128 --data-disk-sizes-gb 256 --admin-username azureuser --generate-ssh-keys
set IP=20.0.0.1
```

Replace `20.0.0.1` with the `publicIpAddress` it printed, with no angle
brackets (`cmd` reads `<` and `>` as redirection). 256 GiB is plenty if the
per-run estimate holds; make it larger if the pilot says otherwise. Pay-as-you-go,
not Spot: an interrupted pass is resumable, but repeated evictions waste the
work in flight.

Let the VM stop itself (`az vm auto-shutdown` does not exist in
`israelcentral`):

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

[LOCAL] `ssh azureuser@%IP%`, then on the VM:

**3.1 Mount the data disk**

```bash
lsblk                                # the data disk; usually /dev/sdc
sudo mkfs.ext4 -F /dev/sdc           # the name lsblk showed
sudo mkdir -p /data && sudo mount /dev/sdc /data
sudo chown -R azureuser:azureuser /data
mkdir -p /data/results               # AFTER the mount, or the mount hides it
echo "UUID=$(sudo blkid -s UUID -o value /dev/sdc) /data ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab
df -h /data
```

**3.2 Tools and the conda environment**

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

**3.3 Upload the code** [LOCAL]. Use the filtered copy; plain `scp -r .` would
carry the private key and 110 MB of `.git`:

```bat
robocopy . %TEMP%\tm_upload /E /XD .git __pycache__ .idea .pytest_cache /XF *.pem /NFL /NDL /NJH /NJS
git rev-parse HEAD > %TEMP%\tm_upload\CODE_COMMIT
scp -r %TEMP%\tm_upload azureuser@%IP%:~/tissue_model
rd /s /q %TEMP%\tm_upload
```

This carries the vendored `tyssue\src` and `mech_v3.json`. The stock PyPI
tyssue does not work with this project.

**3.4 Environment variables** (VM). Write them to `~/.bashrc`; a tmux pane is a
fresh shell:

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

**3.5 Azure CLI on the VM**, for the self-deallocation:

```bash
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
az login --identity
az vm show -g Simulations -n PtFitVM --query provisioningState -o tsv    # Succeeded
```

If that is refused, the role assignment in §2 is missing. (Use the real VM
name if you reused another.)

## 4. Upload the inputs (LOCAL, ~1.1 GB)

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
python -m pytest test_periodic.py -q -k "TimeScaleSeparation or DifferentiationWindow or PtFitV3Driver or CycleRecord or HillExponentFive"
```

All selected tests must pass. If `import post_processing` complains about
`statistical_analysis`, say so: this fit is not expected to need it, and that
would be a finding, not something to work around.

The resolved plan, running nothing (use your real values; `0.35 0.55 <pD>` is
pS pR pD):

```bash
python pt_fit_v3.py --pt 0 0.06 0.08 0.10 --li 0.35 0.55 PD --mechanics mech_v3.json --dry-run
```

It prints `li {...} | window 40 | li_interval 0.1 | t_end 60 | 240 run(s)` and
the 240 run folder names (`hyb3_<array>_pT<pt>_r<repeat>_<hash>`). Check the
`li` and the run count. The hash covers the model, so changing any parameter
makes new folders rather than silently reusing old ones.

## 6. Pilot (cost, run length and t0)

The pilot is **not scored and is not the real model**: it uses placeholder
parameters (the phase-1 LI values and the v2 mechanics), pT = 0, arrays 0 and
1, one repeat, both stages: 4 runs. It tells you what you must know first.

```bash
tmux new -s pt
source ~/miniconda/etc/profile.d/conda.sh; conda activate tyssue; cd ~/tissue_model
time python -u pt_fit_v3.py --pilot --workers 4 2>&1 | tee /data/pt_pilot.log
python pt_fit_v3.py --pilot --t0-check
du -sh /data/results/hyb3_*
```

Read three things:
1. **Seconds per run** (`wall_s`, and `relax0` / `relax~` / `relaxmx`, the
   relaxation times in mechanical units). This sets the wall-clock and cost of
   the real pass, using the formula in §0. A capped relaxation means a run that
   could not relax within 100 mechanical units.
2. **Disk per run** (`du`), against the 100–150 MB estimate.
3. **`T_END`.** `--t0-check` compares each run's t0 over all frames with t0
   restricted to where the 40-unit window fits. `T_END` must exceed the latest
   t0 by 40 units; if any run reports `consistent: NO`, or its t0 is near
   `t_last − 40`, raise `--t-end` (the default 60 is provisional). A run asked
   to go further is extended in place, not restarted.

Delete the pilot afterwards; it has placeholder parameters, and the scoring
refuses to use them anyway:

```bash
rm -rf /data/results/hyb3_* /data/results/pt_fit_v3_runs_pilot.jsonl /data/results/pt_fit_v3_t0_check_pilot.json
```

## 7. The real pass

A first pass over a coarse list of pT values, **including 0 as the baseline**.
Choose the values you want (the phase-1 sweep ran 0.06–0.12); the numbers below
are an example.

```bash
tmux new -s pt            # or: tmux attach -t pt
source ~/miniconda/etc/profile.d/conda.sh; conda activate tyssue; cd ~/tissue_model
echo "$PYTHONPATH" && echo "$TISSUE_RESULTS_DIR" && echo "$EXPERIMENTAL_DATA_DIR"
cp CODE_COMMIT /data/results/

{ python -u pt_fit_v3.py --pt 0 0.06 0.08 0.10 0.12 --li 0.35 0.55 PD --mechanics mech_v3.json \
      --t-end 60 --workers 46 \
  && python -u pt_fit_v3.py --pt 0 0.06 0.08 0.10 0.12 --li 0.35 0.55 PD --mechanics mech_v3.json \
      --t-end 60 --score-only ; } 2>&1 | tee -a /data/pt_fit.log ; \
  az vm deallocate -g Simulations -n PtFitVM --no-wait
```

- Use the same `--li`, `--mechanics` and `--t-end` in the simulate and score
  commands, and on every later pass.
- `-u` keeps the log live through `tee`. `--workers 46` leaves two cores for
  the OS, the HDF5 writes and the scoring parent.
- The `;` before `az vm deallocate` stops the VM however the chain ends; the
  log and every run are on the data disk, which survives.
- Detach with `ctrl-b d`; reattach with `tmux attach -t pt`.

**Watch it** from a second shell:

```bash
grep -c '^\[pT fit\] DONE' /data/pt_fit.log
grep    '^\[pT fit\] FAILED' /data/pt_fit.log
wc -l /data/results/pt_fit_v3_runs.jsonl
df -h /data ; free -g
```

A failure is recorded and does not stop the pass (`ok: False` with the error in
`pt_fit_v3_runs.jsonl`). Several failures at one pT is a signal to look at it,
not to retry.

**Resuming** after an interruption: `az vm start -g Simulations -n PtFitVM`,
then rerun the same command in a new `tmux`. Finished runs are reused. An
interrupted run is resumed only from a frame whose resume state was saved, so
its continuation is its original trajectory.

**Scores.** `/data/results/pt_fit_v3_scores.json` holds, per pT and stage, the
J_initial / J_diff terms, `n_arrays`, `n_runs`, and the `objective`. A stage
with no finished runs is `null` and its pT's objective is `nan`.

**Refining.** Look at the objective against pT, pick a narrower list around the
minimum, and run §7's command again with it. The first pass's runs are reused.
Keep the `--tag` the same (or empty) so everything lands in one scores file; the
file is rewritten for the pT values you pass, so list them all each time if you
want one table.

## 8. Retrieve the results (before any teardown)

| | size | is enough to |
|---|---|---|
| (a) the records: `pt_fit_v3_runs*.jsonl`, `pt_fit_v3_scores*.json`, the log, `CODE_COMMIT` | small | see the scores, costs and seeds; rescore only with (b) |
| (b) the run folders `hyb3_*` | tens of GB | rescore (needs each run's `cycles.h5`), inspect frames, replay |

Rescoring needs the run folders, because the observables are read from each
run's `cycles.h5`; the records hold only inputs, seeds and timings.

[VM]

```bash
cd /data/results
ls hyb3_* -d > /data/runs.txt
cp /data/pt_fit.log .
ls pt_fit_v3_runs*.jsonl pt_fit_v3_scores*.json pt_fit.log CODE_COMMIT > /data/records.txt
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
commit; pass the same `--li`, `--mechanics`, `--t-end` and pT list):

```bat
set TISSUE_RESULTS_DIR=D:\kasirer\model_results\pt_fit_v3_vm
set PYTHONPATH=%CD%;%CD%\tyssue\src
set MPLBACKEND=Agg
conda run -n tyssue python pt_fit_v3.py --pt 0 0.06 0.08 0.10 0.12 --li 0.35 0.55 PD --mechanics mech_v3.json --score-only
```

`--score-only` reads the experimental data from `EXPERIMENTAL_DATA_DIR`, which
defaults to the local copy.

## 9. Replay one run, and full frames of the chosen pT

Every run records its seed. `--replay` re-runs it from that seed into a results
dir that does **not** hold the original (else it would be reused), then compares
the compact record and every shared full frame bit for bit. It prints
`REPLAY IDENTICAL` (exit 0) or `REPLAY DIFFERS` (exit 1). Same platform and
commit are expected to be bit-identical; Linux → Windows is untested.

`--dense` saves **every** cycle in full (it does not change the dynamics; the
replay checks that). That is how to get full frames for the chosen pT's runs.

[VM]

```bash
mkdir -p /data/replay
for d in /data/results/initial_array_*_for_*; do ln -s "$d" /data/replay/; done
NAME=hyb3_...           # a run folder name from /data/results
TISSUE_RESULTS_DIR=/data/replay python -u pt_fit_v3.py --replay "$NAME" --from /data/results --dense
```

Replay needs the same code commit and the run's record in
`pt_fit_v3_runs*.jsonl` inside `--from`. To replay the same run again, first
delete its folder from `/data/replay`.

## 10. Tear down (only after §8 is downloaded and verified)

```bat
rem deallocate stops COMPUTE only; the disk keeps billing
az vm deallocate -g %RG% -n %VM%
rem removes the VM AND the disk
az group delete -n %RG% --yes
```

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `--li and --mechanics are required outside --pilot` | Both are mandatory: the `PILOT_*` values are placeholders. |
| `ModuleNotFoundError` (vispy, tqdm, ...) | A package is missing from §3.2: `conda install -n tyssue -c conda-forge <name>`. |
| `change of datatype in edge table` | The stock tyssue is imported; check `PYTHONPATH` (§3.4, §5). |
| Output in a folder named `D:\kasirer\model_results` under the repo | `TISSUE_RESULTS_DIR` not set in that shell; it must be in `~/.bashrc`. |
| `conda: command not found` in tmux | `source ~/miniconda/etc/profile.d/conda.sh` first. |
| Scores are `null` / `nan` for a stage | No finished run has a `cycles.h5` for that (pT, stage): check `pt_fit_v3_runs.jsonl` for `ok: False` and its `error`. |
| Many runs report capped relaxations (`capped`) | The mechanics could not reach steady state within 100 mechanical units; suspect the mechanical parameters. |
| Scores jump between passes | `--li`, `--mechanics` or `--t-end` differed between passes: the folder names (hashed over the model) then differ, and old runs were not reused. |
| `--replay` refuses | `/data/replay` already holds the run, or the initial array is missing there (§9). |
| `not enough values to unpack` mid-run | The tree was edited while a pass ran. Restore it and rerun the same command. |
| Disk filling | `df -h /data`; compare with the pilot's per-run size before the next pass. |
