#!/bin/bash
# One pT-fit pass on the SPOT VM (MechFitSpot), restartable: started at boot by
# ptfit.service, so after an eviction + restart it simply continues. Every step
# skips what is already done (finished runs are reused, an interrupted run
# resumes on its original trajectory), so starting it any number of times is safe.
#
# What the pass runs comes from /data/pt_pass.conf (AZURE_PT_FIT_GUIDE.md §7):
#     PASS=coarse                       # a name; its marker is /data/PT_PASS_DONE_<PASS>
#     pass_commands() {                 # the commands, joined with &&
#         python -u pt_fit_v3.py ... --workers 46 &&
#         python -u pt_fit_v3.py ... --score-only
#     }
# When pass_commands succeeds the marker is written; the watcher on the PC
# (watch_pt_spot.sh) sees it and deallocates the VM. With SELF_DEALLOCATE=1 in
# the conf (no watcher running) the VM deallocates itself, if its managed
# identity may.
source ~/miniconda/etc/profile.d/conda.sh
export PYTHONPATH="$HOME/tissue_model:$HOME/tissue_model/tyssue/src"
export TISSUE_RESULTS_DIR=/data/results
export EXPERIMENTAL_DATA_DIR=$HOME/experimental
export MPLBACKEND=Agg
conda activate tyssue
cd ~/tissue_model || exit 1

CONF=/data/pt_pass.conf
LOG=/data/pt_fit.log
[ -f "$CONF" ] || { echo "no $CONF: nothing to run"; exit 0; }
unset PASS
unset -f pass_commands
source "$CONF"
[ -n "$PASS" ] && declare -F pass_commands > /dev/null \
    || { echo "$CONF must set PASS and define pass_commands" | tee -a $LOG; exit 1; }
DONE=/data/PT_PASS_DONE_$PASS
[ -f "$DONE" ] && { echo "pass $PASS already done"; exit 0; }

cp -n ~/tissue_model/CODE_COMMIT /data/results/CODE_COMMIT 2>/dev/null
cmp -s ~/tissue_model/CODE_COMMIT /data/results/CODE_COMMIT \
    || { echo "CODE_COMMIT differs from /data/results/CODE_COMMIT: the code changed between passes" | tee -a $LOG; exit 1; }

date -u +"PASS_(RE)START $PASS %Y-%m-%dT%H:%M:%SZ" | tee -a $LOG
( set -o pipefail; pass_commands 2>&1 | tee -a $LOG )
rc=$?
echo "PASS_EXIT $PASS $rc" | tee -a $LOG
date -u +"PASS_END $PASS %Y-%m-%dT%H:%M:%SZ" | tee -a $LOG
if [ "$rc" -eq 0 ]; then
    touch "$DONE"
    # Only without the watcher: it would take a self-deallocation for an
    # eviction and start the VM again. With it, IT deallocates on the marker.
    if [ "${SELF_DEALLOCATE:-0}" = 1 ] && az login --identity -o none 2>/dev/null; then
        az vm deallocate -g Simulations -n MechFitSpot --no-wait -o none \
            && echo "self-deallocation requested" | tee -a $LOG
    fi
fi
exit $rc
