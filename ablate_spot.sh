#!/bin/bash
# One HC-ablation pass on the SPOT VM (MechFitSpot), restartable: started at boot
# by ablate.service, so after an eviction + restart it simply continues. Every
# step skips what is done: a finished ablation run is kept, a run cut short after
# its ablation resumes from its latest frame, a run cut short before it is made
# again from a fresh copy of its control (ablate_hybrid.py decides which), so
# starting it any number of times is safe.
#
# The pass is the file /data/ablate_pass.conf:
#     PASS=ablate                       # a name; its marker is /data/ABLATE_PASS_DONE_<PASS>
#     pass_commands() {
#         python -u verify_controls.py --mechanics mech_v3.json --pt 0 BEST ... &&
#         python -u ablate_hybrid.py --controls ... --workers 46
#     }
# The controls are READ from /data/results (pT = 0) and /data/reproduce (the best
# pT); the ablation runs are written to /data/ablation. This is a different job
# from the pT fit and runs on newer code, so it checks the code against its OWN
# commit (CODE_COMMIT in /data/ablation), not the fit's.
#
# When pass_commands succeeds the marker is written; the watcher on the PC
# (watch_ablate_spot.sh) sees it and deallocates the VM.
source ~/miniconda/etc/profile.d/conda.sh
export PYTHONPATH="$HOME/tissue_model:$HOME/tissue_model/tyssue/src"
export TISSUE_RESULTS_DIR=/data/ablation
export EXPERIMENTAL_DATA_DIR=$HOME/experimental
export MPLBACKEND=Agg
conda activate tyssue
cd ~/tissue_model || exit 1
mkdir -p /data/ablation

CONF=/data/ablate_pass.conf
LOG=/data/ablate.log
[ -f "$CONF" ] || { echo "no $CONF: nothing to run"; exit 0; }
unset PASS
unset -f pass_commands
source "$CONF"
[ -n "$PASS" ] && declare -F pass_commands > /dev/null \
    || { echo "$CONF must set PASS and define pass_commands" | tee -a $LOG; exit 1; }
DONE=/data/ABLATE_PASS_DONE_$PASS
[ -f "$DONE" ] && { echo "pass $PASS already done"; exit 0; }

cp -n ~/tissue_model/CODE_COMMIT /data/ablation/CODE_COMMIT 2>/dev/null
cmp -s ~/tissue_model/CODE_COMMIT /data/ablation/CODE_COMMIT \
    || { echo "CODE_COMMIT differs from /data/ablation/CODE_COMMIT: the code changed between restarts of this pass" | tee -a $LOG; exit 1; }

date -u +"PASS_(RE)START $PASS %Y-%m-%dT%H:%M:%SZ" | tee -a $LOG
( set -o pipefail; pass_commands 2>&1 | tee -a $LOG )
rc=$?
echo "PASS_EXIT $PASS $rc" | tee -a $LOG
date -u +"PASS_END $PASS %Y-%m-%dT%H:%M:%SZ" | tee -a $LOG
[ "$rc" -eq 0 ] && touch "$DONE"
exit $rc
