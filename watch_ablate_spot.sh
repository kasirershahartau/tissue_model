#!/bin/bash
# [LOCAL, Git Bash] Keeps a HC-ablation pass alive on the spot VM: restarts the VM
# after an eviction (ablate.service then continues the pass at boot), logs every
# state change, and deallocates the VM once the pass's done-marker appears.
# Detach it (AZURE_ABLATION_GUIDE.md); pause it by creating "stop" in its log
# directory. Usage:  watch_ablate_spot.sh [LOG_DIR]   (default ~/ablate_spot_watch)
#
# Every az/ssh call has a hard timeout: an ssh hanging for an hour, or az failing
# silently while management.azure.com is unreachable from this PC, both happened
# during the mechanical fit.
export MSYS_NO_PATHCONV=1
D="${1:-$HOME/ablate_spot_watch}"
mkdir -p "$D"
LOG="$D/watch.log"
SSH=/c/Windows/System32/OpenSSH/ssh.exe    # Git Bash's own ssh cannot use the Windows agent
IP=${SPOT_IP:-51.4.113.206}                 # MechFitSpotPublicIP (static)
RG=Simulations
VM=MechFitSpot
SSHOPT="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
REMOTE='PASS=$(sed -n "s/^PASS=//p" /data/ablate_pass.conf 2>/dev/null)
  [ -n "$PASS" ] && [ -f /data/ABLATE_PASS_DONE_$PASS ] && echo DONE
  printf "pass=%s runs=%s svc=%s load=%s disk=%s" "$PASS" \
    "$(cat /data/ablation/ablate_hybrid_state*.jsonl 2>/dev/null | grep -c "\"status\": \"done\"")" \
    "$(systemctl is-active ablate)" "$(cut -d" " -f1 /proc/loadavg)" \
    "$(df -h --output=avail /data | tail -1 | tr -d " ")"'
prev=""; azfail=0; evictions=0; down_since=""; n=0
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
log "WATCH_START $VM $IP (poll 120 s)"
while true; do
  [ -f "$D/stop" ] && { log "WATCH_PAUSED (stop file)"; sleep 120; continue; }
  st=$(timeout 120 az vm get-instance-view -g $RG -n $VM --query "instanceView.statuses[?starts_with(code,'PowerState')].displayStatus | [0]" -o tsv 2>/dev/null)
  if [ -z "$st" ]; then
    azfail=$((azfail+1))
    if [ $((azfail % 5)) -eq 1 ]; then
      log "AZ_QUERY_FAILED x$azfail (management.azure.com unreachable?)"
      log "SSH_CHECK $(timeout 90 $SSH $SSHOPT azureuser@$IP "$REMOTE" 2>/dev/null | tr '\n' ' ')"
    fi
    sleep 60; continue
  fi
  azfail=0
  [ "$st" != "$prev" ] && log "STATE $prev -> $st"
  case "$st" in
    "VM deallocated"|"VM stopped")
      if [ -z "$down_since" ]; then down_since=$(date +%s); evictions=$((evictions+1)); log "EVICTED #$evictions (or stopped); restarting"; fi
      if timeout 300 az vm start -g $RG -n $VM -o none 2>>"$D/watch.err"; then
        log "RESTART_OK after $(( $(date +%s) - down_since )) s down"; down_since=""
      else
        log "RESTART_FAILED (spot capacity?) -- will retry"
      fi
      ;;
    "VM running")
      n=$((n+1))
      if [ $((n % 5)) -eq 0 ]; then
        out=$(timeout 90 $SSH $SSHOPT azureuser@$IP "$REMOTE" 2>/dev/null | tr '\n' ' ')
        log "PROGRESS ${out:-no answer} evictions=$evictions"
        case "$out" in
          *DONE*) log "PASS_DONE -- deallocating"; timeout 300 az vm deallocate -g $RG -n $VM -o none
                  log "DEALLOCATED, watcher exits"; exit 0;;
          *svc=failed*|*svc=inactive*) log "WARNING service not active: $out";;
        esac
      fi
      ;;
  esac
  prev="$st"
  sleep 120
done
