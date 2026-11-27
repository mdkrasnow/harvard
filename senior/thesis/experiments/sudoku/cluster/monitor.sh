#!/usr/bin/env bash
# §41 monitor. Local loop (default): polls FASRC every ${POLL:-300}s through the research-repo SSH
# ControlMaster and prints one line per change, for the Monitor tool. On the cluster,
# `monitor.sh --snapshot` prints the current state as KEY|VALUE lines (the local loop diffs them).
ROOT=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis
STALL_MIN=${STALL_MIN:-90}  # longest silent phase: an S none/FM eval, ≈ 68 min

snapshot() {
  cd "$ROOT" || exit 1
  # One scheduler call each (slurmctld is slow when busy); everything else is file reads.
  running=$(timeout 60 squeue -u "$USER" --name=s4 -h -t RUNNING -o "%i")
  timeout 60 squeue -u "$USER" --name=s4 -h -o "JOB %i|%T %R"
  timeout 60 sacct -u "$USER" --name=s4 -S 2026-11-20 -X -n -P -o JobID,State 2>/dev/null |
    awk -F'|' '$2 !~ /RUNNING|PENDING|REQUEUED/ {print "JOB " $1 "|" $2}'
  for log in logs/*.out; do
    [[ -e $log ]] || continue
    name=$(basename "$log" .out)
    echo "RESTARTS $name|$(grep -c '^START' "$log")"
    n=$(grep -cE 'Traceback|Error|NaN|nan loss|CUDA|Killed|OOM|out of memory' "$log")
    (( n > 0 )) && echo "ERRORS $name|$n $(grep -E 'Traceback|Error|NaN|CUDA|Killed|OOM|out of memory' "$log" | tail -1 | cut -c1-160)"
    if grep -qx "${name#s4-}" <<< "$running" && [[ -n $(find "$log" -mmin +"$STALL_MIN") ]]; then
      echo "STALL $name|log silent >${STALL_MIN} min"
    fi
  done
  for d in runs/*/; do [[ -f $d/DONE ]] && echo "DONE $(basename "$d")|done"; done
  "$ROOT/env/bin/python" - runs/*/evals.jsonl <<'PY' 2>&1 | tail -40
import json, os, sys
for path in sys.argv[1:]:
    try:
        r = json.loads(open(path).read().splitlines()[-1])
        v = lambda t: r[t].get("R1-dev", {}).get("r2", r[t].get("samples", {}).get("valid"))
        print("EVAL %s|step %d ema %.3f raw %.3f" % (os.path.basename(os.path.dirname(path)), r["step"], v("ema"), v("raw")))
    except Exception as error:
        print("EVAL %s|unreadable: %r" % (path, error))
PY
  gpuh=$(timeout 60 sacct -u "$USER" --name=s4 -S 2026-11-20 -D -X -n -P -o ElapsedRaw,AllocTRES 2>/dev/null |
    awk -F'|' '{g = 0; if (match($2, /gres\/gpu=[0-9]+/)) g = substr($2, RSTART+9, RLENGTH-9); s += $1*g} END {printf "%.0f", s/3600}')
  [[ -n $gpuh ]] && echo "GPUH bucket|$(( gpuh / 25 * 25 )) GPU-h used (cap 600)"
  gb=$(timeout 60 du -s --block-size=1G "$ROOT" 2>/dev/null | cut -f1)  # du can stall on a busy netscratch
  [[ -n $gb ]] && echo "DISK netscratch|$(( gb / 5 * 5 ))+ GB (cap 50)"
}

if [[ ${1:-} == --snapshot ]]; then snapshot; exit 0; fi

SSH=${SSH:-$HOME/Desktop/research-repo/scripts/cluster/ssh.sh}
STATE=${STATE:-${TMPDIR:-/tmp}/s4-monitor}
mkdir -p "$STATE"; touch "$STATE/prev"
ssh_down=0
while :; do
  if timeout 600 "$SSH" "bash $ROOT/code/experiments/sudoku/cluster/monitor.sh --snapshot" > "$STATE/cur" 2>/dev/null; then
    (( ssh_down )) && echo "SNAPSHOT OK again"
    ssh_down=0
    awk -F'|' 'NR == FNR {old[$1] = $2; next} old[$1] != $2 {print $1 ": " $2; fflush()}' "$STATE/prev" "$STATE/cur"
    awk -F'|' 'NR == FNR {cur[$1] = 1; next} !($1 in cur) && $1 ~ /^STALL/ {print $1 ": cleared"; fflush()}' "$STATE/cur" "$STATE/prev"
    # Carry forward keys a slow snapshot omitted (a timed-out squeue/du), so they don't re-fire next poll.
    awk -F'|' 'NR == FNR {seen[$1] = 1; print; next} !($1 in seen) && $1 !~ /^STALL/' "$STATE/cur" "$STATE/prev" > "$STATE/next"
    mv "$STATE/next" "$STATE/prev"
  else
    (( ssh_down )) || echo "SNAPSHOT FAILED (ssh down or cluster unresponsive >10 min; jobs keep running). If it persists: ! ~/Desktop/research-repo/scripts/cluster/ssh_bootstrap.sh"
    ssh_down=1
  fi
  sleep "${POLL:-300}"
done
