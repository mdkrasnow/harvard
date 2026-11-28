#!/usr/bin/env bash
# §47 Phase 2 launch: sync, smoke, submit. Run from a laptop AFTER
#   ~/Desktop/research-repo/scripts/cluster/ssh_bootstrap.sh
# has made the login node reachable (it needs 2FA, so it cannot be done from here).
#
#   bash cluster/g2_launch.sh            # sync + smoke + submit the 8-task array
#   CHECK=1 bash cluster/g2_launch.sh    # sync + smoke only, submit nothing
set -euo pipefail

ROOT=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis
HOST=mkrasnow@login.rc.fas.harvard.edu
CODE=$(cd "$(dirname "$0")/../../.." && pwd)            # .../thesis
MUTFIT=${MUTFIT:-$HOME/thesis-artifacts/gb1/Mutfit}
SSH="ssh -o ControlPath=$HOME/.ssh/cc-research-repo-%r@%h:%p"

[[ -f $MUTFIT ]] || { echo "FAIL: no Mutfit at $MUTFIT (set MUTFIT=...)" >&2; exit 1; }
$SSH -o BatchMode=yes -o ConnectTimeout=15 "$HOST" true 2>/dev/null \
  || { echo "FAIL: login node unreachable -- run ssh_bootstrap.sh first (2FA)" >&2; exit 1; }

# fit.py lives in experiments/sudoku and is imported by g1_eqm._fit(), so both dirs must go.
$SSH "$HOST" "mkdir -p $ROOT/code/experiments/{landscapes,sudoku} $ROOT/gb1 $ROOT/logs"
for d in landscapes sudoku; do
  rsync -e "$SSH" -az --include='*/' --include='*.py' --include='*.sbatch' --include='*.sh' \
        --exclude='*' "$CODE/experiments/$d/" "$HOST:$ROOT/code/experiments/$d/"
done
rsync -e "$SSH" -az "$MUTFIT" "$HOST:$ROOT/gb1/Mutfit"

# The env is the shared §41 one; create it only if this is a cold netscratch.
$SSH "$HOST" "[[ -x $ROOT/env/bin/python ]] || bash $ROOT/code/experiments/sudoku/cluster/setup_env.sh"

# Self-test on the login node is cheap and CPU-only; it asserts the Potts fit is reproducible.
$SSH "$HOST" "cd $ROOT/code/experiments/landscapes && module load python/3.10.13-fasrc01 \
  && source $ROOT/env/bin/activate && python g1_eqm.py --self-test"

if [[ -n ${CHECK:-} ]]; then
  echo "CHECK ok: synced and self-tested, nothing submitted."
  exit 0
fi

# gpu_test caps SUBMITTED jobs at 2 per user, so the smoke goes there as a single task and the
# production array goes to gpu_requeue. 40 runs at ~1 h each, 5 packed per A100 => ~40 GPU-h.
smoke=$($SSH "$HOST" "cd $ROOT/code/experiments/landscapes/cluster \
  && sbatch -p gpu_test -t 00:30:00 --array=0 --export=ALL,MODE=smoke --parsable g2.sbatch")
echo "smoke job $smoke (gpu_test); waiting"
$SSH "$HOST" "until ! squeue -j $smoke -h -o %i | grep -q .; do sleep 30; done"
if $SSH "$HOST" "grep -iE 'Traceback|Error|FAILED|assert' $ROOT/logs/g2-${smoke}_0.out"; then
  echo "FAIL: smoke errored, nothing submitted. See $ROOT/logs/g2-${smoke}_0.out" >&2
  exit 1
fi

job=$($SSH "$HOST" "cd $ROOT/code/experiments/landscapes/cluster && sbatch --array=0-7%8 --parsable g2.sbatch")
echo "SUBMITTED $job (gpu_requeue, 8 tasks x 5 runs = 40)"
echo "  watch:   $SSH $HOST squeue -u mkrasnow"
echo "  analyze: $SSH $HOST \"cd $ROOT/code/experiments/landscapes && source $ROOT/env/bin/activate \
&& python g1_eqm.py --p2-analyze $ROOT/g2-runs $ROOT/gb1\""
