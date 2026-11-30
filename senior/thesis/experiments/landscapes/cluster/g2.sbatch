#!/usr/bin/env bash
# §47/§48 run array. One task = PACK runs on one full A100 (indices into g1_eqm.P2_GRID, 100 runs).
# idx = SLURM_ARRAY_TASK_ID*PACK + j, so with PACK=5: tasks 0-7 are §47's 40 runs (committed
# evidence, do not resubmit), tasks 8-11 are §48's 20 supervised-only runs and tasks 12-19 are
# §48's training-set-size curve (supervised at 50% and 25% of the training set).
# Production submit:  sbatch --array=0-7%8 g2.sbatch      # §47
#                     sbatch --array=8-11%4 g2.sbatch     # §48 supervised-only
#                     sbatch --array=12-19%8 g2.sbatch    # §48 size curve
# The supervised arm costs no double-backward through grad E, so it measured ~13x the EqM arms'
# throughput: a PACK of 5 supervised runs finished in 17 min (job 64751188), not the ~3.7 h budgeted.
# gpu_test is NOT a fallback: its nodes carry the feature `a100-mig` and no `a100` feature at all
# (gpu:nvidia_a100_3g.20gb slices only), so --constraint=a100 below is unsatisfiable there and
# sbatch rejects any such job with "Requested node configuration is not available". Smoke tests
# therefore also run on gpu_requeue, with a short --time so they backfill quickly.
#SBATCH --job-name=g2
#SBATCH --account=ydu_lab
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100  # full A100 only, never a MIG slice
# Measured on an A100-SXM4-40GB (job 64538024, registered size (6,256)): 1.62 GB peak and
# 7.49 steps/s per run alone, i.e. 44.5 min per 20k-step run and ~30 GPU-h for all 40.
# PACK=5 therefore uses 8.1 GB of 40 GB; memory is not the binding constraint, compute is.
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# A task holds ~5 h of work (PACK runs x ~1 h), but dense atomic checkpoints + --requeue + bit-exact
# resume decouple wall-clock per ALLOCATION from total work, so the right --time is the one that
# backfills, not the one that finishes. On gpu_requeue a 6 h whole-A100 ask gets no start estimate at
# all while 2 h is placed immediately; each task simply requeues and resumes ~3 times.
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis/logs/%x-%A_%a.out
set -euo pipefail
ROOT=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis
PACK=${PACK:-5}
MODE=${MODE:-run}   # run | smoke
module load python/3.10.13-fasrc01
source "$ROOT/env/bin/activate"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd "$ROOT/code/experiments/landscapes"
echo "START $(date -Is) job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} restart ${SLURM_RESTART_COUNT:-0} host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ $MODE == smoke ]]; then
  python g1_eqm.py --p2-smoke "$ROOT/gb1"
  exit $?
fi
# Pin packed runs round-robin across the devices this allocation actually got: torch takes device 0
# of CUDA_VISIBLE_DEVICES, so without pinning a --gres=gpu:N job would idle N-1 of them.
# MIG devices CANNOT be selected by numeric index -- `CUDA_VISIBLE_DEVICES=4` on a 4-slice
# allocation reports is_available()==False -- so address them by MIG-UUID and fall back to numeric
# indices only on non-MIG hardware. `nvidia-smi -L | wc -l` is wrong here: it counts MIG sub-lines
# as well as parent GPUs (3 GPUs + 4 slices = 7), which silently routed runs to nonexistent devices.
mapfile -t DEVS < <(nvidia-smi -L | sed -n 's/.*(UUID: \(MIG-[0-9a-f-]*\)).*/\1/p')
if ((${#DEVS[@]} == 0)); then mapfile -t DEVS < <(nvidia-smi -L | sed -n 's/^GPU \([0-9][0-9]*\):.*/\1/p'); fi
echo "DEVICES ${#DEVS[@]}: ${DEVS[*]}  (SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset})"
((${#DEVS[@]} > 0)) || { echo "FATAL: no GPU devices visible"; exit 1; }
pids=()
for ((j = 0; j < PACK; j++)); do
  idx=$(( ${SLURM_ARRAY_TASK_ID:-0} * PACK + j ))
  CUDA_VISIBLE_DEVICES=${DEVS[$(( j % ${#DEVS[@]} ))]} \
    python g1_eqm.py --p2-run "$idx" "$ROOT/g2-runs" "$ROOT/gb1" > >(sed -u "s/^/[$idx] /") 2>&1 &
  pids+=($!)
done
# SLURM delivers SIGTERM (preemption) to every process in the job; each run checkpoints and exits.
trap 'kill -TERM "${pids[@]}" 2>/dev/null || true' TERM USR1
set +e  # a trapped signal interrupts `wait`; keep waiting until each run has checkpointed and exited
status=0
for pid in "${pids[@]}"; do
  while :; do
    wait "$pid"; rc=$?
    kill -0 "$pid" 2>/dev/null || break
  done
  (( rc != 0 )) && status=$rc
done
echo "END $(date -Is) status $status"
exit $status
