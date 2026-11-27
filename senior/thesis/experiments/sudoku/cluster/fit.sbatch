#!/usr/bin/env bash
# §41 run array. One task = PACK runs on one full A100 (indices into fit.S4_GRID).
# Submit: sbatch --array=0-N%8 [--export=ALL,PACK=k,MODE=run] fit.sbatch
#SBATCH --job-name=s4
#SBATCH --account=ydu_lab
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100  # any full A100 card (40 or 80 GB), never a MIG slice (feature a100-mig); peak memory ≤ 4 GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00  # short enough to backfill; a timed-out run checkpoints on SIGTERM and is resubmitted
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis/logs/%x-%A_%a.out
set -euo pipefail
ROOT=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis
PACK=${PACK:-1}
MODE=${MODE:-run}   # run | smoke
module load python/3.10.13-fasrc01
source "$ROOT/env/bin/activate"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd "$ROOT/code/experiments/sudoku"
echo "START $(date -Is) job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} restart ${SLURM_RESTART_COUNT:-0} host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
pids=()
for ((j = 0; j < PACK; j++)); do
  idx=$(( ${SLURM_ARRAY_TASK_ID:-0} * PACK + j ))
  python fit.py --s4-$MODE "$idx" "$ROOT/data" "$ROOT/runs" > >(sed -u "s/^/[$idx] /") 2>&1 &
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
