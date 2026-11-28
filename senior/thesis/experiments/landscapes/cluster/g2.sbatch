#!/usr/bin/env bash
# §47 run array. One task = PACK runs on one full A100 (indices into g1_eqm.P2_GRID, 40 runs total).
# Production submit:  sbatch --array=0-7%8 g2.sbatch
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
# Pin packed runs round-robin across whatever GPUs this allocation actually got: torch takes
# device 0 of CUDA_VISIBLE_DEVICES, so without this a --gres=gpu:N job would idle N-1 of them.
# Identity on a single-GPU allocation, so this is correct on both partitions.
ngpu=$(nvidia-smi -L | wc -l)
pids=()
for ((j = 0; j < PACK; j++)); do
  idx=$(( ${SLURM_ARRAY_TASK_ID:-0} * PACK + j ))
  CUDA_VISIBLE_DEVICES=$(( j % ngpu )) \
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
