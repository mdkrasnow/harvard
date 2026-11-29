#!/usr/bin/env bash
# §47 Phase 2 analysis: refit the nulls, select each EqM run's eval step on the inner split, score.
# CPU, not GPU: potts_score pins torch to ONE thread in float64 because that is what makes the fit
# bit-reproducible (float32 + multithreaded reductions moved walk-gain by up to 0.11). Moving it to a
# GPU would change the numbers, so the partition choice is forced. sapphire is non-preemptible and
# homogeneous, so --requeue never fires and the fit cannot drift across node generations.
#SBATCH --job-name=g2sp
#SBATCH --account=ydu_lab
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis/logs/%x-%j.out
set -euo pipefail
ROOT=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis
module load python/3.10.13-fasrc01
source "$ROOT/env/bin/activate"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd "$ROOT/code/experiments/landscapes"
echo "START $(date -Is) job $SLURM_JOB_ID host $(hostname)"
python -u g1_eqm.py --p2-support-probe "$ROOT/g2-runs" "$ROOT/gb1"
echo "END $(date -Is) status $?"
