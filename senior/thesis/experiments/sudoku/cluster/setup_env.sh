#!/usr/bin/env bash
# §41 one-time environment on netscratch, so a requeued job starts in seconds (no installs).
# Run on a login node: bash setup_env.sh
set -euo pipefail
ROOT=/n/netscratch/ydu_lab/Lab/mkrasnow/thesis
module load python/3.10.13-fasrc01
mkdir -p "$ROOT"/{code,data,runs,logs}
if [[ ! -x "$ROOT/env/bin/python" ]]; then
  python -m venv "$ROOT/env"
fi
source "$ROOT/env/bin/activate"
pip install --quiet --upgrade pip
# One resolve, every version pinned (separate installs let timm/torchdiffeq pull a newer torch).
pip install --quiet torch==2.6.0 timm==1.0.15 torchdiffeq==0.2.5 numpy==1.26.4 scipy==1.15.3 pandas==2.2.1 openpyxl==3.1.5 scikit-learn==1.4.1.post1 \
  --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
python -c "import torch, timm, torchdiffeq, numpy, scipy; print('env ok', torch.__version__, torch.version.cuda, timm.__version__)"
