# Faithful EqM on 4×4 Sudoku

**Status (2026-11-27): S3, S4, S5 and S6 complete.**
- **S3 (small models, CPU):** faithful EqM fits better than the MLP, but its landscape stays on the fit-to-landscape curve. Its label-free models were poor generators, so that half was inconclusive.
- **S4 (canonical EqM-S on A100s, 200k steps; spec §41):**
  - Supervised landscapes sit exactly on the noisy-oracle curve: nothing beyond the fit.
  - Label-free scalar EqM (`dot`, `direct`) learns the training density (within-clue-count ρ ≈ 0.8). Its landscape therefore recovers completion-set geometry, at 55–78% of the exact density's own score.
  - Flow Matching's landscape stays at chance.
  - No arm shows structure beyond a per-board quantity.
- **S5 (solving with the S4 energies; spec §42, `solve.py`):** greedy energy-guided completion of 5,925 held-out puzzles.
  - Label-free `dot` and `direct` both rank consistent one-step additions above contradictions (AUROC ≈ 1.000), and both keep every puzzle solvable through k = 10.
  - Full solves split by size. `dot` solves 88–100% at both sizes. `direct` solves 100% at M but only 7–8% at S, failing on boards denser than any training board (k ≥ 11).
  - The registered `direct`-vs-`dot` verdict is a tie with a size interaction: no utility advantage for `direct`.
  - Post hoc diagnostic (`solve.py --diagnose`): `direct` S ranks perfectly in range. It fails only on the steps to 12–13 clues, where its energy trend breaks and it prefers rule-breaking digits. That is an extrapolation pathology of the free scalar head, not a missing constraint.
  - Local-rules solves 29%. The supervised energy (R² ≈ 1) solves 0%, because it ranks contradictions as "solved".

## Why 4×4 Sudoku

There are 288 grids, and every partial board's completion set S(b) is computable exactly as a 288-bit set. The per-board objective (solvedness, u(b) = log(288/|S(b)|)) and the pairwise relation the landscape is tested against (completion-set Jaccard) both have exact ground truth.

## History

Studies S1, S1b and S2 used an adapter with no transformer blocks (an MLP backbone with the EqM head and loss), so they are superseded. Their code, results and full write-ups are at commit `c0ce5a9`; one-line findings are in the spec's "Superseded sections". The S2 fit-to-landscape table in §39 is the reference curve for §40.

## Files

| File | Role |
|---|---|
| `../../models/eqm.py` | Canonical EqM, imported unmodified from the hash-verified archive; `python eqm.py` runs the equivalence asserts |
| `sudoku.py` | Exact objects (grids, completion sets, solvedness), symmetry orbits, orbit-disjoint pools, S2 and fresh pairs |
| `landscape.py` | Landscape instrument: d_β geodesics, stratified partial Spearman L, anchor bootstrap, Hodge potential; `python landscape.py` reproduces S2 |
| `fit.py` | Models and training: `--bench`, `--lr-check`, `--run` (Phase 3) → `fit-results.json`, `fit-states.pt` |
| `landscape_test.py` | Phase 4 → `landscape-results.json`; `--confirm` (S3b, fresh pairs) → `landscape-confirm.json` |
| `solve.py` | §42 solving test: `--self-test`, `--smoke`, `--run CKPTS DATA CACHE` → `solve-results.json` |
| `figures.py` | `fit-figure.png`, `landscape-figure.png`, `s4-figure.png`, `solve-figure.png` |
| `cluster/` | §41 GPU runs on FASRC: `setup_env.sh` (one-time env), `fit.sbatch` (preemption-safe array), `monitor.sh` (status poller), `jobs.json` (job ledger) |

S3 run order: `python ../../models/eqm.py && python landscape.py && python fit.py --run && python landscape_test.py && python landscape_test.py --confirm && python figures.py`. All runs are CPU and deterministic. The sweep takes about 10 h on 3 workers.

S4 (§41):
1. `python fit.py --s4-prepare DATA` (local, deterministic).
2. On FASRC: `bash cluster/setup_env.sh`, then `sbatch --array=0-19 cluster/fit.sbatch`.
3. Locally: `python landscape_test.py --s4-curves DATA/s4-graphs.npz`.
4. Fetch `runs/*/evals*` from the cluster, then `python landscape_test.py --dumps RUNS DATA/s4-graphs.npz`.
5. `python landscape_test.py --s4-analyze RUNS && python figures.py`.

Results are in `s4-landscape.jsonl`, `s4-curves.json`, `s4-results.json` and `s4-figure.png`. The cost was 98.5 A100-hours.

S5 (§42): `python solve.py --self-test`, then `python solve.py --run RUNS DATA CACHE` (it ran on a `gpu_test` A100, about 35 min), then `python figures.py`.
