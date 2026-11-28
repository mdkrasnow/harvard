# G1: the GB1 evolvability instrument (spec §45–§46)

**Question:** when a model's fit is good, does its learned landscape predict evolvability beyond what the fit alone predicts? Same question as §43, on a real protein landscape an order of magnitude larger.

**Data.** Wu et al. (2016) GB1: 4 sites (39, 40, 41, 54) × 20 amino acids, `I20fit` relative to wild-type VDGV = 1. 149,361 of 160,000 genotypes measured. Missing genotypes stay missing — never imputed as dead.

**Audit first (§45).** Only 18.1% of measured genotypes have all 76 neighbors measured, and **71.4% of those sit below 1% of wild-type fitness**. 7,664 centers are usable. All scoring is therefore restricted to above-floor centers with complete neighborhoods; otherwise a model scores well by sorting dead from alive.

**Splits.** One fold per site-39 amino acid: that residue never appears in training, and its held-out region is a complete 3-site sublandscape of 8,000 genotypes (57 neighbors each). Walks never leave the held-out region.

**Status (2026-11-27): Phase 1 complete, gate passed.** 12 evaluable folds, 8,187 centers.

| Predictor | Walk-gain score | Fit (centered R²) |
|---|---:|---:|
| Noisy oracle ceiling | 0.98 | → 1 |
| Pairwise ridge | 0.56 | +0.43 |
| Additive ridge | 0.40 | +0.12 |

- Gate: curve span 0.58, gap to best baseline 0.41. Pass.
- The additive ridge falls **below** the noisy-oracle curve: noise with the same (bad) fit predicts evolvability better, and additive's best-one-step correlation is −0.05. The metric measures landscape structure, not fit.
- Phase 2 headroom is 0.41 of walk-gain score, on 8× more centers than the §43 pilot.

**Run:**
```
python audit.py --fetch DIR && python audit.py --gb1 DIR   # -> audit-gb1.json
python gb1.py --self-test
python gb1.py --run DIR                                     # -> g1-results.json
```
`DIR` holds the `Mutfit` table; `load` asserts the published 149,361 count, pinning provenance.

## G2 (spec §47): label-free, nulls in place

"Label-free" for a protein is a density over the **support of viable genotypes** (measured, ≥ 1% of wild-type) — the analogue of the Sudoku arm's density over valid grids, so the regime is *viability known, fitness unknown*. The external-MSA alternative is arithmetically dead: Pfam PF01378 holds 24 proteins / 52 domain matches, which cannot identify 2,480 couplings.

**Nulls given the same one bit per genotype** (5 folds, cross-residue penalty selection, deterministic float64 fits):

| Null | Params | Walk-gain | Calibrated R² | Viability AUROC | Cross-residue log-lik |
|---|---:|---:|---:|---:|---:|
| Profile (independent sites) | 80 | **0.469** | 0.151 | 0.888 | 0.525 |
| Potts (pairwise) | 2,480 | 0.175 | 0.164 | 0.905 | 0.635 |

Potts wins the density objective on 5/5 folds and loses evolvability on 5/5, by 0.293. Cause is structural, not tuning (the penalty sits at the grid floor either way): on a held-out site-39 residue every coupling touching site 39 has zero likelihood gradient and is pinned to 0, and `h₀[ℓ]` is constant over the cube, so the two predictors differ *only* by the 40/41/54 couplings — averaged over 19 site-39 contexts, in a landscape whose site-39 epistasis is the point. A context-averaged coupling transfers worse than no coupling. Likelihood and landscape geometry disagree with opposite signs on every fold, inside the baseline.

The EqM arms' bar is the stronger null, **0.469**; the supervised reference is the pairwise ridge at 0.562, ceiling 0.976.

**Run:**
```
python g1_eqm.py --self-test
python g1_eqm.py --nulls DIR [SAVEDIR]        # -> g2-nulls.json
python g1_eqm.py --p2-smoke DIR
sbatch --array=0-7%8 cluster/g2.sbatch         # 40 runs, 5 packed per A100
python g1_eqm.py --p2-analyze OUTDIR DIR
```
