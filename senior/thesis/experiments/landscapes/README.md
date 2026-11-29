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

## G2 Phase 2 outcome: label-free misses the bar; the readout binds

40/40 runs trained to 20k steps (`gpu_test`, 4 MIG slices × 5 packed; analysis on `sapphire` because
`potts_score` is single-thread float64 for reproducibility). Walk-gain is Spearman ρ of predicted vs
true adaptive-walk gain over a fold's centers. Seed means, eval step picked per run on the inner split.

| Arm | mean ρ | mean r² | viability AUROC |
|---|---:|---:|---:|
| `direct` label-free | 0.129 | 0.011 | 0.653 |
| `dot` label-free | 0.077 | 0.001 | 0.643 |
| `direct` combined | **0.494** | 0.450 | 0.810 |
| `dot` combined | 0.364 | 0.582 | 0.771 |
| profile null (the bar) | 0.469 | 0.151 | 0.889 |
| pairwise ridge (§46) | 0.572 | | |

**Label-free misses 0.469 on every fold** (−0.340 `direct`, −0.392 `dot`); 8 of 40 runs, all label-free,
gave a constant predictor over the held-out cube and score ρ = 0 by the registered collapse convention.
**The result is confounded:** those arms reach AUROC 0.65 vs the null's 0.89, so they failed at their own
density objective first — this shows poor label-free *fits* give poor geometry, not that good label-free
density would. `direct` > `dot` in both objectives (+0.051 label-free, +0.130 combined), the predicted
direction, but neither margin is consistent across all five folds.

**The isotonic readout is tie-dominated and is the binding constraint.** All 160,000 Potts energies are
distinct (median gap 2.7e−5), but the readout maps a fold's 763 centers onto **49 distinct values** —
~94% of center pairs are ties. Hence: ρ is discontinuous in the energy (so the Potts null's ρ is
machine-dependent, 0.175 → 0.120 across CPUs, while its r²/AUROC hold to ±0.006); the registered noise
sweep peaks *off zero* (σ=0.25 raises ρ 0.120 → 0.349 by breaking those ties, while AUROC falls
monotonically); and weak energies collapse to one block. Paired comparisons stay valid — every arm pays
the same readout — but absolute ρ is compressed and unstable for weak predictors. Nulls are now cached
as fixed artifacts (`{potts,profile}-{fold}.npz`) instead of refit.
