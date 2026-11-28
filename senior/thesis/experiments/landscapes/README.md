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
