# P1: Poelwijk pilot, evolvability on a measured landscape (spec §43)

**Question:** when a model's fit is good, does its learned landscape predict evolvability beyond what the fit alone predicts?

**Data.** The complete 2^13 binary cube of Poelwijk et al. (2019), every genotype measured. The input is the hash-verified `Datasets and Data Loading/poelwijk/sources.zip`.

**Evolvability.** The expected gain of a random adaptive walk, computed exactly by dynamic programming on a held-out 1,024-genotype subcube. Walks move only to neighbors that improve brightness by more than 0.05 red-parent units.

**Score.** Spearman of the predicted vs true evolvability, plotted against fit (centered R²) and compared with a noisy-oracle curve. Points on that curve mean the landscape is explained by the fit with unstructured errors.

**Status (2026-11-27): Phase 1 complete, gate passed.**

| Predictor | Walk-gain score | Fit (centered R²) |
|---|---:|---:|
| Replicate | 0.86 | 0.93 (on the curve) |
| Pairwise ridge | 0.47 | 0.27 |
| Additive ridge | −0.54 | — |

The additive ridge inverts the evolvability ranking in the held-out epistatic region.

**Phase 2 complete** (canonical EqM-M; final EMA weights at 20k steps; one seed). Evolvability-prediction scores:

| Predictor | Walk-gain score |
|---|---:|
| `dot` combined | 0.45 |
| `direct` supervised | 0.42 |
| `direct` combined | 0.33 |
| Pairwise ridge | 0.47 |
| Replicate ceiling | 0.86 |

- **The EqM term made `direct` worse in all 5 folds.**
- `direct` vs `dot`, and every model vs pairwise ridge: ties.
- Scores vary by up to 0.3 between checkpoints, so the main study needs seeds and inner-validation checkpointing (spec §43 Phase 2 outcome).

Phase 2 commands: `--p2-smoke`, `--p2-run INDEX OUTDIR` (cluster), `--p2-analyze OUTDIR` → `p2-results.json`.

**Run:**
```
python poelwijk.py --self-test
python poelwijk.py --run
```
The run writes `p1-results.json`. `p1-results-registered.json` is the pre-amendment output.
