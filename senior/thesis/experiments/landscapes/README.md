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

## Readout sensitivity (spec §47 amendment 2, `g2-rescore.json`, job 64709400)

Rescored both nulls and all 40 runs from the cached energies under a second calibration — `linear`
(least squares of fitness on −E, inner split only) — plus the fair-instrument ridge control. No
retraining. Isotonic reproduced the primary exactly (`direct` combined 0.4941 vs 0.4944).

| | isotonic | linear |
|---|---:|---:|
| Potts null | 0.120 | **0.452** |
| profile null | **0.469** | 0.437 |
| `direct` label-free | 0.129 | 0.168 |
| `dot` label-free | 0.077 | 0.112 |
| `direct` combined | 0.494 | 0.514 |
| `dot` combined | 0.364 | 0.497 |

**The primary negative survives:** label-free misses the stronger null under both calibrations
(−0.340 isotonic, −0.284 linear) on every fold. **Everything secondary does not.**

- *Ridge control fires the pre-committed rule.* The §46 ridge loses mean **0.156 ρ** to the isotonic
  readout (0.572 → 0.416), above the 0.1 threshold, so **0.572 is withdrawn as a cross-arm benchmark**.
  On one instrument `direct` combined (0.494) *beats* ridge (0.416) by +0.078 — the opposite sign to the
  −0.077 in §47. Cached per-fold ridge predictions reproduce §46 to ≤4.2e−3, so this is the §46 quantity.
- *The null ordering inverts* (profile ≫ Potts under isotonic; Potts > profile under linear), so the
  §47 density-vs-landscape **dissociation claim is retracted** — it was a readout artifact.
- *`direct` − `dot` keeps its sign but collapses* 0.130 → 0.017 combined (7.6×); the architectural
  effect is below what 5 folds × 2 seeds resolve.
- *`linear` is not simply better:* it flips the nulls' beneficial-fraction ρ from +0.46/+0.49 to
  −0.18/−0.04. Neither calibration can be adopted by preference.

Per the registered rule, disagreement means **fix the readout before more grid time**: the power
extension to 12 folds is cancelled. The label-free confound is unaffected (AUROC is pre-calibration).

## The label-free confound is identifiability, not fit (spec §47 amendment 3, `g2-support.json`)

Job 64731505 re-read the final EMA weights of all 20 seed-0 runs and asked each energy two questions:
separate viable from dead (what §47 measured), and separate clean genotypes from the *same* genotypes
corrupted along the training path at t = 0.5 (what the transport loss rewards). Forward passes only.

| Arm | viability AUROC | clean/corrupt AUROC | ρ vs profile | ρ vs Potts |
|---|---:|---:|---:|---:|
| `direct` label-free | 0.641 | **1.000** | +0.298 | +0.205 |
| `dot` label-free | 0.640 | **1.000** | +0.310 | +0.210 |
| `direct` combined | 0.834 | 0.884 | +0.730 | +0.736 |
| `dot` combined | 0.774 | 0.951 | +0.655 | +0.682 |

**The label-free arms did not fail their objective — they solved it exactly.** Clean/corrupt AUROC is
1.000 on all ten label-free runs *individually*: every clean genotype outranks every corrupted one.
Viability is 0.64. So §47's "they failed at their own density objective first" is **retracted**.

**Why, structurally:** the corruption is Gaussian and the support is discrete, so a dead genotype is an
exact one-hot with the same norm, simplex structure and distance-to-noise as a viable one. An energy
that has learned "clean one-hot vs corrupted" is already at the loss floor; viability is a direction the
gradient never resolves. The label-free energy is identified only up to the clean/corrupt direction —
a property of the objective-support pair, not of the optimizer, size, seed or step budget. **A perfect
label-free fit still gives poor geometry here**, so a better/longer label-free run cannot clear it.

**The combined arm proves it is a trade, not a capacity limit:** supervision *costs* clean/corrupt
(1.000 → 0.884) and buys viability (0.641 → 0.834) in the same network at the same size.

**Not vacuous:** ρ ≈ +0.30 vs the profile energy says label-free recovers part of the site-marginal
structure, against +0.73 for combined.

Testing §47's original question — does a genuinely good label-free *density* give useful geometry —
needs an objective whose optimum is the density over the discrete support (discrete/masked corruption,
or a contrastive term over non-viable one-hots), not more steps of this one.

Sign note: job 64731505 negated the energy, so `g2-support.json` is the exact reflection of its output
(AUROC → 1−AUROC, ρ → −ρ); `g2-support-raw.json` keeps the job's bytes and `g1_eqm.py` is fixed. The
probe independently reproduces §47's AUROCs (0.641/0.640/0.834/0.774 vs 0.653/0.643/0.810/0.771; the
residual is final-EMA vs inner-r²-selected step).

## What labels are actually worth: the three-way ablation (spec §48, `g2-ablation.json`)

§47 reported one number — "adding labels is worth +0.365" — with three interventions inside it. §48
adds the missing `supervised` arm (same architecture, same split, same budget, fitness labels only)
and scores all 60 runs on **metrics that depend only on the ORDER of −E**: Spearman ρ and
precision@k. Those are exactly invariant to any strictly increasing calibration, so the readout
retracted in §47 amendment 2 cannot touch them — which is why 2.3/2.4 could be answered without
first fixing the readout. The eval step is picked by inner-split *Spearman*, not inner-split r²,
because r² is a function of the calibration and would smuggle the readout back in via selection.

| ρ (5 folds × 2 seeds) | `eqm_only` | `supervised` | `combined` | ridge o2 |
|---|---:|---:|---:|---:|
| `direct` | 0.279 | **0.591** | 0.540 | 0.459 |
| `dot` | 0.258 | 0.480 | 0.427 | 0.459 |

Decomposition (ρ, `direct` / `dot`): **architecture** (supervised − ridge) +0.132 / +0.021 ·
**supervision** (supervised − eqm_only) +0.311 / +0.223 · **EqM on top** (combined − supervised)
**−0.051 / −0.053**.

- **Supervision is nearly the whole effect**, and the transport term is a net *cost* once labels are
  present — negative on all 5 fold cells for both kinds (8/10 and 7/10 at fold × seed resolution).
  §47 could not see this because it had no supervised arm, so `combined` looked like evidence for the
  objective. It is not.
- **Label-free ranking gets worse the better the transport objective is optimized**: ρ 0.268 → 0.261
  → 0.248 at 5k/10k/20k steps, worse at 20k than 5k in 18/20 runs, and the selected step is 5k in
  19/20 runs. The supervised arm is the opposite — 0.461 → 0.500 → 0.536, still rising at the budget
  ceiling in 18/20 runs, so `supervision` and `architecture` above are **lower bounds**. Same 20k
  steps for every arm; each is scored at its own best checkpoint. This is amendment 3's
  identifiability argument showing up as a training dynamic: more optimization of the density
  objective actively removes ranking ability rather than leaving it flat.
- **Label-free enrichment is exactly chance**: precision@1% = 0.009 (`direct`) and 0.007 (`dot`)
  against a 0.010 baseline — lift 0.91 and 0.65 — while the Potts/profile densities reach ρ 0.47–0.80
  on the same cubes. Checkpoint 2.3 is met by the supervised and combined arms, not by label-free.
- **`direct` > `dot` on 15/15 fold × objective cells** (+0.110 supervised, +0.113 combined). This
  supersedes amendment 2's "margin collapses to 0.017, unresolved": that collapse was the readout
  moving the number. `direct` also beats pairwise ridge by +0.132 on all 5 folds with the same labels;
  `dot` does not (negative on M), so no architecture claim is made for `dot`.

Mutation-distance curve (ρ; distance 1 is empty because every fold holds out a site-39 residue):

| distance from VDGV | n | `eqm_only` | `supervised` | `combined` |
|---|---:|---:|---:|---:|
| 2 | 56 | −0.246 | 0.877 | 0.874 |
| 3 | 1,061 | +0.003 | 0.796 | 0.783 |
| 4 | 6,604 | +0.295 | 0.538 | 0.476 |

The supervised arms decay with distance and are strongest in the near shell, which is where an
adaptive walk lives. Label-free is **negative at distance 2** and positive only in the far shell,
where ρ is mostly a dead-vs-alive sort — so its aggregate 0.279 is not weak local ranking, it is no
local ranking plus a viability signal. Independent confirmation of amendment 3's identifiability
argument from a direction that probe did not test.

    python g1_eqm.py --p2-ablate OUTDIR DATA     # -> g2-ablation.json, from cached energies only

**Training-set-size curve** (supervised arm, nested subsamples; `size_curve` in the artifact):

| n_train | `direct` ρ | `direct` prec@1% | `dot` ρ | `dot` prec@1% |
|---:|---:|---:|---:|---:|
| 127,474 | 0.591 | 0.617 | 0.480 | 0.644 |
| 63,737 | 0.584 | 0.599 | 0.496 | 0.614 |
| 31,868 | 0.583 | 0.514 | 0.489 | 0.589 |

ρ is **saturated** — 4× less data costs `direct` 0.007 — while precision@1% is not (−0.103 `direct`,
−0.055 `dot`, monotone in both). 32k labels fix the global ordering; the other 95k buy resolution at
the *top*, which is the only regime a protein engineer uses. Report ρ alone and you would conclude
GB1's labels are exhausted at a quarter of the data.

`direct` at **25%** of the labels still beats pairwise ridge at 100% on all 5 folds (mean +0.124 vs
+0.132 at full data), so the architecture effect is not a data-volume artifact. Untested: how
`eqm_only`/`combined` scale with data — the transport-as-regularizer hypothesis at small n is the one
condition where `eqm_on_top` could turn positive.

## Evolvability without a readout (spec §49, `g2-evolve.json`)

§48 answered 2.3/2.4 by switching to order-only metrics. That trick does not work for evolvability,
which applies an improvement margin and so cannot be made order-invariant by choosing a different
summary. The fix is to remove the calibration's freedom instead: map the prediction onto the
inner-split fitness distribution by **quantile matching**, `p̂ = Q̂_inner(rank(p)/n)`, and keep the
physical m = 0.05 on both sides of the DP. `p̂` depends on `p` only through its order, so it is the
canonical monotone representative of `p`'s equivalence class — there is no readout left to choose —
and it carries fitness units, so the margin stays physical.

**Always report the oracle ceiling.** Scoring the true fitness as if it were a prediction gives
0.986–0.999 here. The first attempt at §49 used a global *quantile* margin instead and scored the
truth at **0.0** on 4/5 folds: GB1's fitness is so concentrated (percentiles 1/10/50/90 = 0, 0, 0.003,
0.046) that a 0.05 step spans 43% of the mass, leaving the predicted DAG edgeless. It produced
plausible-looking numbers that pointed the thesis's way, and they were pure metric degeneracy
(`g2-evolve-void.json`). `p2_evolve` now refuses to report models if the oracle drops below 0.95.

Walk-gain ρ (oracle ≈ 0.99):

| | `eqm_only` | `supervised` | `combined` | ridge o2 | profile | Potts |
|---|---:|---:|---:|---:|---:|---:|
| `direct` | 0.172 | **0.559** | 0.547 | 0.414 | 0.416 | −0.090 |
| `dot` | 0.183 | 0.526 | **0.585** | 0.414 | 0.416 | −0.090 |

- **§47's primary negative is confirmed without a readout**: label-free is below the stronger null on
  **5/5 folds for both kinds** (−0.24, −0.23). It survives discarding the instrument it was measured
  on — the strongest form the claim can take.
- **`eqm_on_top` is unresolved on evolvability**: −0.012 (`direct`), +0.059 (`dot`), signs mixed
  within both kinds, spread ≫ mean. §48's reliable −0.051 on *ranking* does not demonstrably carry
  over, so the transport term's cost looks specific to global ranking.
- **`direct` > `dot` does not transfer.** 15/15 on ranking (§48); on evolvability the means are
  −0.011/+0.034/−0.037 and none unanimous. §48's scope limit was the right one.
- **Supervision is again the mechanism** (+0.387/+0.342). `architecture` is +0.145/+0.111 but fails
  unanimity on fold M, so no architecture claim is made on evolvability.
- **Potts is anti-correlated with evolvability** (−0.090) while being the better *density* (§47 AUROC
  0.905 vs 0.889). The density-vs-landscape dissociation §47 claimed and amendment 2 retracted as an
  isotonic artifact is **reinstated**, calibration-free and stronger.

    python g1_eqm.py --p2-evolve OUTDIR DATA     # -> g2-evolve.json, cached energies only
