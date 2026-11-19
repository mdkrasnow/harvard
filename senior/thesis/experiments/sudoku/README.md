# S1 — Objective vs. landscape on 4×4 Sudoku

**Status (2026-11-17): executed.** S1-V passed; S1-N failed; S1-D is not evaluable. S1-G failed, but post hoc it proved unattainable for continuous, untied predictions (tie ceiling ρ = 0.748; exact-tie predictors could reach 1); see the §37 erratum. Outcome and interpretation: spec §37 "executed outcome".

**S1b (2026-11-18, spec §38; `s1b.py`, `s1b_figure.py` → `s1b-results.json`, `s1b-figure.png`).** Free baseline: untrained networks score ≈ 0 on average (±0.1 per network). S1's shuffled fits lie inside that band, so S1-N's failure is the architecture prior. A clue-count energy alone scores +0.30 (ID) and +0.49 (shift; above the oracle). Dose–response: landscape quality rises with objective R² (Spearman 0.91 ID / 0.81 shift across fits). Registered decoupling (D-2) passes only on the sparse split, where clue count dominates the instrument. A successor must partial out the clue-count landscape on fresh pairs.

**S2 (2026-11-19, spec §39; `s2.py`, `s2_figure.py` → `s2-results.json`, `s2-distances.npz`, `s2-figure.png`).** Fresh, equal-clue, compatible pairs make any clue-count energy score exactly 0 (proved and asserted). The oracle passes on ordinary boards (0.34) and is negative on sparse ones. Trained landscapes rise with objective fit (Spearman 0.83) to about 35–39% of the oracle, on one curve across kinds and seeds. No objective-matched pair differs (D-2 unsupported). Reading: the landscape is coupled to the objective and bounded by it. The open test is whether rule-learning models sit above this curve.

Code: `s1.py`. The authoritative frozen protocol is **§37 of `documentation/Informed Thesis Plan/experimental-specification.md`**; this file explains it.

1. `python s1.py --tune` runs blinded tuning on a validation split, never on evaluation pairs. It writes `s1-tuning.json`.
2. `python s1.py` runs the full run of 42 fits and writes `s1-results.npz`.
3. `python analyze.py` writes `s1-figure.png`.

`--smoke` exercises any path quickly and writes nothing. No step overwrites completed evidence.

## Goal

Test whether a Scalar EqM energy trained on a **per-board objective** gives a landscape whose **geometry** recovers a **pairwise relation** that was never in the loss: the similarity of the boards' completion sets. The relation must be recovered beyond what (i) input-space distance and (ii) the per-board objective itself already explain.

## Why 4×4

There are exactly 288 grids and 15,802,049 consistent partial boards. Every completion set S(b) is computed exactly, as a 288-bit set. Ground truth involves no sampling or solver approximation. At 9×9, S(b) is intractable for sparse boards.

## Definitions

| Object | Definition |
|---|---|
| Board b | b ∈ {0,…,4}^16, where 0 means blank. Equivalently, a partial assignment (a set of (cell, digit) pairs). |
| Completion set | S(b) = {g ∈ 𝒢 : g_i = b_i for all i with b_i ≠ 0}, with \|𝒢\| = 288. b is consistent iff S(b) ≠ ∅. |
| Completion complex | 𝒦 = the consistent boards, ordered by inclusion. 𝒦 is down-closed (a simplicial complex whose facets are the 288 grids). Moves are its cover relations: add or erase one clue. |
| Training objective | Solvedness u(b) = log(288/\|S(b)\|), standardized on training boards. The supervised loss is `(E(b)+u)^2`, so low energy means more solved. This is the existing `protein_loss` with u in the role of brightness. |
| **Closeness (ground truth)** | **d_C(b,b′) = 1 − \|S(b)∩S(b′)\| / \|S(b)∪S(b′)\|**, the Jaccard distance, which is a metric. |
| Input distance | h(b,b′) = \|b △ b′\| over assignment sets (a changed digit counts 2). Because 𝒦 is down-closed, h equals the unweighted geodesic in 𝒦 via the meet b∧b′. `s1.py` asserts this. |
| Landscape distance | d_β(b,b′) = the shortest path in the subgraph of 𝒦 that uses only assignments from b ∪ b′. Edge cost is exp(β·(Ê(u)+Ê(v))/2), where Ê is E standardized over all subgraph boards (the training boards are not in the graph, where `none`'s potential lives). The primary value is β = 1. |

### Properties of d_β

- **β = 0 gives h exactly.** So β is the only place the landscape enters.
- **Invariant to E → aE + c (a > 0)**, through the standardization of Ê.
- **Tropical limit:** (1/β)·log d_β → min over paths of max over edges of Ē as β → ∞, which is the minimax barrier (disconnectivity-graph) distance. The β sweep interpolates edit distance → barrier distance.
- **Uniqueness:** the distance is always unique. The geodesic path is unique for almost every weight vector, because ties lie on a measure-zero set. We do not need a unique path, and the conversation's concern is answered by working with the distance, not the path.
- **Not a metric:** each pair uses its own subgraph, so the triangle inequality can fail. d_β is a symmetric premetric. Every endpoint is rank-based, so only the ordering matters. Upgrading to the full 𝒦 graph would make it a true metric, at about 16M nodes per Dijkstra.

**Mechanism (why an exact solvedness energy should work).** S(b)∩S(b′) ≠ ∅ iff the join b∨b′ is consistent, i.e. iff the low-energy "fill" route exists in the subgraph. When J = 0, the geodesic is forced up through sparser, higher-energy boards. Label difference cannot see this.

## Parameterizations × objectives (paired within a seed; 3 seeds; 14 fits per seed)

These are the four canonical `ebm` modes. `none`, `l2` and `dot` come from the original EqM (Wang & Du; `raywang4/EqM`, where `mean` has the same code as `dot`). `direct` is ours. All four use the same `ProteinScalarEqM(80, 128, ebm)` adapter.

| `ebm` | Field | Energy | Objectives |
|---|---|---|---|
| `direct` (direct scalar) | −∇E | scalar head | supervised, combined, eqm_only, shuffled |
| `l2` (field vector) | −∇E | ½‖G(x)‖² | same four |
| `dot` | −∇E | −x·G(x) | same four |
| `none` (base EqM) | G(x), free | **none**, so its landscape is the Hodge potential (below) | eqm_only (there is no energy to supervise) |
| `none` (label-aware base EqM) | G(x \| y), free | Hodge potential of F(·\|most-solved bin) | `conditional`: the solvedness bin (8 quantile bins) enters through the canonical `y` input |
| `oracle` | — | E = −u exactly, not trained | — |

The objectives:

| Objective | Loss |
|---|---|
| `supervised` | `protein_loss(..., 'supervised')` |
| `combined` | supervised + 0.1·EqM |
| `eqm_only` | EqM denoising on consistent boards only; no label |
| `shuffled` | supervised with permuted labels (null control) |

- **Pairing:** identical batches, γ and noise across all fits in a seed. Every shared tensor is cloned from one seeded reference (asserted), because readout sizes differ.
- **Supervised target:** E\* = log|S(b)|/sd ≥ 0, which is an increasing affine map of −u. The target must be nonnegative because the `l2` energy cannot be negative. All landscape metrics are affine invariant.
- **`l2` initialization (disclosed departure):** with the canonical zero readout, G ≡ 0, so ∇_θ ½‖G‖² = Gᵀ∂G/∂θ = 0. That is an exact stationary point of every loss: `l2` never trains. Its readout therefore keeps the canonical xavier init, skipping only the zeroing step. The other modes are unaffected, since their fields have nonzero parameter gradients at zero.
- **Hodge potential (for `none`, and as a diagnostic for all modes).** On the union graph of all pair subgraphs:
  - Edge work: W_e = −∫₀¹ F·(x_v − x_u) dt by 3-point Gauss–Legendre. This equals E(v) − E(u) up to quadrature error when F is conservative.
  - Potential: φ = argmin‖Dφ − W‖₂, solved by conjugate gradient on L = DᵀD, the HodgeRank construction of Jiang–Lim–Yao–Ye (2011).
  - The union graph is connected because every subgraph contains the empty board, so φ is unique up to a constant.
  - The **non-conservative fraction** ‖W − Dφ‖/‖W‖ is reported for every fit. For the energy modes it is pure quadrature error. In the smoke run that floor is below 0.01%, against about 6% for `none`, so `none`'s curl is real.

## Data and splits

- **Train:** 20k boards, clue count k ∈ [6, 10].
- **ID test:** 200 held-out anchors, k ∈ [6, 10].
- **Shift test:** 200 anchors, k ∈ [3, 5].
- **Pairs:** each anchor gets 10 partners from 1–6 random consistent edits, giving a nondegenerate spread of J (about 85% of pairs have J > 0).

## Endpoints

1. **Objective:** validation Spearman(−E, u), which is the gate. For the conditional arm it is Spearman(argmin_y‖F(x|y)‖, u). Also reported: the landscape energy's Spearman with u on the anchors.
2. **Landscape (primary):** the h-stratified **partial** Spearman ρ(d_β, d_C | label difference), averaged over strata weighted by pair count, with a 95% anchor-cluster bootstrap CI.
   - Within a stratum, h is constant, and label difference is partialled out. Both baselines therefore score ≈ 0 by construction.
   - The unpartialled stratified ρ is reported as secondary.

## Criteria (frozen in spec §37)

- **S1-V (instrument validity):** the oracle's ID partial-ρ CI lies above 0. If not, stop.
- **S1-G (fit gate):** validation ρ ≥ 0.9, or ≥ 0.9 × the binning ceiling for the conditional arm. The grid is steps {5k, 20k} × lr {1e-3, 3e-4} × width {128, 256}, on seed 0, with no rescue. Fits that fail are reported but excluded from S1-D.
- **S1-N (null):** every shuffled-label fit's partial-ρ CI contains 0.
- **S1-D (decoupling):** supported if either of these holds:
  - **(a)** Two gated groups have objective ρ within 0.02 of each other but landscape partial ρ that differs by more than their seed ranges.
  - **(b)** The fraction of oracle partial ρ recovered drops by > 0.2 from ID to shift, while objective ρ drops by < 0.05.
- **Secondary (registered):** sign-flipped eqm_only landscapes, `none`'s curl against the quadrature floor, and β sensitivity.

## Later (not part of S1)

- A barrier-distance arm (β → ∞ via the MST minimax path) and a full-𝒦 metric version.
- A 9×9 replication with near-complete boards (k ≥ 60), where S(b) is still enumerable by a DLX solver.

Claim scope: this is a result about learned landscapes on a fully specified combinatorial problem. It is not evidence about protein landscapes.
