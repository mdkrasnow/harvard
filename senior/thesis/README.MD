# Matt's Thesis

This is a repo where I will collect all of my resoureces and notes that I will use for my thesis. I'm very excited to get started today!!

## Experimental design

- [Experimental reassessment and specification](<documentation/Informed Thesis Plan/experimental-specification.md>): target audit, bounded controlled comparisons, biological-objective recommendation, and protected-evaluation gates. Protein training remains paused.

## Current status — November 22

All earlier Scalar EqM experiments (the Poelwijk protein pilot, controlled-field studies C1–C3, and Sudoku S1–S2) used an adapter with **no SiT transformer blocks**: an MLP backbone carrying the EqM head and loss. That adapter and every experiment built on it were removed. Their code, results and full write-ups are recoverable at commit `c0ce5a9`; one-line findings remain in the [specification](<documentation/Informed Thesis Plan/experimental-specification.md>) under "Superseded sections".

**S3 (Nov 20) and S4 (Nov 22): faithful canonical EqM on 4×4 Sudoku** ([experiments/sudoku](experiments/sudoku/README.md), spec §40–§41).
- **S4** used canonical EqM-S, 200k steps on A100s.
- **Supervised energies** reach R² ≈ 1, and their landscapes are exactly what the objective fit predicts.
- **Label-free scalar EqM** learns the training density. Within a clue count, density is a function of solvedness, so its landscape inherits completion-set geometry.
- **Flow Matching's landscape** is at chance.
- **No arm shows relational structure beyond a per-board quantity.**
- **S6 (Nov 27, spec §44): the density-matched null.** At matched density alignment, label-free `dot` and `direct` beat a structureless-error density estimate in all 16 run × pair-set comparisons (+0.05 to +0.07 of L), significant after Holm on S2 but not S3b. Registered verdict: not above; honest reading: suggestive and consistent, and the strongest positive signal in the programme.
- **S5 (Nov 25, spec §42): solving.** Label-free `dot`/`direct` energies guide greedy completion with near-perfect in-range ranking (AUROC ≈ 1). `direct` solves 100% at size M but 7% at S, while `dot` solves 88–100%. The verdict is a tie with a size interaction, and no advantage for `direct`. The supervised energy solves 0%.

**G1 (Nov 27): GB1, the main protein landscape** ([experiments/landscapes](experiments/landscapes/README.md), spec §45–§46). The audit found only 7,664 of 149,361 measured GB1 genotypes usable: 71.4% of complete neighborhoods are below 1% of wild-type fitness. Phase 1 built the instrument on 12 held-out-amino-acid folds and 8,187 centers, and the gate passed with 0.41 of walk-gain headroom. The additive baseline sits below the noisy-oracle curve, so the metric measures landscape structure rather than fit. Phase 2 is not yet run.

**P1 (Nov 27): Poelwijk pilot, evolvability on a measured landscape** ([experiments/poelwijk](experiments/poelwijk/README.md), spec §43). Phase 1 built an exact adaptive-walk evolvability metric on held-out subcubes, with a noisy-oracle curve. The gate passed: the replicate sits on the curve, and the additive baseline inverts the ranking. Phase 2: canonical EqM does not beat pairwise ridge at predicting evolvability (0.33–0.45 vs 0.47), and the EqM term made `direct` worse in every fold. One seed, pilot only.

## Code and data

- `models/canonical_eqm.zip`: commit-pinned, licensed, hash-verified EqM source snapshot (unmodified).
- [Poelwijk data audit and EDA](<Datasets and Data Loading/poelwijk/eda.ipynb>); original sources in the adjacent `sources.zip`; `embeddings.npz` remains reusable.
- [Analytic target checks](<documentation/Informed Thesis Plan/target_checks.py>): curl, Stokes, projection and conditional-null identities; no data or training.

## General Outline:
1. Do some literature review to support asking the central question of the paper
   1. While doing literature review, gather resources and summarize what they're talking about so that we have a clean understanding of what/why these papers are relevant
2. Gather all of the datasets / resources that I will need
   1. What datasets will I use for each part of the project?
   3. Based on the datasets, how big will the model be? What GPU resources will I need?
3. Develop the plan more based on the plan (Write the Informed Thesis Plan)
   1. This should have the following:
      - Timeline for each task
      - Tasks that need to be completed
4. Exploratory Data Analysis
   - This will serve two purposes:
     - To help me get a better understanding of what data I have access to
     - To help AI be better informed on how the data structures are so that it can help me code better. 
5. Implement Part 1
   1. Train models for learning Sequence-Function relationship
      - My scalar EqM
      - Base EqM
      - The current industry standard
6. Evaluate how well the model learns the relationship between sequence and function
   - Evaluate if the mathematical properties of the models can be used to evaluate the evolvability of proteins on the second dataset
