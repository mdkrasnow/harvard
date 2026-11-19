# Matt's Thesis

This is a repo where I will collect all of my resoureces and notes that I will use for my thesis. I'm very excited to get started today!!

## Experimental design

- [Experimental reassessment and specification](<documentation/Informed Thesis Plan/experimental-specification.md>): target audit, bounded controlled comparisons, biological-objective recommendation, and protected-evaluation gates. Protein training remains paused.

## Current status — November 19

All earlier Scalar EqM experiments (the Poelwijk protein pilot, controlled-field studies C1–C3, and Sudoku S1–S2) used an adapter with **no SiT transformer blocks**: an MLP backbone carrying the EqM head and loss. That adapter and every experiment built on it were removed. Their code, results and full write-ups are recoverable at commit `c0ce5a9`; one-line findings remain in the [specification](<documentation/Informed Thesis Plan/experimental-specification.md>) under "Superseded sections".

Current work is a faithful port of canonical EqM (SiT backbone, upstream training recipe) to 4×4 Sudoku: [experiments/sudoku](experiments/sudoku/README.md), specification §40.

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
