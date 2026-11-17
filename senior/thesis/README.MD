# Matt's Thesis

This is a repo where I will collect all of my resoureces and notes that I will use for my thesis. I'm very excited to get started today!!

## Experimental design

- [Experimental reassessment and specification](<documentation/Informed Thesis Plan/experimental-specification.md>): target audit, bounded controlled comparisons, biological-objective recommendation, and protected-evaluation gates. Protein training remains paused.

## Current experimental decision — October 22

Protein training remains paused. The [results notebook](experiments/controlled-fields/results.ipynb) and [figures](experiments/controlled-fields/diagnostic-figures.pdf) separate these findings:

| Question | Current evidence |
|---|---|
| Is the implementation faithful? | Native fields, losses and parameter gradients match. The protein MLP is an intentional, material architecture adaptation. |
| Can the scalar learn controlled fields? | C1 and the wider known-field/native finite-source controls pass. Native finite-source normalized squared field error is 1.07–1.26% across three seeds. The original continuous C2 remains negative. |
| Does low field error ensure good samples? | No. Dot models have low field error but poor samples, and a smaller step does not cure them. Exact-source distances are also reported alongside the registered sample-reference scores. Oracle-only checks also expose a non-data attractor in a different source/scale regime. |
| Does direct Scalar EqM add prediction value? | Its advancement gate remains closed: averaged scalar loses to quadratic/augmented regression in all three new labeled-subset means. Free/dot controls are stronger on this synthetic task, but that is a separate exploratory result. |
| Is protected biological evaluation ready? | No. Geometry, training-only replicate checks and initial-count coverage are audited; coverage is uneven, one historical TrpB target display is confirmed, and proposed-holdout custody/post-selection quality remain uncertified. The FLIP2 overlap is the same source experiment. |

The immediate scientific decision is a new prospective application hypothesis before any protein run. The current results support field learnability on controlled problems; they do not establish protein benefit. The original models, result archives and canonical code are preserved. See [the specification](<documentation/Informed Thesis Plan/experimental-specification.md>), §§29–36, for the decision framework, limitations and rerun boundaries.

The controlled-results notebook is the replay entry point, verified in a fresh Python 3.12/PyTorch 2.6 Jupyter kernel. It checks cached evidence without fitting or downloads. CPU is the common qualified backend; the optional MPS check retains two pointwise field-tolerance misses and reports no MPS timing. Fixed-work costs and their scope are in specification §31.

## Data and EDA

- [Poelwijk pilot](<Datasets and Data Loading/poelwijk/eda.ipynb>): executed data audit and EDA; original sources are preserved in the adjacent `sources.zip`.
- [Pilot and diagnostic results](<Datasets and Data Loading/poelwijk/pilot.ipynb>): executed canonical reconciliation, CPU benchmarks, and three-seed pilot. No clear overall EqM gain; the unused calibration code has been removed, with its negative result retained as a static record. Original selected models/metrics remain in [results.npz](<Datasets and Data Loading/poelwijk/results.npz>); `embeddings.npz` remains reusable.
- [Scalar EqM protein adapter](models/scalar_eqm.py): reuses native code from the commit-pinned, licensed `models/canonical_eqm.zip` source snapshot.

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
