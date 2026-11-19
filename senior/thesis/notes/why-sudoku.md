# Why 4×4 Sudoku?

*Written 2026-11-19 for the thesis write-up. Records the reasons for the choice, not results. Companion note: [landscape-geometry-literature.md](landscape-geometry-literature.md).*

## Origin

The choice came out of a design discussion about the thesis question. A model is trained on a **per-example objective**, as in predicting each protein's function. The property we actually care about is a property of the **landscape** the model learns: does it represent relationships *between* examples?

Testing that needs a domain where the pairwise relationship has independent, checkable ground truth. Measured protein data does not provide one. Sudoku was proposed as the non-biological testbed, and the deciding argument was that **protein sequences are discrete, and so are boards.**

## Why it is a good fit

1. **It separates the objective from the property being tested.** There is a natural per-board objective: how solved the board is, u(b) = log(288/|S(b)|), where S(b) is the set of full grids the board can still become. There is also a natural pairwise relationship that never enters the loss: how much two boards' completion sets overlap (Jaccard). The two are related but not the same:
   - Two boards can have the *same* label and *no* shared completions.
   - Moving a single clue can do this.

   So the question "does the landscape know more than the labels?" is well posed.

2. **It is discrete, like sequences.** Boards are strings over a small alphabet, and adding or erasing one clue plays the role of a mutation. Landscape distance is the cheapest path through intermediate boards, which is the same construction one would use on a mutation graph. A continuous testbed would require a different notion of path, and that notion would not transfer to proteins.

3. **Its context dependence resembles epistasis.** Whether a clue is allowed, and what it does to the completion set, depends on the other clues. The same edit can be harmless on one board and fatal on another, analogous to context-dependent (sign) epistasis. This is the structure that makes landscape relationships nontrivial.

4. **The relationship has an evolvability-flavoured reading (an analogy, not a claim).** A board's completion set is the set of "futures" it can still reach. Two boards are related when they can reach the same futures. That mirrors the evolvability question: which starting points lead to the same good outcomes?

5. **The ground truth is exact at 4×4.** There are exactly 288 solved grids and 15,802,049 consistent partial boards. Every completion set is computed exactly, so there is no sampling and no solver approximation. At 9×9, completion sets of sparse boards are intractable.

6. **It is controllable.** Because the space is fully enumerable, confounds can be removed *by construction* rather than by statistical adjustment. Examples:
   - pairs matched on edit distance and clue count
   - an exact oracle energy as the reference ceiling
   - distribution shift by clue count, using sparser boards than in training

   This makes the landscape test interpretable.

7. **It is cheap.** Small models run on CPU, so many seeds, controls (shuffled labels, untrained networks, oracle) and prospectively registered tests are affordable.

8. **It is legible to the energy-based reasoning community.** Sudoku is a standard benchmark in the advisor's line of work: SATNet (Wang et al., ICML 2019, including a 4×4 variant), RRN, IREM and IRED (Du et al., ICML 2024). **Note:** the EqM paper itself does *not* use Sudoku. It trains only on ImageNet and CIFAR-10. The Sudoku precedent is IRED's.

## Caveats to state in the thesis

- **Discrete is not the same as protein.** Sudoku's rules are explicit and its relationships fully observed. Protein relationships are partly unknown and sparsely measured. A Sudoku result tests the *mechanism*, whether a learned landscape can carry relational structure. It is not evidence about proteins.
- **The objective is hard in a specific way.** Solvedness is a counting quantity. Counting completions of partial Latin squares is #P-complete in general. That differs from IRED's objective, an energy over (puzzle, candidate) that only has to check local rules. A model's difficulty with our objective may reflect counting, not landscapes.
- **Small space, large symmetry group.** Digit, row, column and band permutations relate many boards. Splits and evaluation pairs must account for symmetry leakage.
- **The objective's own geometry limits what supervision can show.** A model trained to predict solvedness can at best reproduce the geometry that solvedness implies (see the companion note). The label-free EqM arm is where an EqM-specific result can appear.

## How it maps to the protein question

| Sudoku | Protein |
|---|---|
| partial board | sequence |
| add or erase one clue | mutation |
| solvedness u(b) | measured function or fitness |
| completion set S(b) | reachable functional outcomes (analogy) |
| completion-set overlap | shared evolutionary futures / evolvability relationship (analogy) |
| cheapest path through intermediate boards | path through unmeasured intermediate sequences |
| label-free EqM on valid boards | EqM on natural sequences (cf. evolutionary density models) |
