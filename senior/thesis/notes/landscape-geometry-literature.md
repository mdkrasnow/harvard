# Landscape geometry: what we are testing and how it connects to the literature

*Written 2026-11-19. Why Sudoku was chosen: [why-sudoku.md](why-sudoku.md). This is a planning note, not a results record. No numbers from the superseded MLP-backbone Sudoku studies are used here; the faithful EqM port is still in progress (see `experiments/sudoku/README.md`).*

## The question

When an energy model is trained, does its energy landscape become a useful map of the space? Here "useful" means that the cheapest routes between examples, where low-energy regions are cheap to cross, reflect a real relationship between those examples that the model was never trained on.

On 4×4 Sudoku this can be checked exactly. Every partial board has an exactly computable set of completions. Two boards are "truly close" when their completion sets overlap heavily, measured by Jaccard similarity. The landscape distance between two boards is the cheapest path between them through intermediate boards (add or erase one clue per step), where each step costs exp(β·E) of the board it enters. We ask whether landscape distance tracks true closeness beyond what simpler explanations already account for: how many clues differ, and how solved each board is on its own.

## What we are doing

1. **A faithful EqM port.** The earlier Sudoku studies used an MLP with the EqM head and loss, not the paper's transformer (SiT) backbone. They are superseded. The new code loads the canonical EqM modules unmodified and follows the upstream training recipe. Variants: base EqM (free vector field), direct scalar, dot and L2 energies. Comparisons: Flow Matching on the same backbone, a backbone regressor and an MLP.
2. **Supervised arms.** These are trained to predict how solved a board is. They test whether a better fit to the objective gives a better landscape, and whether any model sits *above* what its fit alone predicts.
3. **Label-free arms.** EqM is trained only to recognize what real boards look like, without labels, and Flow Matching likewise. They test whether the landscape EqM learns from data alone carries relational meaning.

## How it connects to the literature

### The EqM paper does not address landscape geometry

Wang & Du, *Equilibrium Matching* (arXiv [2510.02300](https://arxiv.org/abs/2510.02300)) shows:
- out-of-distribution detection with the explicit (dot) energy
- denoising of partially noised inputs
- composition by summing fields
- adaptive compute and step-size robustness

It also argues, under idealized assumptions (perfect training, conservative field), that local minima are approximately data. It does not study basins, barriers, paths or distances between points. Follow-ups we found do not either: π₀-EqM ([2605.23128](https://arxiv.org/abs/2605.23128)) and *The Geometry of Noise* ([2602.18428](https://arxiv.org/abs/2602.18428), theory only).

### The energy-based reasoning line uses Sudoku but never measures geometry between boards

- **IRED** (Du et al., ICML 2024, [2406.11179](https://arxiv.org/abs/2406.11179)) solves 9×9 Sudoku with an energy conditioned on puzzle and candidate. Its only energy-versus-distance plot is for matrix inversion, and it measures distance to the solution, not between boards.
- **IREM** ([2206.15448](https://arxiv.org/abs/2206.15448)), **Energy-Based Transformers** ([2507.02092](https://arxiv.org/abs/2507.02092)) and **Equilibrium Reasoners** (ICML 2026): we found no analysis of landscape geometry. We checked these from abstracts and poster pages only.

### The closest precedent: Béthune et al.

Béthune, Vigouroux, Du, VanRullen, Serre & Boutin, *Follow the Energy, Find the Path: Riemannian Metrics from Energy-Based Models* (NeurIPS 2025, [2505.18230](https://arxiv.org/abs/2505.18230)).

- **What they do.** Take a scalar EBM trained by maximum likelihood (contrastive divergence, so E ≈ −log p + const). Define a metric that makes travel cheap where energy is low, e.g. G(x) = (α·E(x)+β)·I or G(x) = (α·e^{−E(x)}+β)^{−1}·I. Shortest paths (geodesics) under this metric stay on the data. They compute the geodesics with a trained neural interpolant in continuous or latent space.
- **What they show.** On a Gaussian mixture, the paths match those of the true density. On rotated characters, they follow the true rotation. On AFHQ, intermediate images stay realistic.
- **What it gives us.** A rationale, not a tool. If the energy behaves like −log p, energy-weighted shortest paths should be interpretable. Our board-to-board distance is the discrete version of their metric (shortest path with node cost exp(β·E)), so the instrument is grounded in an established construction rather than ad hoc.
- **What it does not give us:**
  - **No EqM.** They explicitly set aside diffusion- or denoising-trained energies, arguing those landscapes are meaningful only near the data. Whether EqM's single, time-independent energy escapes that objection is open.
  - **No proof that EqM's energy is a log-density.** EqM's target field vanishes at the data. Its energy may act more like distance to the data support than like −log p. That would change what its geodesics mean. *(Our inference, not a result in either paper.)*
  - **Paths, not distances.** They evaluate whether paths look right. They never test whether geodesic *distance* ranks pairs of examples by a held-out relationship, which is our question.
  - **Continuous only.** No discrete or combinatorial space, and no exact ground truth for pairwise relations.

### Other related work

- **Barriers between basins as similarity:** Hill, Nijkamp & Zhu, *Building a Telescope to Look Into High-Dimensional Image Spaces* ([1803.01043](https://arxiv.org/abs/1803.01043)). The evidence is qualitative.
- **Distances from densities and scores:** Sorrenson et al. ([2407.09297](https://arxiv.org/abs/2407.09297)); Diepeveen et al., *Score-based Pullback Riemannian Geometry* ([2410.01950](https://arxiv.org/abs/2410.01950)). Both are continuous.
- **Minimum-energy paths:** Draxler et al. ([1803.00885](https://arxiv.org/abs/1803.00885)) and Garipov et al. ([1802.10026](https://arxiv.org/abs/1802.10026)), as methodological analogues from loss landscapes.
- **Denoising as projection onto the data:** Permenter & Yuan ([2306.04848](https://arxiv.org/abs/2306.04848)), relevant to the distance-to-support reading of EqM's energy.
- **Conservativeness:** Horvat & Pfister (ICLR 2024, [2402.03845](https://arxiv.org/abs/2402.03845)) argue that a conservative field is neither necessary nor sufficient for exact density estimation or sampling, but is sufficient for inferring local manifold structure. Base EqM's field need not be conservative, so its "landscape" is the closest gradient field (a Hodge projection), with its own error.

## What would be new

No paper we found shows that a learned energy landscape's geometry recovers a held-out pairwise relationship on a task with exact ground truth. Within that gap:

- **Supervised arms: limited novelty.** The landscape distance is a fixed function of the energy on the boards a path visits. If the standardized energy is within ε of the target everywhere along a path, every path cost is within a factor e^{±βε}, so the distance is too. A better fit therefore gives a landscape closer to the target's own geometry, for *any* model. The informative question is only whether some model sits **above** its fit, i.e. whether its errors off the training data are structured to match the relationship.
- **Label-free arms: the EqM-specific question.** Béthune leaves open whether a denoising-trained energy works globally. EqM's energy is a single landscape trained with noise across the whole space, so it is the natural candidate. Our distance is their metric in discrete form. Each pair's paths can pass through boards emptier than any training board, so the test probes the global landscape. Comparing EqM with Flow Matching on label-free landscapes tests this directly.

## Implications for the current plan

- **Run the label-free landscape comparison regardless of the supervised gate.** The current plan runs landscape tests only if faithful EqM beats the MLP on the solvedness objective. The label-free test does not depend on that fit, so gating it could skip the one experiment Béthune directly motivates. Keep the gate for the supervised "above the curve" test only.
- **Optional premise check.** Without labels, is EqM's energy lower for boards that are more common under the training sampler? Use the sampler's actual board probabilities; clue count is not a usable proxy because the test pairs are clue-count-matched by construction.
  - If yes, Béthune's density reasoning carries over.
  - If no, EqM's landscape is meaningful in a different sense, distance to looking like real data, and the write-up should say so.
- **Geodesic claims belong to conservative energies.** Make them for direct, dot and L2. For base EqM, report how much of its field is non-conservative alongside any landscape result.

## Verification status

- **Read in full:** EqM, IRED and Béthune et al. For Béthune, the main text and Appendix A only; appendices B–I were not checked.
- **Abstract or poster level only:** EBT, Equilibrium Reasoners and IREM.
- **Cited from memory:** Draxler, Garipov, and Arvanitidis et al. (*Latent Space Oddity*).
- **Not searched:** protein fitness-landscape EBMs.
- **Not exhaustive:** the list of papers citing EqM. "No prior work shows X" is therefore likely, not proven.
