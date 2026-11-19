# Scalar EqM: experimental reassessment and specification


> **Status — November 19, 2026.** The Scalar EqM adapter used for all prior protein and Sudoku experiments (`models/scalar_eqm.py`) had **no SiT transformer blocks**: one token through a two-layer MLP, with only the canonical head, conditioning and loss. Those experiments are therefore results about an MLP backbone with the EqM objective, not about EqM as published. The adapter and every experiment that depended on it were removed. The affected sections below are stubs; their full text, code and data are at commit `c0ce5a9`. The design and theory sections (Recommendation, §1, §3, §4 and §8) are unaffected and retained. Current work: §40.

## Recommendation

Separate **the usefulness of a conservative generative field** from **the prediction of protein function**. First benchmark the canonical scalar formulation against appropriate field oracles. For a label-aware biological candidate, condition on the protein and apply EqM to the **phenotype coordinate**, with an ordinary-regression-equivalent null and an architecture-matched potential-regression control. Predictions then come from a declared phenotype-field algorithm, rather than assuming that a generative protein energy ranks brightness. This changes the biological adaptation and must be acknowledged explicitly; it is a recommendation to review, not an authorized new protein run.

Function-weighted and function-conditioned sequence EqM remain alternative hypotheses, with identification limitations below. They are not automatic replacements for a fitness predictor. Conditional sequence generation would be a separate application decision, not evidence that raw energy predicts fitness.

At initial registration, the next executable experiment was **C1**, a controlled field comparison. Protein training waits for C1–C3 and the data-access gate. No further loss-weight sweep, larger encoder, or GPU purchase is warranted now. The numerical thresholds here are proposed operational gates, not significance thresholds; freeze this document and exact split manifests before subsequent runs.

## 1. Intended contribution and source review

The [September proposal](../Thesis%20Proposal/proposal.md) initially connected scalar energy, function and evolvability quite directly. The [October informed proposal](informed-proposal.md) already separates the necessary questions. The [advisor exchange](../../notes/why_scalar_EqM.md) asks for a scalar network trained **through its input gradient against the EqM vector target**, not scalar regression onto known energy labels. `notes/communications/Nick-Matt.md` is empty and supplies no additional methodological instruction.

| Question | Evidence that would answer it | What would not answer it |
|---|---|---|
| Method: does direct scalar EqM learn useful fields? | Field approximation relative to attainable oracles, stability, sampling behavior and cost against vector/dot constructions | Good brightness regression alone; conservativeness by construction |
| Function: does EqM training improve prediction? | Matched predictors, label access, tuning budget and protected assay evaluation | A low generative loss; calling a supervised scalar an energy |
| Neighborhood: does the method identify local opportunities? | Predictions for actual discrete mutants and measured neighborhoods, compared with ordinary predictors and current-function controls | Continuous descent in embedding space; sequence correlation alone |
| Evolvability: do local summaries improve starting-point selection? | Independent subsequent outcomes under comparable evolution budgets, beyond initial function | Many genotypes from one assay; simulated walks presented as laboratory evolution |

Relevant primary sources were checked against local manuscript text and official pages; review focused on objectives, assumptions, evaluation and biological endpoints, not a systematic review of every new protein model:

- [Wang & Du, EqM, v3](https://arxiv.org/html/2510.02300v3): §§3–4, ablations, Appendix C. Native training hides the corruption level; its finite-data/high-dimensional arguments and smooth-potential sampling assumption must not become a general likelihood or fitness theorem. The explicit dot/L2 constructions already exist; novelty is the direct scalar parameterization and its measured tradeoffs.
- [Sun et al., 2025](https://proceedings.mlr.press/v267/sun25g.html), §4/Appendix C: hidden-noise regression targets average over the noise-level posterior; high-dimensional posterior concentration is qualified by the stated setting. Low clean covariance rank does not itself make Gaussian noise low-dimensional or justify replacing ambient dimension by participation rank.
- [Rodriguez et al., 2026, Generative Associative Memory via EqM](https://openreview.net/forum?id=4zjhUaeeVh): primary indexed abstract and author publication metadata identify a related Energy Transformer/EqM work. This is a novelty-review flag; the full manuscript was blocked by an OpenReview browser challenge during this pass. Do not claim first conservative/energy-structured EqM, infer end-to-end architectural equivalence, or quote its numerical results without that additional review. Do not identify it as the unspecified “later projects” in the advisor exchange without confirmation. This does not add a new implementation branch to the core plan.
- [Du et al., 2023](https://proceedings.mlr.press/v202/du23a.html): explicit energy parameterization and sampling/composition motivate useful operations; a scalar output alone does not establish biological meaning.
- [Balcerak et al., Energy Matching](https://arxiv.org/html/2504.10612v3): its transport/contrastive density construction is a different objective. Its density interpretation cannot be imported into canonical EqM by name similarity.
- [EVmutation](https://doi.org/10.1038/nbt.3769) and [UniRep](https://doi.org/10.1038/s41592-019-0598-1): distinguish natural evolutionary sequence distributions from designed assay libraries; pretrained representations plus ordinary supervision are substantive baselines.
- [ProteinGym](https://proceedings.neurips.cc/paper_files/paper/2023/file/cac723e5ff29f65e3fcbb0739ae91bee-Paper-Datasets_and_Benchmarks.pdf): random-variant and structured extrapolation splits answer different questions; observations within proteins are dependent.
- [Poelwijk](https://doi.org/10.1038/s41467-019-12130-8), [GB1/Wu](https://elifesciences.org/articles/16965), and [TrpB/Johnston](https://doi.org/10.1073/pnas.2400439121): restricted combinatorial geometry and measured-versus-imputed coverage govern neighborhood claims.
- [Bloom](https://doi.org/10.1073/pnas.0510098103), [Baier](https://elifesciences.org/articles/40789), [Starr](https://doi.org/10.1038/nature23902), and [AI-redesigned evolution](https://doi.org/10.1038/s41586-026-10820-0): stability, epistasis and starting background motivate evolvability, but do not validate these proposed summary statistics. Four orthologs in Baier are four starting backgrounds, not hundreds of independent outcomes.
- [Plug & Play Directed Evolution](https://arxiv.org/abs/2212.09925): discrete proposals can combine sequence priors and function experts; an in-silico surrogate endpoint remains different from new measured evolution.

The [dataset assessment](dataset-assessment.md) and [overlap notes](../../notes/comments-on-data/dataset-overlap-notes.md) remain the acquisition reference. The current LaTeX chapters and abstract are template content, with no later research specification or results superseding these documents. The September proposal remains an initial hypothesis/timeline, and the October question hierarchy remains planning context; neither establishes protein, neighborhood or evolutionary outcomes.

## 3. Mathematical target audit

These are original deductions and small numerical checks, not new trained-model results or a peer-reviewed theorem. The counterexample calculations are independently reproducible below; their practical importance remains an experimental question. Definitions use the canonical **sampling-field** sign:

\[
U=\gamma Z+(1-\gamma)\epsilon,\quad T=c(\gamma)(Z-\epsilon),\quad
c(\gamma)=4\min(1,5-5\gamma),\quad F_\theta=-\nabla E_\theta.
\]

Bayes calculations use continuous Gaussian/uniform laws and treat stored feature values as real numbers, rather than claiming properties of the finite machine-RNG support. FP32 implementation parity is a separate check. The model does not observe gamma. With corrupted-input marginal density \(m\), squared-error regression targets

\[
F^*(u)=\mathbb E[T\mid U=u],\qquad
L(F)=\mathbb E\|T-F^*(U)\|^2/d+\mathbb E\|F(U)-F^*(U)\|^2/d.
\]

Consequently, zero loss is generally unattainable. Comparing loss to a zero field does not separate target noise from field-learning error. On 24 fixed **training-only** protein probes, an independent finite-library posterior calculation found about 9.2% conditional target-noise fraction; the combined seed-0 checkpoint's excess-field error remained about 0.9995 of the zero-field excess. This small check supports the earlier weak-field-learning diagnosis on those probes, not a full-population estimate. It read no assay labels and ran no optimizer.

### Conservative restriction is a hypothesis with an approximation cost

For smooth Gaussian clean data with covariance \(\Sigma\), define

\[
V_\gamma=\gamma^2\Sigma+(1-\gamma)^2I,\quad
A_\gamma=[\gamma\Sigma-(1-\gamma)I]V_\gamma^{-1},\quad
F^*(u)=\frac{\int_0^1 c(\gamma)\phi(u;0,V_\gamma)A_\gamma u\,d\gamma}
{\int_0^1\phi(u;0,V_\gamma)\,d\gamma}.
\]

Each fixed-gamma linear field is conservative. Marginalizing hidden gamma need not preserve that property. For \(\Sigma=\operatorname{diag}(0.25,4)\), at \(u=(0.7,1.1)\):

- \(F^*=(-2.357370516,2.506928637)\).
- \(\partial_1F^*_2-\partial_2F^*_1=-2.566800932\).
- Counterclockwise circulation around \([0.5,0.9]\times[0.9,1.3]\) is \(-0.4092496153\).

Analytic Jacobian, four finite-difference scales, line integration and an independent Stokes integral agree; the isotropic control has zero curl. Thus no smooth scalar can reproduce this unrestricted Bayes field exactly. This is a low-dimensional Gaussian counterexample to a **general assumption**, not a refutation of the paper's qualified finite-data/high-dimensional claims or its image results.

The finite empirical Poelwijk training distribution also has a nonzero local antisymmetric derivative in one checked corrupted-input neighborhood. In the first two training-PC directions, its curl magnitude converges to approximately **0.372459** as the difference step decreases 0.01 → 0.001 → 0.0001. A second fixed orthogonal plane also gives nonzero curl. This shows the issue can occur for this empirical objective; one local witness does not quantify the global conservative approximation cost.

The attainable scalar oracle is a weighted gradient projection, not automatically negative log clean-data density:

\[
E^\dagger=\arg\min_E\int_\Omega m(u)\|\nabla E(u)+F^*(u)\|^2du,
\quad\nabla\!\cdot[m(\nabla E^\dagger+F^*)]=0.
\]

Use natural zero residual-flux boundary conditions and one additive gauge on a stated finite domain. A weighted edge-gradient least-squares check for the Gaussian example on \([-2.5,2.5]\times[-4,4]\) gave residual/field-energy ratios 0.030936, 0.030900, 0.030891 on 33²/65²/129² grids. This is a discretization-stable finite-domain approximation, not a certified full-space neural-network lower bound. Future comparisons must separate **target noise, conservative restriction, neural approximation/optimization, and sampling-operator error**.

Reproduce the analytic curl and identification checks with [target_checks.py](target_checks.py); it reads no data and writes no artifacts. The empirical check on stored adapter fields was removed with the adapter (commit `c0ce5a9`).

### Direct scalar versus dot energy is a parameterization comparison

On a star-shaped domain, a smooth potential obeys
\[
E(x)-E(0)=x\cdot\int_0^1\nabla E(tx)\,dt.
\]
Thus a sufficiently expressive dot construction can represent the same potential up to its arbitrary constant; direct scalar is not uniquely capable of conservative fields. The hypothesis concerns finite-capacity optimization, stability, sampling and cost. Both scalar and dot methods must be compared with their attainable conservative target, while the free vector method may attain a lower regression risk. The squared-norm energy is omitted from the core comparison: blindly giving it a zero vector readout can kill its initial field-loss parameter gradients, unlike the chosen dot control. A future L2 comparison requires its own justified gradient-flow initialization check.

### Fitness and condition offsets are additional identification problems

1. Permuting fitness labels leaves the unweighted EqM target distribution unchanged. A designed library's sampling frequency has no built-in fitness ordering. Natural-sequence covariation and library enumeration are different evidence sources.
2. Gradient matching identifies an additive constant only within connected regions constrained by training. For \(E(z,a)\) trained only through \(\nabla_zE\), adding **any** \(C(a)\) leaves the field loss unchanged. Comparing raw energies across activity conditions cannot identify \(p(a\mid z)\).
3. If a differentiable scalar has zero gradient everywhere along a connected clean manifold, it is constant along paths on that manifold. This conditional statement warns against combining “all clean points are equilibria” with a varying fitness potential. It is not an impossibility theorem for finitely many discrete genotypes, whose stationary points can have different depths.
4. A deterministic descent sampler's basin frequencies are not automatically Boltzmann probabilities. A known data density is not automatically an oracle for native EqM energy or generated mode frequencies.

## 4. Candidate biological objectives and fair interpretations

**A. Existing shared scalar — retire as the primary route.**
\(L=\operatorname{MSE}(E(z),-\tilde y)+\lambda L_{EqM}(E)\). Labels identify the supervised output; the field term still models the library distribution. The same architecture without the field term is the mandatory baseline. A differentiable supervised predictor already supplies a conservative scalar surface, so conservativeness alone is no advantage here. A bounded optimization change could revisit the negative result later; another coefficient sweep is not the next experiment.

**B. Function-weighted sequence EqM — a distribution change, not an identified fitness score.**
Sample labeled training variants with \(q_\beta(s)\propto r(s)\exp(\beta\tilde y(s))\), then use the unchanged native field target for that law. Fix beta and report effective sample size; oversampling/clipping cannot be selected with test outcomes. Even a true likelihood model would need \(\log q_\beta-\log r\), not merely \(\log q_\beta\), to recover fitness. Native EqM energy has no supplied likelihood identity. An exact counterexample is \(r=N((-1,0),I)\), \(y=z_1\), beta=1: the tilted law is \(q=N(0,I)\). Its radial conservative native field gives equal energies at (−1,0) and (1,0), although their fitness differs. Controls must get the same labels, weights and sampling budget: weighted regression, implicit/dot EqM and an ordinary density-ratio model if a ratio is claimed. Do not infer fitness from energy before a scoring rule survives these oracle counterexamples.

**C. Function-conditioned sequence EqM — a generation hypothesis.**
Train \(E(z,a)\) through its z-gradient conditional on a training-defined activity bin a. Noise level remains hidden. This identifies within-condition sequence fields; the arbitrary \(C(a)\) blocks raw-energy comparison across bins. A generator could be compared with implicit conditional EqM and supervised-score-guided discrete search, using identical label/query budgets and independent fitness measurements. It would be a separate application decision, not function prediction obtained by comparing condition energies.

**D. Recommended label-aware candidate: sequence-conditioned phenotype EqM.**
Reverse the conditioning direction: hold the protein representation z fixed and corrupt only standardized measured phenotype y:

\[
u_\gamma=\gamma\tilde y+(1-\gamma)\epsilon_y,\qquad
T_y=c(\gamma)(\tilde y-\epsilon_y),\qquad
F_y(u,z)=-\partial_uE_\theta(u,z).
\]

Use the native gamma law, c(gamma) and scalar-coordinate mean loss. Labels now enter the **field target itself**; no Gaussian corruption of protein coordinates is used. Prediction is the output of a declared field-iteration algorithm in phenotype space, conditional on an actual discrete sequence. It never requires comparing energies across proteins, decoding a continuous embedding, or treating energy as negative function/log probability. The gauge \(C(z)\) is irrelevant to that within-condition iteration.

For deterministic \(\tilde y=f_*(z)\),
\[
T_y=\frac{c(\gamma)}{1-\gamma}(f_*(z)-u),\quad
F_y^*(u,z)=a(u,z)(f_*(z)-u),\quad 4\le a(u,z)\le20.
\]
The bounds use gamma<1, with the field extended continuously at u=f*(z); no positive prior mass at gamma=1 is assumed. The population-optimal field therefore has a unique root at the correct phenotype. With oracle field steps of size 0.05, prediction error contracts by a factor at most 0.8 per step. These statements concern the deterministic oracle, not an unconstrained fitted network. With conditional measurement noise or multiple possible outcomes, roots/finite-step predictions need not equal the conditional mean or provide calibrated uncertainty; test that empirically rather than importing a likelihood interpretation.

**Critical limitation:** a one-dimensional phenotype field is automatically conservative. This application cannot establish an advantage from enforcing conservativeness over high-dimensional protein inputs; that methodological question is answered by C1/C2. Nor is \(E(u,z)\) an identified scalar fitness potential \(E(z)\). If the thesis must retain that exact biological interpretation, this recommendation is a change of application requiring explicit advisor/user alignment before protein execution.

**The regression-equivalent null control.** Define \(E_Q(u,z)=\kappa(u-f_\phi(z))^2/2\), with fixed, non-trainable \(\kappa=2\mathbb E[c]=7.2\). For Gaussian noise and uniform gamma, the normalized field loss satisfies
\[
\mathbb E_{\gamma,\epsilon_y}\frac{[\kappa(f_\phi(z)-u_\gamma)-T_y]^2}{\kappa^2}
=(f_\phi(z)-\tilde y)^2+\frac{64}{1215}(\tilde y^2+1).
\]
The second term is independent of predictor parameters. Thus this valid quadratic conditional EqM model has exactly the ordinary MSE objective and gradient **in expectation**. Finite-draw optimization can still differ. It is a mandatory null control, not a new source of biological information.

Also fit the same full conditional scalar architecture by **ordinary relative-potential regression**: predict \(E(u,z)-E(0,z)\), with target \(\kappa[(u-\tilde y)^2-\tilde y^2]/2\), and divide squared error by \(\kappa^2\). This preserves the arbitrary context-dependent offset rather than burdening the control with learning it. Its target is computable from the same labels; it is not a measured physical energy or EqM. Inference uses the same input-gradient iteration as full scalar EqM, controlling conditional architecture and iterative computation. Different loss weighting remains an intentional distinction: within a quadratic family this energy-regression criterion weights MSE by \((\tilde y^2+1)/3\) after averaging the same corruption draws. Do not claim a pure differentiation advantage independent of sample weighting without an additional matched-weight control.

**E. Separate prior and function head — a lower-priority alternative, not another automatic branch.**
One could pretrain \(E_{prior}(z)\), transfer a common feature trunk and fit a separate supervised f. This is identifiable as representation learning, but an approximately uniform designed library has little demonstrated biological-prior rationale. Natural homologs would be a different data source with additional background/overlap controls. An experiment would require scratch, implicit-field and ordinary reconstruction pretraining with the same unlabeled access and transfer rules. Do not run this branch alongside D just because its code is convenient.

**F. Mutation-difference reference — aligned with local labels, not canonical EqM.**
\(L_{edge}=\mathbb E_{(s,t)}[(f(t)-f(s))-(y_t-y_s)]^2\) over measured training mutation edges, with level anchors. It uses no new independent labels and shares correlated errors across endpoints; disconnected components otherwise have independent offsets. If used, ordinary predictors receive the same edges and label budget. Keep it as a possible diagnostic reference, not another branch to run now.

## 8. Unresolved questions and review conditions

- The curl derivation and empirical witness identify a real restriction, but the size of its effect on useful sampling/generalization is untested. Ambient Gaussian-noise dimension still matters even when the clean covariance spectrum is low rank. C2 addresses that; local nonzero curl alone does not prove scalar inferiority.
- The conditional phenotype target is label-aware but provides no additional labels. C3 must demonstrate value beyond its MSE-equivalent quadratic null and matched potential-regression control, not just beat a weak predictor.
- No candidate protein test has yet been certified unexamined. Existing dataset availability and published benchmark membership do not establish protection or independence.
- The four-site complete-ball coverage, assay reference units, floors and uncertainty still need label-restricted auditing. This document does not authorize changing thresholds after seeing test values.
- The revised route models E(phenotype, protein context), not an identified scalar fitness energy E(protein). Its interpretation must be agreed explicitly before protein execution; if E(protein) is essential, keep that objective-design question open rather than relabeling these predictions. Conditional noisy outcomes and calibrated uncertainty remain separate research questions.

**Ready-for-execution checklist:** exact fixture/oracle definitions and source hashes; shared model/optimizer budgets; saved raw component diagnostics; labeled/unlabeled access manifests; primary contrast and stop rules; an explicit dataset custodian/unlock boundary. If these cannot be satisfied, keep the experiment in development and do not consume new evaluation outcomes.

## Superseded sections (full text at commit `c0ce5a9`)

### §2. What the completed work establishes (Poelwijk pilot)
The original protein pilot found no clear gain of combined over supervised Scalar EqM on one 13-site landscape (test Spearman 0.8297 vs 0.8295). Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §5. Minimal controlled sequence (C0–C3 design)
Design of the C1 known-field, C2 native-EqM and C3 phenotype-field controlled experiments. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §6. Focused protein evaluation, conditional on C1–C3
Design of a restricted-site local-opportunity protein test, gated on C1–C3; never run. Bound to the superseded C1–C3 programme. Full text at commit `c0ce5a9`.

### §7. Order, bounded effort and hardware
Effort caps and ordering for C1–C3 and the protein test. Bound to the superseded C1–C3 programme. Full text at commit `c0ce5a9`.

### §9. Execution results — October 21
C1 passed; C2 did not clear its frozen gate; C3 and protein fitting were not run. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §10. Replacement C2 design
Replaced the single C2 gate with separate optimization-noise, field-restriction and dynamics questions. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §11. Replacement execution and application follow-up
Field learning was adequate and the target-noise hypothesis was supported; sampling remained qualified. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §12. Prospective C3 corruption-averaging ablation
Registered seven averaged-target C3 fits. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §13. Practical C2 target averaging
Specified clean-conditioned target averaging without a source-distribution oracle. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §14. Final follow-up outcomes and decision
Across 67 synthetic fits, native direct scalar C3 prediction did not beat the quadratic null (MSE 0.02565 vs 0.01964); the free-vector control did best. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §15. Ten-hour continuation: feasibility and failure diagnosis
C3 numerical truncation was not the observed bottleneck. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §16. Numerical robustness of the C2 projection finding
Every projection scheme found two minima and one saddle; none recovered the rare-component minimum. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §17. Replication across labeled subsets
Registered three new labeled subsets for C3 replication. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §18. Genotype-only identification certificate
Two synthetic worlds matching all given labels differ by 17–19 SD on the neighborhood endpoint: unrestricted fourth-order effects are not identifiable. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §19. Dimension diagnostic for the hidden-noise oracle
Posterior noise-level concentration with dimension does not by itself make the oracle field conservative. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §20. Canonical-head and far-field audit
Direct-head field norms decay far from data; vector and dot saturate. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §21. Noisy-phenotype identification check
For noisy or skewed phenotypes, the oracle 64-step root is worse than the mean predictor. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §22. Training-only TrpB replicate audit
Replicate disagreement (RMS 0.0108) is small relative to training-label SD (0.129). No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §23. Conservative-candidate bound in the dimension diagnostic
An explicit conservative candidate bounds the Bayes-relative excess at about 1.8% at D = 512 but is poor in low dimension. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §24. Protein adapter linear-bottleneck audit
All 18 saved adapters have rank 128 with 192 flat directions; 33–60% of oracle field energy lies outside the learned row space. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §25. Full-rank field capacity check
A width-512 scalar cleared the 5% field-NMSE check in all seeds; width 128 did not. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §26. Labeled-subset replication verdict
All 84 replication fits completed; the C3 conclusions replicated across subsets. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §27. Sequence-only FLIP2 overlap audit
All 159,129 measured-primary core sequences match the pinned FLIP2 source after the registered mapping. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §28. Native EqM finite-support check
Nine finite-support fits were verified by independent replay. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §29. Interpretation of the redesigned C2 checks
Separated "does the scalar calculus execute the method" from sampling and generalization questions. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §30. Frozen-field sampling diagnosis
Learned prototype Jacobians were locally contracting; poor global sampling was not a local-instability artifact. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §31. Fidelity verdict and rerun boundaries
Canonical source identity was verified, but the adapter retained only the native head and loss, not the SiT backbone. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §32. Oracle-only scale/cardinality stress diagnostic
Lower-scale finite sources create genuine non-data attractors in the oracle sampling field. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §33. Bounded-range neighborhood certificate check
The §18 information gap survives an outcome-range constraint (worst-case error bound 0.268). No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §34. Exact-source-law distance calibration
Recalibrated finite-source W1 distances against the exact source law. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §35. Input-count-only TrpB coverage audit
All 4,771 frozen genotypes are present with finite input counts; no fitness values were accessed. No neural fit (oracle, analytic or data audit), so the finding does not depend on the adapter fault; its code was removed with `experiments/controlled-fields/`. Full text at commit `c0ce5a9`.

### §36. Frozen C3 state-dependence diagnostic
Free and dot controls genuinely depend on iterative state rather than acting as rescaled regressors. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §37. S1: objective versus landscape on 4×4 Sudoku
The instrument (h-stratified partial Spearman of the energy-weighted geodesic with completion-set Jaccard) is valid: oracle 0.55. The 0.9 fit gate was unattainable for untied predictions, and shuffled-label fits scored small positive values. Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §38. S1b: free baseline and dose–response
Untrained networks score about 0 (±0.1), which explains S1-N. A clue-count energy alone scores highly, so the S1 instrument confounds clue count, especially on sparse boards. Landscape quality tracked objective R² (Spearman 0.91). Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

### §39. S2: clue-count-invariant landscape test (fresh pairs)
Pairs with equal clue count and a shared completion make every clue-count energy score exactly 0 (proved and asserted). On ordinary boards (k 6–10) the oracle scores 0.344 [0.271, 0.510]; on sparse boards it scores −0.171, so sparse pairs cannot test the claim. Trained landscapes rose with objective fit (Spearman 0.83 across 27 final fits) to 34–39% of the oracle, on one curve across kinds and seeds. No objective-matched pair differed (D-2 unsupported). Ran on the faulty MLP-backbone adapter (`models/scalar_eqm.py`: zero SiT blocks, one token); superseded. Full text at commit `c0ce5a9`.

The 27 final S2 points are retained as the **reference curve for §40**. Columns: R² of predicted solvedness on that split's pair boards; L = landscape partial ρ (β = 1); R² on the boards traversed by paths. Free baseline (median untrained): ID +0.009, sparse +0.003. Oracle L: ID 0.344, sparse −0.171. All fits used width 512, supervised, 10k steps, with sizes in training boards.

| Fit | R² ID | L ID | R² sparse | L sparse | R² traversed |
|---|---:|---:|---:|---:|---:|
| mlp/n4000/s0 | -0.241 | 0.064 | 0.400 | -0.001 | 0.333 |
| direct/n4000/s0 | -0.070 | 0.056 | 0.423 | -0.027 | 0.406 |
| dot/n4000/s0 | -0.510 | 0.082 | 0.466 | -0.011 | 0.293 |
| mlp/n16000/s0 | 0.175 | 0.085 | 0.667 | -0.044 | 0.552 |
| direct/n16000/s0 | 0.096 | 0.087 | 0.592 | -0.065 | 0.522 |
| dot/n16000/s0 | 0.196 | 0.079 | 0.684 | -0.061 | 0.571 |
| mlp/n64000/s0 | 0.534 | 0.132 | 0.813 | -0.065 | 0.747 |
| direct/n64000/s0 | 0.457 | 0.126 | 0.780 | -0.104 | 0.718 |
| dot/n64000/s0 | 0.496 | 0.131 | 0.793 | -0.056 | 0.719 |
| mlp/n4000/s1 | -0.266 | 0.042 | 0.449 | 0.006 | 0.333 |
| direct/n4000/s1 | -0.151 | 0.070 | 0.427 | -0.023 | 0.396 |
| dot/n4000/s1 | -0.465 | 0.082 | 0.452 | -0.005 | 0.288 |
| mlp/n16000/s1 | 0.140 | 0.085 | 0.665 | -0.050 | 0.548 |
| direct/n16000/s1 | 0.137 | 0.067 | 0.607 | -0.062 | 0.537 |
| dot/n16000/s1 | 0.026 | 0.073 | 0.656 | -0.065 | 0.523 |
| mlp/n64000/s1 | 0.503 | 0.116 | 0.794 | -0.064 | 0.736 |
| direct/n64000/s1 | 0.455 | 0.125 | 0.767 | -0.093 | 0.720 |
| dot/n64000/s1 | 0.488 | 0.119 | 0.797 | -0.076 | 0.736 |
| mlp/n4000/s2 | -0.224 | 0.044 | 0.451 | -0.019 | 0.347 |
| direct/n4000/s2 | -0.140 | 0.058 | 0.408 | -0.003 | 0.382 |
| dot/n4000/s2 | -0.364 | 0.070 | 0.380 | 0.008 | 0.273 |
| mlp/n16000/s2 | 0.154 | 0.101 | 0.657 | -0.041 | 0.541 |
| direct/n16000/s2 | 0.094 | 0.091 | 0.616 | -0.062 | 0.531 |
| dot/n16000/s2 | 0.173 | 0.106 | 0.695 | -0.081 | 0.574 |
| mlp/n64000/s2 | 0.517 | 0.124 | 0.820 | -0.061 | 0.745 |
| direct/n64000/s2 | 0.467 | 0.130 | 0.763 | -0.092 | 0.721 |
| dot/n64000/s2 | 0.510 | 0.129 | 0.802 | -0.087 | 0.735 |
