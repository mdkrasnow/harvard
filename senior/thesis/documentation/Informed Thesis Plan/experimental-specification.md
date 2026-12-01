# Scalar EqM: experimental reassessment and specification


> **Status — November 19, 2026.** The Scalar EqM adapter used for all prior protein and Sudoku experiments (`models/scalar_eqm.py`) had **no SiT transformer blocks**: one token through a two-layer MLP, with only the canonical head, conditioning and loss. Those experiments are therefore results about an MLP backbone with the EqM objective, not about EqM as published. The adapter and every experiment that depended on it were removed. The affected sections below are stubs; their full text, code and data are at commit `c0ce5a9`. The design and theory sections (Recommendation, §1, §3, §4 and §8) are unaffected and retained. Current work: §40 (S3, complete), §41 (S4, canonical-scale EqM on GPU, complete 2026-11-22) and §42 (S5, solving with the S4 energies, complete 2026-11-25).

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

## 40. Prospective S3: faithful canonical EqM on 4×4 Sudoku (frozen 2026-11-19, before any Phase 3 result)

**Why.** Every earlier EqM result used an adapter with no SiT blocks (see the status note at the top). S3 ports canonical EqM faithfully and asks two questions:
1. Does the real backbone fit the per-board objective better than the MLP?
2. If so, where do its landscapes fall relative to the S2 fit-to-landscape curve (§39 table)?

Code: `models/eqm.py`, plus `experiments/sudoku/{sudoku.py, landscape.py, fit.py, landscape_test.py, figures.py}`.

**Faithful port (verified by asserts before any fit).**
- `models/eqm.py` imports canonical `models.py` and `transport/` unmodified from the hash-verified archive.
- Self-check:
  - EqM-S/2 has 32,963,360 parameters and B/2 has 130,512,416 (paper: 33M, 130M)
  - a 5×4×4 board at `patch_size=1` gives 16 cell tokens
  - `unpatchify` inverts patchify
  - the `direct` field equals −∇E
  - `dot` and `l2` energies match their formulas
  - timm's explicit attention equals its fused kernel. The explicit path is required: energy-mode training needs a double backward through attention, which the fused CPU kernel lacks.
- `landscape.py` reproduces S2's stored oracle distances and its L = 0.3435 exactly, with clue count scoring 0.
- Pinned dependencies: timm 1.0.15 and torchdiffeq 0.2.5.

**Model and recipe.**
- Model: `EqM(input_size=4, patch_size=1, in_channels=5, hidden_size=w, depth=d, num_heads=w/32, class_dropout_prob=0.1, learn_sigma=True, uncond=True, ebm=mode)`. Inputs are one-hot digits standardized per channel on the training pool, the analog of the 0.18215 latent scaling.
- Recipe from upstream `train.py`:
  - AdamW, weight decay 0, default betas, no clipping, batch 256
  - EMA initialized as a copy; decay 0.999, since fewer than 50k steps
  - `create_transport()` defaults: Linear path, velocity target × c(γ)
- Flow Matching: the same SiT with `uncond=False` and target uᵗ without c(γ).
- MLP baseline: 80 → 512 → 512 → 1, SiLU, as in S2.
- The **SiT-regressor control is identical by construction to `direct`/supervised** (same backbone, the canonical scalar readout, the regression loss only), so it isn't trained separately.
- Supervised target: E\* = (log 288 − u)/sd_u. `combined` = supervised + 0.1·EqM, the thesis's Scalar EqM objective.
- Conditional base EqM: 8 quantile bins of u (merged on ties) through `y`. Its prediction is the class whose field is closest to equilibrium.

**Data (dev-diagnostic protocol).**
- Orbit-disjoint pools from `sudoku.pools`. The dev sets are R1-dev (k 6–10, 839 orbits), R2-dev (k 4–10, 879) and sparse-dev (k 3–5, 85).
- The training pool has k 4–10, nested 16k and 64k prefixes, with **every S2 pair board excluded**.

**Forced deviations (Phase 2 benchmark).**
- MPS is not bit-reproducible across identical runs, so all evidence runs on CPU.
- These small attention blocks are overhead-bound: one thread is faster than eight. So fits run as 7 parallel single-thread workers.
- Measured seconds per step, single-thread, 7 workers running at once:

  | Objective | d2 w128 | d4 w128 | d4 w256 |
  |---|---:|---:|---:|
  | supervised | 1.1 | 1.4 | 5.6 |
  | combined | 3.8 | 9.0 | 30 |

- The 12-hour budget is about 300k worker-seconds. Hence:
  - (i) depth 6 dropped
  - (ii) **width 256 dropped for all modes**, beyond the registered drop order, because a single d4 w256 `combined` fit costs about 300k worker-seconds per 10k steps
  - (iii) **steps fixed at 5,000** (the paper trains for about 400k)
  - (iv) depth 4 for supervised arms only. The grid below totals about 230k worker-seconds, about 9 h of wall-clock time on 7 workers.
- These deviations bound S3: a failed gate is a statement about this compute regime, not about EqM at scale. Learning curves are recorded at 1k/2.5k/5k steps to show whether fits are still improving.

**lr.** Locked before the sweep: `direct`/supervised d2 w128, 64k boards, 2k steps, lr ∈ {1e-4 (canonical), 3e-4}. Choose by final EMA R1-dev R²; ties go to 1e-4.

**Phase 3 grid (seed 0 unless noted).**
- `direct`, `dot` and `l2` × {supervised, combined} at d2 w128, 16k and 64k boards
- `direct`/supervised at d4 w128, 64k boards, **seeds 0 and 1** (the largest configuration). Depth-4 `combined` is dropped: about 9 s/step × 5k steps is about 12.5 h for that single job, beyond the wall-clock budget.
- Label-free arms at d2 w128, 64k boards: `direct`, `dot` and `l2` eqm_only; `none` eqm_only and conditional; Flow Matching
- MLP: supervised, 16k and 64k boards, under both the transformers' recipe and its own S2 recipe (lr 1e-3, 10k steps). **The gate uses the stronger MLP**, so the baseline is not handicapped by a recipe tuned for transformers.

**Reported:** dev R², RMSE by clue count and solution class, untied and rounded Spearman with ceilings, training R², EMA vs raw at every checkpoint, and dev R² against parameter count.

**Gate (registered; amended 2026-11-19 before any Phase 3 result).** The best SiT-EqM (EMA, final step) beats the MLP on R1-dev R² by ≥ 0.05, and by more than its seed range (`direct`/supervised d4 w128, seeds 0/1). The gate applies **only to Phase 4b**, the supervised "above the curve" test. Phase 4a runs regardless. Rationale: `notes/landscape-geometry-literature.md`. The label-free test does not depend on objective fit, and it is the comparison Béthune et al. (NeurIPS 2025) leave open for denoising-trained energies.

**§40 amendment after the Phase 2 lr check (2026-11-19, before any Phase 3 result).**
- **lr locked at 3e-4** by the registered rule. Final EMA R1-dev R² was 0.260 against 0.032 for 1e-4; raw weights gave 0.447 against 0.307. Results: `fit-lrcheck.json`.
- **Gate and Phase 4 use raw weights for every model (MLP included); EMA is reported descriptively.**
  - EMA R² swung to −0.78 at 1.5k steps while the raw weights improved steadily.
  - Upstream's decay of 0.9999 averages over about 0.25% of a 400k-step run. At 5–8k steps, decay 0.999 averages over 12–20% of training, including the zero-initialized head's fast initial movement.
  - Scaling the window to the upstream fraction gives decay ≈ 0.92, which is close to raw.
- **Workers: 3, not 7.** Seven single-thread workers contend for memory bandwidth (1.1 s against 0.24 s per supervised d2 step), which lowers total throughput.
- **Steps raised to 8,000**, with checkpoints at 1k, 2.5k, 5k and 8k; the registered 5k checkpoint is kept. The grid is now about 9–10 h of wall-clock time on 3 workers, within the 12-h cap. The fits were still improving steeply at 2k steps.

**Phase 4a: label-free landscapes (runs regardless of the gate).**
- **Arms:** `direct`, `dot` and `l2` eqm_only; `none` eqm_only (base EqM); Flow Matching. All at d2 w128, 64k boards, final EMA. Scored on the S2 pairs (from commit `c0ce5a9`, so reused and disclosed) with the clue-count-invariant instrument at β = 1.
- **Energies:**
  - `direct`, `dot` and `l2`: their own energy.
  - `none`: the Hodge potential of its field on the S2 union graph, using 3-point Gauss–Legendre edge work, reported with its non-conservative fraction. Geodesic claims are restricted to the conservative energies (`direct`, `dot`, `l2`).
  - Flow Matching: the Hodge potential of its velocity field at t = 0.9, near the data end. A single t is a stated limitation.
- **Reported per arm:** L and its sign-flipped L (both registered), each with a CI. Comparisons: EqM vs Flow Matching, and each against the untrained-network null band.
- **Reference row, no training:** the sampler-density energy E = −log p_sampler (defined below), scored on the same instrument.
- **Premise check (registered).**
  - The training sampler's board law is p(b) = (1/7)·|S(b)|/(288·C(16, |b|)) for 4 ≤ |b| ≤ 10. That is the S1 sampler before deduplication and orbit splitting; deduplication flattens the realized pool within each k, monotonically in p.
  - For each label-free energy (the potential for `none` and FM), report Spearman(−E, log p) on union-graph boards with 4 ≤ |b| ≤ 10: pooled, and as the board-weighted mean within clue count.
  - **Within a clue count, log p = log|S(b)| + const = −u + const.** So a density-aligned energy is the *flipped* solvedness oracle on S2's clue-matched strata, and its predicted L is negative on ID (oracle L = +0.344).
  - Readings:
    - Strong positive Spearman: Béthune's density reading carries over to EqM's energy.
    - Weak or no Spearman: the label-free landscape means something else (for example, distance to looking like real data), and the write-up must say so.

**Phase 4b: supervised "above the curve" (only if the gate passes).**
- Score the supervised and combined models with the same instrument.
- **Primary:** each model's residual L − f(R²_ID), where f is the isotonic fit to the 27 S2 points. Use a paired anchor-bootstrap CI and Holm correction across models. "Above the curve" means the CI lies above 0 **and** the residual exceeds the S2 seed range (0.033).
- If a model lands above the curve, it must be confirmed on fresh pairs (S3b) before any claim.

**S3b registration (2026-11-20, after Phase 4 on the S2 pairs, before any fresh-pair result).**
- **Trigger.** On the S2 pairs, `direct`/supervised d4 w128 seed 0 met "above" (residual +0.062, CI [+0.015, +0.089], Holm-significant). Seed 1 had residual +0.059 with CI [+0.009, +0.090] but missed Holm (p = 0.0041 against a threshold of 0.0033).
- **Caveat known before S3b.** Both d4 fits have ID R² ≈ 0.66–0.67, beyond the largest S2 reference R² (0.534). The isotonic curve is clipped flat there, so the residual partly rests on extrapolating a plateau. The S2 points flatten over R² 0.46–0.53 (L 0.116–0.132), so a plateau is plausible but not proven.
- **Fresh pairs.**
  - S2's construction exactly: 300 anchors × 8 partners per split, 1–3 clue-count-preserving swaps, equal k, J > 0, ID k 6–10, shift k 3–5.
  - New seed 20261120.
  - Endpoints exclude every S2 pair board and every training-pool board. Excluding training boards is stricter than S2 and removes any memorization route.
- **Scored:**
  - every supervised and combined fit (raw weights)
  - the oracle
  - the sampler-density row
  - the untrained null band
- **Confirmation family:** the two d4 seeds, Holm-corrected over the two.
- **Confirmed if both hold for a seed:**
  - (i) the residual against the S2 isotonic curve, with R² recomputed on the fresh ID boards, has its anchor-bootstrap CI above 0
  - (ii) the residual exceeds 0.033
  
  The claim is made only if both seeds are confirmed.
- **Descriptive:**
  - residuals for every other fit, a check that the S2 curve transfers to fresh pairs (the S2-like MLPs should sit near 0)
  - L / L_oracle on the fresh pairs
  - paired ΔL of d4 against the depth-2 `direct`/supervised fit at 64k boards, the same architecture family

### §40 outcome (2026-11-20)

**Bottom line.**
- Faithful SiT-backbone EqM fits the per-board objective clearly better than the MLP.
- Its landscape improves in proportion to that fit: it moves *along* the S2 fit-to-landscape curve, not above it. On S2 pairs, the one model above the curve did not replicate on fresh pairs.
- Label-free EqM energies carry almost no completion-set geometry, and they are only weakly aligned with the sampler's density within a clue count.
- **No decoupling of landscape from objective was found in this compute regime.**

**Phase 3: fit.** R1-dev R² on raw weights at the final step; 64k training boards unless noted. Results: `fit-results.json`, `fit-figure.png`.

| Model | Params | R1-dev | R2-dev | sparse | train | RMSE R1 | rounded ρ (ceiling 0.748 untied) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `direct` supervised d4, seed 1 | 1.27M | **0.720** | 0.809 | 0.794 | 0.943 | 0.187 | 0.785 |
| `direct` supervised d4, seed 0 | 1.27M | 0.706 | 0.798 | 0.785 | 0.959 | — | 0.781 |
| `direct` supervised d2 (= SiT-regressor) | 0.68M | 0.672 | 0.781 | 0.763 | 0.886 | 0.202 | 0.764 |
| `dot` supervised d2 | 0.68M | 0.653 | 0.789 | 0.786 | 0.915 | 0.208 | 0.736 |
| MLP, S2 recipe (lr 1e-3, 10k steps) | 0.30M | 0.580 | 0.752 | 0.738 | 0.979 | 0.229 | 0.725 |
| `dot` combined d2 | 0.68M | 0.542 | 0.747 | 0.744 | 0.789 | 0.239 | 0.612 |
| MLP, matched recipe (lr 3e-4, 8k steps) | 0.30M | 0.507 | 0.734 | 0.768 | 0.825 | 0.248 | 0.607 |
| `direct` combined d2 | 0.68M | 0.475 | 0.731 | 0.749 | 0.760 | — | 0.542 |
| `l2` supervised d2 | 0.68M | 0.293 | 0.642 | 0.659 | 0.658 | 0.297 | 0.381 |
| `l2` combined d2 | 0.68M | 0.216 | 0.593 | 0.428 | 0.614 | — | 0.321 |

- **Gate passed.** The best EqM scored 0.720 against 0.580 for the stronger MLP, a margin of 0.140 (≥ 0.05). The d4 seed range was 0.014. Under the originally registered EMA rule the gate also passes (0.751 against 0.602).
- **Backbone and depth.** At depth 2 the SiT beats the MLP by 0.07–0.09 R², and depth 4 adds another 0.03–0.05. R² rises monotonically with parameter count among the `direct` fits.
- **Errors by clue count and class.** The SiT gains concentrate on boards with many completions: in classes 5–8, RMSE is 0.14–0.17 for `direct`, against 0.32 for the MLP. RMSE falls monotonically with clue count for every model.
- **The EqM term costs fit at 64k boards.** `combined` against `supervised`: −0.11 for `dot`, −0.20 for `direct`. At 16k boards, where every model overfits (train R² ≈ 0.99), `dot` combined beats `dot` supervised (0.461 against 0.387).
- **`l2` underperforms throughout**, consistent with the stationary point of its zero-readout head. Its training R² is about 0.66.
- **Not converged.** `dot` and `direct` were still rising at 8k steps; upstream trains for about 400k.
- **No objective R² for the label-free arms.** `eqm_only` energies have an arbitrary scale and orientation. `none` and FM define no energy.
- **EMA at decay 0.999** tracks raw weights by 8k steps for `dot` and `direct`, and is still unstable for `l2`.

**Phase 4a: label-free landscapes** (S2 pairs, ID split; untrained null band [−0.020, +0.022]; oracle +0.344). Results: `landscape-results.json`, `landscape-figure.png`.

| Arm | L | L flipped | premise ρ pooled / within-k | non-conservative fraction |
|---|---:|---:|---:|---:|
| `direct` eqm_only | −0.023 | +0.050 | −0.83 / +0.14 | — |
| `dot` eqm_only | −0.026 | +0.053 | −0.83 / +0.18 | — |
| `l2` eqm_only | −0.034 | +0.066 | −0.83 / +0.22 | — |
| `none` eqm_only (Hodge) | −0.037 | +0.079 | −0.83 / +0.23 | 0.068 |
| Flow Matching, t = 0.9 (Hodge) | +0.031 | −0.040 | −0.82 / −0.18 | 0.067 |
| sampler density −log p | −0.325 | — | +1 / +1 | — |

- Every label-free arm is within about 0.08 of the null band. The best flipped arm reaches about 23% of the oracle. The raw orientation tilts slightly toward the density-aligned (negative) side, as the premise predicts, but only weakly.
- **Premise check, weak reading.** Within clue count, Spearman(−E, log p) is only +0.14 to +0.23 for EqM. The pooled value of −0.83 is driven by clue count. So Béthune's density reading carries over only faintly. Whatever the label-free landscape encodes, it is mostly neither density nor completion geometry.
- **EqM against FM.** The paired differences are about 0.06 in magnitude: EqM sits below FM on ID and above it on shift. The smallest p is 0.0067, and none survives Holm across the 8 tests.
- **Curl.** `none` and FM fields are about 7% non-conservative on the union graph.

**Phase 4b and S3b: supervised energies against the S2 curve.**
- **S2 pairs.**
  - `direct` supervised d4, seed 0, met "above": residual +0.062, CI [+0.015, +0.089], Holm p = 0.0011.
  - Seed 1 had residual +0.059 but missed Holm.
  - Every other fit lay on the curve.
  - Both d4 fits had R² beyond the largest S2 reference R² (0.534), where the curve is extrapolated flat.
- **S3b, fresh pairs** (seed 20261120; endpoints disjoint from S2 pairs and from the training pool; oracle L = 0.547). Results: `landscape-confirm.json`.
  - **Not confirmed.**
    - d4 seed 0: residual −0.002 [−0.044, +0.027], p = 0.92.
    - d4 seed 1: residual −0.001 [−0.044, +0.027], p = 0.95.
  - **The S2 curve transfers.** All 16 supervised and combined fits, the MLPs included, have residuals in [−0.025, +0.013], except `dot` combined at 16k (−0.049).
  - **Depth 4 against depth 2.** d4 beats d2 `direct` by ΔL = +0.027 (paired p ≤ 0.003), with ΔR² ≈ +0.09–0.13 on the same boards. The gain is in line with the curve's slope.
  - **L / L_oracle** ranges from 0.11 to 0.24.

**Faithfulness: every deviation from canonical EqM.**

| Item | Canonical (raywang4/EqM) | S3 | Why |
|---|---|---|---|
| Model code | `models.py`, `transport/` | Unmodified, imported from the hash-verified archive (`45b9556`, which adds `direct`) | — |
| Input | 32×32×4 VAE latents, scaled 0.18215 | 5×4×4 one-hot, standardized per channel | Board representation |
| Patch size / tokens | 2 / 256 | 1 / 16 cells | One token per cell |
| Size | S/2 to XL/2 (33M–675M) | width 128, depth 2/4 (0.68M/1.27M) | CPU budget. Width 256 and depth 6 dropped (§40) |
| Training length | ~400k steps | 8k steps (the S2-recipe MLP: 10k) | 12-h CPU budget. Fits not converged |
| lr | 1e-4 | 3e-4 | Registered lr check |
| EMA | 0.9999, used for evaluation | 0.999; **raw weights** for the gate and Phase 4 | Window too long for 8k steps (amendment) |
| Attention kernel | fused SDPA | explicit softmax(QKᵀ/√d)V | Double backward on CPU. Equivalence asserted |
| Hardware | GPU, multi-node | CPU, 3 single-thread workers | MPS not deterministic |
| `l2` readout init | zero | xavier | Zero is a stationary point of `l2` |
| Conditioning | class labels | uncond (y = 0). The conditional arm uses 8 quantile bins of u | No classes in Sudoku |
| Flow Matching readout | sampler at all t | velocity field at t = 0.9 only, via Hodge potential | Single-t limitation |
| SiT-regressor | — | identical to `direct`/supervised | By construction |
| Batch, optimizer, transport | AdamW wd 0, batch 256, Linear path, c(γ) | same | — |

**Disclosures.**
- The `fit-states.pt` key omits lr, so the two MLP recipes at each size share a key. The stored MLP states are the S2-recipe fits, the ones the gate and Phase 4 use; the log confirms they finished last. The matched-recipe MLP metrics are intact in `fit-results.json`, and their weights were not kept (each is a 30-s deterministic refit).
- Phase 4a used raw weights, not "final EMA" as first written, per the amendment.

## 41. Prospective S4: canonical-scale EqM on GPU (registered 2026-11-20, before any GPU result)

**Why.** Every S3 null is bounded by its compute: about 1M parameters and 8k steps, about 2% of upstream's training length. S4 reruns the decisive arms at the canonical EqM-S scale and length on FASRC A100s. It asks:
- **(a)** Does the label-free landscape L rise as generative quality rises with scale and training?
- **(b)** Do supervised landscapes move above the fit-to-landscape curve at scale?

**Arms (`fit.S4_GRID`, 20 runs).**
- Label-free:
  - `dot` eqm_only
  - `direct` eqm_only
  - `none` eqm_only (base EqM)
  - Flow Matching
- Supervised: `direct`, the curve check and SiT-regressor.
- Sizes:
  - **S**: canonical EqM-S, width 384, depth 12, 6 heads of 64.
  - **M**: width 256, depth 6, 4 heads.
- Seeds 0 and 1 for both sizes.
- Everything else is as in S3: patch size 1, 16 cell tokens, one-hot standardized per channel, `uncond`, class dropout 0.1, `learn_sigma`, and the l2-free arm set.

**Recipe: fully canonical.**
- AdamW at lr 1e-4, weight decay 0, batch 256, no clipping.
- EMA 0.9999, initialized as a copy.
- `create_transport()` defaults.
- 200k steps, evaluated at 5k, 10k, 25k, 50k, 100k and 200k.
- **EMA weights are primary from 50k steps on.** Before that, and throughout, raw weights are reported.
- **Sampler:** upstream `sample_gd.py` GD, 250 steps at step size 0.003 (the paper's B/2 value). Flow Matching uses Euler with 250 steps over t from 0 to 1. Decoding is argmax over the 5 channels per cell.

**Data (`fit.s4_prepare`, deterministic).**
- The dev sets are exactly S3's.
- The training pool is 4,000,000 i.i.d. S1-sampler draws with k from 4 to 10, seed 41001, and is **not deduplicated**, so it keeps the sampler law.
- The pool is conditioned on two exclusions:
  - every board must lie outside every orbit of the dev boards;
  - no board may be an endpoint of any S2 or S3b pair.
- 200k × 256 steps is about 13 passes over the pool.
- Standardization and sd_u are computed on this pool.

**Generative quality,** for label-free arms at every evaluation, on 4,096 samples:
- the valid fraction (at least one completion);
- the total-variation distance between the sampled clue counts and the sampler's uniform law on k = 4–10;
- the fraction of samples that copy a training board;
- the within-k density ρ (§40 premise check).

The baseline is the S3 label-free fits (`samples-baseline.json`).

**Landscape.**
- **Instrument:** the §40 instrument, unchanged, scored on both the S2 pairs and the S3b fresh pairs.
- **What each arm contributes:**
  - `dot` and `direct`: their energy on the union graph.
  - `none` and Flow Matching: the HodgeRank potential of their edge work (FM at t = 0.9), reported with the non-conservative fraction.
- **Bootstrap:** 1,000 anchor-cluster replicates at the final step, 200 at interim steps. Interim results are descriptive only.

**Reference curves for (b).**
1. The S2 curve: the isotonic fit to §39's 27 points, as in §40.
2. **New: the noisy-oracle curve (`landscape.noisy_oracle`).**
   - E = −u + σ·sd(u)·ε, with ε i.i.d. N(0, 1) per board.
   - σ ∈ {0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5}, 3 noise seeds, isotonic fit of L_id on R²_id.
   - It is computed separately on each pair set.
   - It is the exact null for "landscape explained by fit with unstructured errors". It covers every R², which fixes S3's flat-extrapolation problem.

**Primary test (b).**
- For each supervised run at its final step (EMA), take the residual of L_id against each curve, with a paired anchor-bootstrap CI, Holm-corrected across the supervised runs.
- **"Above"** requires both of these, on both curves, on the S3b pairs:
  - the CI lies entirely above 0;
  - the residual exceeds 0.033.
- Any "above" result must be confirmed on new fresh pairs (S4c: S2's construction, seed 20261121, endpoints disjoint from S2, S3b and the S4 pool) before any claim.

**Primary test (a), label-free.**
- Track L_id and flipped L_id against generative quality across checkpoints and sizes, per arm. Report Spearman correlations over all checkpoints (descriptive), plus the final-step L against the untrained null band from §40.
- **EqM vs Flow Matching:** a paired bootstrap at the final step, Holm-corrected across arms and splits.

**Readings fixed in advance.**
- **Positive:** L rises with generative quality, and at the final step it clears the null band with a CI excluding 0.
- **Clean negative:** generative quality is good (valid fraction ≥ 0.9, TV ≤ 0.1) but L stays within ±0.05 of the null band.
- **Strong claim:** a supervised run is above both curves and confirmed on S4c.
- **Inconclusive:** generative quality stays poor (valid fraction < 0.9), and this is reported as such.

**Compute and engineering.**
- **Partitions:** `gpu_test` for smoke runs; `gpu_requeue` with a pinned full A100 80GB for production. At most 8 A100s concurrently, at most 600 GPU-hours, outputs on netscratch capped at 50 GB.
- **Preemption:**
  - atomic checkpoints every 10 minutes and on SIGTERM or SIGUSR1, holding model, EMA, optimizer, step, every RNG state and the sampler position;
  - resume from the run's own newest valid checkpoint, chosen by mtime;
  - deterministic CUDA (`use_deterministic_algorithms`, cuBLAS workspace config);
  - run directories named by run, not by job ID.
- **Gates before launch:**
  1. Canonical asserts still pass.
  2. Kill-and-resume equivalence: bit-identical model, EMA and optimizer, on CPU and on GPU.
  3. Dump scoring reproduces stored S3 L exactly.
  4. A GPU smoke run, including a forced `scontrol requeue`.
  5. A benchmark that freezes the grid.
- **Budget-cut order:**
  1. the second seed of M;
  2. M entirely;
  3. the final step reduced to 100k.

**Phase A baseline (2026-11-20, CPU, before any GPU result; `samples-baseline.json`).** The S3 label-free fits (d2 w128, 8k steps) are poor generative models.
- Valid fraction, raw / EMA:

  | Arm | raw | EMA |
  |---|---:|---:|
  | `l2` | 0.49 | 0.40 |
  | `dot` | 0.42 | 0.36 |
  | `none` | 0.37 | 0.31 |
  | `direct` | 0.35 | 0.31 |
  | Flow Matching | 0.28 | 0.22 |

- Clue-count TV: 0.14–0.21. The sampler itself scores 1.00 valid and TV 0.013.
- Training copies: ≤ 0.8%.
- **Under the readings above, the S3 label-free null is therefore *inconclusive* (valid < 0.9), not a negative.** That is the case S4 exists to resolve.

**§41 gates and grid freeze (2026-11-20, before launch; no S4 result yet).**
- **Gate 1 (CPU) passed.**
  - The canonical asserts pass.
  - Kill-and-resume is bit-identical (model, EMA, optimizer) for `dot`, supervised `direct` and FM.
  - The dump-scoring path reproduces the stored S3 L, flipped L, CI and premise check exactly.
  - The refactored `edge_work` is identical to the S3 code.
- **Gate 2 (GPU) passed.**
  - The environment uses torch 2.6.0+cu124 on an A100 with driver 610.
  - Kill-and-resume is bit-identical on CUDA under deterministic kernels.
  - A forced `scontrol requeue` mid-eval auto-resumed on another node at the step-150 checkpoint, after Slurm's ~3-minute BeginTime delay.
  - The supervised smoke run ran end to end.
- **Engineering amendments made during gate 2:**
  1. **TF32 matmuls enabled, as upstream `train.py`.** Deterministic; evaluation is 3× faster. Smoke R² changed in the 3rd decimal place.
  2. **Fields evaluated without an autograd graph when ebm = none, as upstream `sample_gd.py`.** Values are identical.
  3. **The checkpoint is written before each evaluation, and on resume a missing evaluation is redone.** Previously a preemption during an evaluation lost the training since the last checkpoint.
  4. **The standardization is cast to float32,** S3's convention.
- **Benchmark** (A100, TF32, single process; peak memory ≤ 4 GB). Seconds per step:

  | Size | `dot`/`direct` eqm_only | `none`, FM, supervised |
  |---|---:|---:|
  | S (32.5M params) | 0.18 | 0.098 |
  | M (7.4M params) | 0.10 | 0.063 |

  Evaluation cost per checkpoint, both weight sets:

  | Arm | S | M |
  |---|---:|---:|
  | energy arms | ≈ 7.5 min | ≈ 2.5 min |
  | `none` and FM edge work (≈ 29M field evaluations) | ≈ 68 min | ≈ 22 min |
- **Frozen grid:** all 20 runs of `fit.S4_GRID` at 200k steps, evaluated at 5k, 10k, 25k, 50k, 100k and 200k.
  - The estimated cost is ≈ 157 GPU-hours against the 600 cap, so no registered cut applies.
  - **Submission:** one array, 20 tasks, at most 8 concurrent, one run per A100 80GB on `gpu_requeue`.

**§41 amendment (2026-11-20 16:00, before any production result): GPU request.**
- **What happened.** The pinned request (`--gres=gpu:nvidia_a100-sxm4-80gb:1`, 2-day limit) sat 2.2 h on Priority while whole A100-80GB nodes were idle. Recent starts on `gpu_requeue` were almost all untyped `gpu:1` requests.
- **Resubmitted as `--gres=gpu:1 --constraint=a100`**, with a 12-h limit so backfill can place the tasks.
  - Node feature `a100` covers full A100 cards only: 80 GB and 40 GB SXM4, never the `a100-mig` slices.
  - Peak memory is ≤ 4 GB, so either card fits. Both have the same architecture (sm80) and kernels.
- **A timed-out run** checkpoints on SIGTERM and is resubmitted; it resumes from its own checkpoint.
- **Not changed:** the partition, the caps, and the model or recipe.

**§41 amendment (2026-11-20 23:40, before any production result): resumable evaluation.**
- **Why.** The first production allocation was preempted after about 10 minutes, 43 s into its step-5000 evaluation; the pre-eval checkpoint held. An S-size `none`/FM evaluation takes about 68 minutes, so under frequent preemption it might never finish.
- **Change.** Landscape inputs are now computed in blocks of 1M edges or boards (`fit._blocked`). Each block is saved atomically and reused on resume, and the partial cache is deleted once the eval dump is written.
- **Verified:** an interrupted-then-resumed evaluation is identical to an uninterrupted one, for both edge work and energies. Nothing else changes.

### §41 outcome (2026-11-22)

**Bottom line.**
- **At canonical scale, the supervised landscape is still explained by the objective fit.**
  - Every supervised run reaches R² ≈ 1.000 and lands exactly on the noisy-oracle curve.
  - The only "excess" is against the S2 curve, which is extrapolated flat beyond R² 0.53. That is the artefact the second curve was registered to catch.
- **Label-free training changes the picture qualitatively.**
  - The scalar-energy EqM variants (`dot`, `direct`) learn a landscape whose geodesics strongly track completion-set geometry: |L| ≈ 0.20–0.29, CIs far from 0. In S3 the comparable figure was about 0.05, inside the null band.
  - Base EqM does so weakly, and Flow Matching not at all.
- **But the orientation and size are those of the training density.**
  - Within a clue count, density is a function of solvedness (log p = −u + const). So the energies that learn the density inherit its geodesics, at 55–78% of the exact density's own L.
  - That is consistent with their within-k density correlation of about 0.8.
- **No arm shows relational structure beyond what a per-board quantity (solvedness or density) explains.**

**Compute.**
- 20/20 runs reached 200k steps with every evaluation written.
- Total: 98.5 GPU-hours (cap 600) and 28 GB netscratch at peak (cap 50).
- Preemption and requeue happened many times, about 3–6 restarts per task. One node fault (task 12, "CUDA device busy or unavailable" at startup) was resubmitted once with the node excluded.
- The array throttle stuck after requeues. It was replaced by holding one task, and the 8-GPU cap was kept throughout.

**Generative quality** (EMA, 200k steps, 4,096 samples; `s4-results.json`).
- Every label-free run is a good generative model: valid fraction 0.988–0.998, clue-count TV 0.018–0.046.
- Training copies are 0.33–0.34, equal to the base rate for fresh sampler draws (0.346), so there is no memorization.
- That compares with the S3 baseline of 0.22–0.49 valid. **The registered "inconclusive" reading no longer applies.**

**(b) Supervised `direct`** (EMA, final step). R² ≈ 1.000 on ID endpoints. L = 0.283 on S2 pairs and 0.212 on S3b, identical across S/M and both seeds.

| Reference curve | Residual on S2 | Residual on S3b |
|---|---:|---:|
| S2 curve | +0.151 | +0.080 |
| Noisy oracle (registered, including σ = 0) | −0.060 [−0.119, −0.027] | −0.32 to −0.34 |

- **"Above" fails for all four runs**, so S4c was not triggered.
- **The σ = 0 point of the noisy-oracle curve is the exact oracle.** Its L is inflated by exact ties in solvedness: 0.547 on S3b, falling to 0.208 at σ = 0.1 (R² 0.96).
- **Descriptively, against the σ ≥ 0.1 part of the curve, the trained models sit on it:** 0.283 vs 0.277 (S2), 0.212 vs 0.208 (S3b).
- **Reading: at near-perfect fit, the landscape is that of the true objective plus small unstructured error, and nothing more.**

**(a) Label-free** (EMA, final step; S3b pairs, then S2 pairs in parentheses).

| Arm (S and M, seeds 0/1) | L_id | flipped L_id | within-k density ρ | non-conservative fraction |
|---|---:|---:|---:|---:|
| `dot` eqm_only | −0.158 to −0.163 (−0.199 to −0.211) | +0.209 to +0.216 (+0.280 to +0.287) | 0.81–0.83 | — |
| `direct` eqm_only | −0.152 to −0.164 (−0.185 to −0.207) | +0.198 to +0.209 (+0.268 to +0.286) | 0.79–0.82 | — |
| `none` eqm_only (base EqM) | −0.018 to −0.084 | +0.023 to +0.134 | 0.23–0.48 | 0.006–0.019 |
| Flow Matching | −0.043 to −0.004 | −0.005 to +0.037 | ≈ 0 | 0.006–0.054 |
| Exact sampler density, −log p (reference) | −0.307 (−0.325) | +0.385 (+0.368) | 1 | — |

- **Untrained-network bands:** S2 [−0.020, +0.022]; S3b [−0.036, +0.040].
- **`dot` and `direct`:** L rises with generative quality. Spearman over checkpoints between validity and flipped L is 0.78–0.97. At the final step the CIs exclude 0 and lie far outside the null band. **This meets the registered "positive" reading.**
- **Flow Matching:** good quality, L within ±0.05 of the null band. **This meets the registered "clean negative" reading.**
- **Base EqM:** intermediate.
- **EqM vs FM** (paired bootstrap, Holm within each pair set): 25 of 48 tests reject.
  - Every `dot` and `direct` vs FM ID comparison rejects on both pair sets, with ΔL −0.11 to −0.25. In the registered (unflipped) orientation these arms sit further from 0 than FM, below it, as density alignment predicts.
  - Base EqM vs FM rejects in only 1 of 8 ID comparisons.
- **Mechanism.**
  - **Premise check:** the scalar EqM energies are density-aligned, within-k ρ ≈ 0.8. That is Béthune et al.'s reading, now holding for a denoising-trained, time-independent EqM energy at scale. It held only faintly at S3's scale (ρ ≈ 0.2).
  - **Why density gives geodesic structure here:** within a clue count, density is a monotone function of solvedness. So the label-free landscape is a noisy version of the density landscape. It recovers 55–78% of the exact density's L, in the orientation density predicts (negative unflipped).
  - **What the label-free arms do not show:** geometry beyond what the density, a per-board quantity, already carries. A test of *beyond density* needs a density-matched null (the analogue of the noisy-oracle curve with −log p in place of −u). That was not registered, and it is the natural next instrument.

**Faithfulness: deviations from canonical EqM in S4** (S3's table in §40 otherwise applies).

| Item | Canonical | S4 | Why |
|---|---|---|---|
| Size | S/2–XL/2 | S (width 384, depth 12, 6 heads: 32.5M) and M (7.4M) | S is canonical; M is the scaling arm |
| Steps | ~400k | 200k | Budget. Quality saturated (valid ≥ 0.99) |
| lr, EMA, batch, optimizer, transport | 1e-4, 0.9999, 256, AdamW wd 0, Linear + c(γ) | same | — |
| Precision | TF32 (upstream `train.py`) | TF32, deterministic kernels | Upstream setting; resume bit-exactness |
| Sampler | `sample_gd.py` GD, 250 steps, step 0.003 (B/2) | same; FM uses Euler over 250 steps | — |
| Tokens / input | 256 latent patches | 16 cell tokens, standardized one-hot | Sudoku board |
| Hardware | multi-GPU DDP | 1 × A100 (40/80 GB) per run, preemptible | Allocation policy |
| Data | ImageNet latents | 4M i.i.d. sampler draws, dev orbits and eval endpoints excluded | Board law = sampler law |

## 42. Prospective S5: Sudoku solving with the S4 energies (registered 2026-11-25, before any model is run)

**Question.** Can the S4 energies guide a puzzle to a *correct* full grid, and does `direct` beat `dot`? S4 measured geometry; this measures use. No training: the final (200k-step) EMA weights of the S4 runs are used as they are (`solve.py`).

**Models.**
- **Primary:** label-free `direct` and `dot` eqm_only, sizes S and M, seeds 0 and 1 (8 runs).
- **Reference:** supervised `direct`, S and M, seed 0.
- **Continuous method only:** base EqM (`none`) and Flow Matching, S seed 0 (no scalar energy, so no greedy method).
- Standardization from the S4 data (`s4-data.npz`). Forward passes on the local Apple-silicon GPU (MPS, float32).

**Puzzles.** The held-out R2-dev (k 4–10, 4,000 boards) and sparse-dev (k 3–5, 2,000) sets from `sudoku.pools`, orbit-disjoint from the training pool, merged and deduplicated by code. Every result is reported overall and stratified by clue count k and by unique (|S| = 1) vs multi-solution.

**Methods.**
1. **Greedy energy-guided completion (primary).** At each step, score every one-digit addition (blank cell × 4 digits) by the model energy and take the lowest-energy child (first index on ties); repeat until all 16 cells are filled. **Success:** the final grid is in S(puzzle) (exact). The label-free energies are density-aligned (−E ≈ log p, §41). Within a clue count, log p = log|S(b)| + const, and a contradictory board has p = 0. So the *exact* density energy keeps the board solvable at every step and solves 100%. Greedy solving therefore tests whether the learned energy ranks consistent children above contradictory ones, step after step.
2. **Continuous descent (secondary).** Clue cells are clamped to their standardized one-hot; the blanks start from N(0, I). Run the canonical sampler (`fit.sample_boards`: GD with `fit.GD_STEPS`, `fit.GD_STEPSIZE`; FM by Euler, with the clue cells replaced by the path interpolant at each t). Decode by argmax. Report the filled fraction of blanks, correct-among-filled (a filled cell counts as correct if the puzzle plus that one digit is still solvable), the solvable fraction of the decoded board, and the full-solve rate. It is run on a stratified subset of 1,200 puzzles (150 per k for k = 3–10, fixed seed). Prediction: the label-free models were trained on partial boards with k 4–10, so they should leave many blanks.

**Baselines** (32 rollouts per puzzle; the per-puzzle success probability is the mean):
- **random:** uniform over all (blank cell, digit) additions;
- **local-rules:** uniform over additions with no row, column or box conflict; a dead end (no legal addition) is a failure;
- **oracle:** uniform over additions that keep the board solvable. It must score 100%.

**Metrics.**
- Solve rate (primary).
- Steps to the first error, i.e. the first addition that leaves the board with no completion.
- Still-solvable at k = 10 (the last in-range clue count), for puzzles with k < 10.
- **Energy-ranking AUROC.** At the puzzle's initial board, P(E(valid child) < E(invalid child)) over its 4(16 − k) one-step additions. This is the mean over puzzles that have both kinds of child.

**Statistics.** Paired bootstrap over puzzles: 2,000 replicates, seed 20261125.
- **`direct` vs `dot`:** solve-rate difference within each matched (size, seed), with a 95% CI. **Consistent** means all four differences have the same sign and all four CIs exclude 0. Otherwise the reading is a **tie**.
- **Each greedy model vs local-rules:** per-puzzle success minus the local-rules success probability. Two-sided bootstrap p, with Holm across the 10 greedy models. An arm "beats local-rules" if all of its runs reject with a positive difference.

**Fixed readings.**
- **`direct` > `dot` consistently:** a utility argument for `direct`.
- **Tie, both beat local-rules:** both energies learned the constraints. `direct` is "as capable while unconstrained" (no parametric form tied to the field).
- **Neither beats local-rules:** the energies do not encode constraints beyond the local rules.
- **`dot` > `direct` consistently:** reported as is, as evidence against `direct`'s utility on this task.
- **Disclosed limits:**
  - Boards with k > 10 are outside the training range, and so are contradictory boards (the training pool holds only consistent boards). Greedy completion runs to k = 16, so its later steps extrapolate; still-solvable at k = 10 is the in-range read.
  - The supervised energy was never shown a contradictory board (u = ∞ there), so it may rank contradictions as "very solved".

**Gates (before any model).** `solve.py` self-tests:
- the oracle scores 100%;
- the random and local-rules Monte Carlo rates match the exact success probabilities (brute-force recursion) on small puzzles;
- greedy with a handcrafted energy scores 100%. The energy is −u restricted to solvable boards (+∞ on contradictions), and the exact density energy u does the same.

Then a smoke run: 1 model, 100 puzzles, both methods. Then the full runs.

### §42 outcome (2026-11-25)

**Bottom line.**
- **Registered verdict: tie.** The `direct` − `dot` differences have opposite signs across sizes, so the result is not "consistent". The tie hides a large size interaction:
  - At size S, `direct` fails: it solves 6.5–8.1%, against 88–93% for `dot`.
  - At size M, `direct` solves 100% in both seeds; `dot` solves 95.4% and 100%.
- **Fixed reading: none applies exactly.** Only `dot` beats local-rules in every run. `direct` beats it at M and is far below it at S. That is the unregistered case "tie; only `dot` beats local-rules".
- **No evidence here that `direct` is more useful than `dot`.** Its unconstrained energy can be the best solver (M) or nearly useless (S) under the same recipe.
- **Within the training range, both label-free energies have learned the constraints.**
  - At the puzzle itself, the energy-ranking AUROC is ≥ 0.9997 for every label-free run.
  - Every label-free run keeps 100% of puzzles solvable through k = 10.
  - Every greedy error happens at k ≥ 11, beyond the training range. The mean first error comes about 6 additions in.
  - So what separates the runs is how the energy **extrapolates to boards denser than any training board**. It is not whether the energy encodes the rules.

**Compute.** 2 `gpu_test` jobs (A100 40GB), about 35 GPU-minutes, on 5,925 deduplicated puzzles. Continuous descent used the 1,200-puzzle stratified subset. An analysis-stage serialization bug was fixed after the models had been scored; the cached per-model results were reused unchanged.

**Greedy completion** (exact success; `solve-results.json`).

| Model | Solve | Unique / multi | AUROC (initial board) | Solvable at k = 10 | vs local-rules (Δ, Holm) |
|---|---:|---:|---:|---:|---:|
| `direct` S s0 / s1 | 0.081 / 0.065 | 0.065 / 0.093; 0.035 / 0.088 | 0.9997 / 1.0000 | 1.000 | −0.21 / −0.23 (rejects, below) |
| `direct` M s0 / s1 | 1.000 / 1.000 | 1 / 1 | 0.9998 / 0.9998 | 1.000 | +0.71 / +0.71 |
| `dot` S s0 / s1 | 0.925 / 0.879 | 0.86 / 0.97; 0.79 / 0.95 | 1.0000 / 1.0000 | 1.000 | +0.63 / +0.59 |
| `dot` M s0 / s1 | 0.954 / 1.000 | 0.91 / 0.99; 1 / 1 | 0.9999 / 0.9999 | 1.000 | +0.66 / +0.71 |
| supervised `direct` S / M (s0) | 0.000 / 0.000 | 0 / 0 | 0.589 / 0.555 | 0.047 / 0.024 | −0.29 (rejects, below) |
| random (32 rollouts) | 0.000 | 0 / 0 | — | 0.040 | — |
| local-rules (32 rollouts) | 0.292 | 0.447 / 0.176 | — | 0.312 | — |
| oracle (32 rollouts) | 1.000 | 1 / 1 | — | 1.000 | — |

- **`direct` − `dot`, paired, per (size, seed):**

  | Size, seed | Δ | 95% CI |
  |---|---:|---|
  | S s0 | −0.844 | [−0.853, −0.834] |
  | S s1 | −0.814 | [−0.824, −0.803] |
  | M s0 | +0.046 | [+0.041, +0.051] |
  | M s1 | 0 | both solve every puzzle |

- **Local-rules** improves with clue count, from 0.08 at k = 3 to 0.77 at k = 10. Both `dot` sizes and `direct` M are near-flat in k.
- **The supervised energy behaves as the registration feared.** It was fit to solvedness on consistent boards only, so it ranks contradictory additions as "more solved": AUROC 0.56–0.59, and the first error comes at step 1 in 67–71% of puzzles. Fit (R² ≈ 1) does not transfer to the solving task. The label-free density energy is the one that solves.

**Continuous descent** (1,200 puzzles; the clamped canonical sampler).

| Models | Blanks filled | Correct among filled | Decoded board solvable | Full solves |
|---|---:|---:|---:|---:|
| Label-free EqM, all sizes and seeds | 25–28% (≈ 2.7 cells) | 0.84–0.90 | 0.83–0.98 | 0 |
| FM | 32% | 0.67 | 0.54 | 0 |
| Supervised | 40% | 0.35 | 0.05 | 0 |

- As predicted, the label-free samplers produce training-like partial boards and stop adding clues. Continuous descent is not a solver for these models.

**Mechanism and caveats.**
- **The `direct` S failure is a failure to extrapolate, not a failure to learn the constraints.**
  - In range (k ≤ 10), `direct` S is as good as `dot`: AUROC 1.000, and 100% still solvable at k = 10.
  - Its errors start at k ≈ 11–12. Greedy completion needs energies on boards denser than any training board, and contradictory boards are likewise never seen in training.
  - Why `dot`'s parametric form (E = −x·G(x)) extrapolates more stably at S, while the free scalar head does not, is unexplained. Per-k AUROC along the trajectory for k = 11–15 would localize it, but it was not registered.
- **"Solve rate" mixes in-range constraint learning with out-of-range extrapolation.**
  - The registered in-range read, still-solvable at k = 10, is saturated (1.000) for every label-free run, so it cannot separate `direct` from `dot`.
  - A solving test confined to the training range needs models trained on denser boards (k up to 15). That would be a new study.
- **Sample size:** two seeds per cell. The M s0 difference (+0.046) has a tight CI, but over puzzles only; seed-to-seed variation (for example `dot` M: 0.954 vs 1.000) is of the same order.

## 43. Prospective P1: Poelwijk pilot, evolvability on a measured landscape (registered 2026-11-27, before any metric or model is computed on the data)

**Why.** The Sudoku studies (§40–§42) found two things:
- landscapes are explained by the objective fit;
- label-free energies learn the density and the constraints.

The thesis question moves to proteins: **when the fit is good, does the learned landscape predict an applicable property, evolvability on a measured landscape, beyond what the fit alone predicts?** Poelwijk et al. (2019) is the pilot. It has 8,192 = 2^13 genotypes, a complete binary cube with every genotype measured, so the ground truth is exact on the measured labels. Its job is to build and validate the pipeline before TrpB and GB1. It is not the thesis result.

**Data** (`experiments/poelwijk/poelwijk.py`, from the hash-verified `sources.zip`, as in `eda.ipynb`).
- f = published combined brightness, trial 1. Trial 2 is replication only.
- Units: the red parent's brightness.
- The 13 binary sites give each genotype 13 one-step neighbors.

**Evolvability (exact, per genotype, on a given graph and landscape f).** m = 0.05 is the improvement margin, in red-parent units.
1. **Primary: expected adaptive-walk gain W(g) − f(g).** A random adaptive walk moves to a uniformly chosen neighbor whose f exceeds the current value by more than m, and stops at a local optimum. W(g) is its expected final f. It is computed exactly by dynamic programming over the improvement DAG, with no simulation noise. This is simulated evolution on a measured landscape, not laboratory evolution.
2. **Secondary:**
   - beneficial fraction: the share of neighbors with f(n) > f(g) + m;
   - best one-step gain: max(0, max_n f(n) − f(g)).

**Splits: whole held-out regions.** Eight folds. Fold i holds out the 1,024-genotype subcube on which the three sites with the most global effect take the i-th of their 8 joint values. That effect is ranked by the absolute mean difference in f between the bit's two alleles. The ranking is a data-only choice and is disclosed.
- Models train on the other 7,168 genotypes.
- Evolvability for held-out genotypes is computed on the held-out subcube's own graph: a 10-regular cube, with walks confined to it. **Every node the evaluation touches is unlabeled for the model,** so train and test labels never mix inside a walk.

**Score.** For a predictor f̂:
- **Fit:** R² of f̂ on the held-out subcube.
- **Landscape score:** Spearman(evolvability computed on f̂, evolvability computed on f), over the held-out genotypes.
- Both are pooled over folds as a genotype-weighted mean, with a fold-level bootstrap. Across the 8 folds, the score is reported per fold and as a mean.

**References** (no model training).
1. **Noisy oracle:** f̂ = f + σ·sd(f)·ε, with ε i.i.d. N(0, 1) per genotype. σ ∈ {0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2}, 3 seeds. An isotonic fit of the landscape score on R² gives the "landscape explained by fit, with unstructured errors" curve, exactly as in §41.
2. **Replicate ceiling:** f̂ = trial 2 rescaled by a through-origin fit. This is the measurement-noise limit of the score.
3. **Baselines** (trained on the 7 folds, ridge with the penalty chosen by inner CV on training folds only):
   - additive: one coefficient per site;
   - pairwise: additive plus all 78 pairwise terms.

**Phase 1 (this registration): metric, references and baselines only.** It establishes:
- whether the metric is non-trivial: the additive and pairwise baselines should not already sit at the replicate ceiling;
- where the noisy-oracle curve lies.

**Gate for Phase 2 (EqM models, registered separately before training).** At least one baseline's landscape score must be below the replicate ceiling by ≥ 0.1, and the noisy-oracle curve must span at least 0.3 in score. Otherwise the metric cannot separate models, and Poelwijk is reported as uninformative for this question.

**Phase 2 preview (not yet registered).** Canonical EqM (`direct`, `dot`, supervised and combined) on the same folds, placed against the noisy-oracle curve. Above the curve means landscape beyond fit. There is no label-free arm on Poelwijk: it is a designed library with uniform genotype frequencies, so no density can be learned. That arm needs a natural sequence family (TrpB or GB1 stage).

**Disclosed:** `eda.ipynb` has already viewed the full dataset, including the neighborhood summaries. This pilot is therefore not blinded. It validates the instrument; confirmatory claims come from TrpB and GB1.

**§43 amendment (2026-11-27, after the Phase 1 output and before any EqM model): fit measure and evaluable folds.**
- **What happened.** The registered Phase 1 run (`p1-results-registered.json`, kept) gave R² as low as −165. Holding out the three largest-effect sites leaves little variation within a subcube: within-fold sd is 0.05–0.62, against a global sd of 0.55. So a constant offset error dominates R², and noise scaled by the global sd swamps the dark folds. An offset cannot change any adaptive walk, so this R² misstates the fit that the landscape score depends on.
- **Fixes**, each derived from the metric rather than from any model's score:
  1. Fit is the **centered R²**, 1 − var(f̂ − f)/var(f), within each fold.
  2. Noisy-oracle noise is scaled by each fold's **own** sd(f).
  3. **Scoring is limited to folds where the truth is measurable:** the replicate's centered R² must be ≥ 0.5 there. That keeps folds 0, 2, 3, 4 and 7 (replicate R² 0.82–0.97). Folds 1, 5 and 6 are dark, near the assay floor, with replicate R² of 0.02, −0.08 and 0.28, and are dropped.
- The rule uses only replicate agreement, but I had seen the per-fold baseline scores before choosing it. That is disclosed.

### §43 Phase 1 outcome (2026-11-27)

`p1-results.json`; scores are means over the five reliable folds.

| Predictor | Centered R² | Walk-gain ρ | Beneficial-fraction ρ | Best-step ρ | Walk residual vs noisy-oracle curve |
|---|---:|---:|---:|---:|---:|
| Replicate (trial 2, scaled) | 0.934 | 0.858 | 0.615 | 0.935 | +0.013 |
| Pairwise ridge (91 terms) | 0.270 | 0.472 | −0.031 | 0.387 | −0.115 |
| Additive ridge (13 terms) | −0.145 | −0.538 | −0.001 | −0.422 | −1.025 |

- **Noisy-oracle curve (walk gain):** 0.96 at R² 0.997, 0.81 at 0.88, 0.53 at 0.0, and 0.26 at −3.0.
- **The gate passes:** the curve spans 0.71, and the best baseline is 0.39 below the replicate ceiling.

**Reading.**
- **The metric is informative.** The replicate lies on the curve, so measurement error behaves like unstructured noise.
- **The additive model is the instructive failure.** It extrapolates the unseen combination of the three large-effect sites with the evolvability ranking *inverted*. Its landscape is monotone toward a single additive optimum, while the true held-out region is epistatic. So a predictor can fall far below the curve. Above the curve is equally possible in principle, so the instrument is two-sided.
- **The beneficial fraction is noise-limited.** Even the replicate reaches only 0.62, so it stays secondary. Walk gain is primary, and best-step gain agrees with it.

**Next: Phase 2,** canonical EqM on the same folds, to be registered before training. It needs a representation decision (13 binary site tokens in the canonical SiT) and a compute plan. Poelwijk has no label-free arm (§43).

### §43 Phase 2 registration (2026-11-27, before any EqM model is trained on Poelwijk)

**Question.** On the §43 instrument, do canonical EqM landscapes predict evolvability beyond their fit? And does the EqM term (the thesis's combined objective) add landscape structure that supervised training alone does not?

**Encoding.** Each genotype is a 3 × 4 × 4 one-hot image with one token per cell, as in Sudoku (`patch_size` 1):
- cells 0–12 are the 13 sites, with channel 0 for the blue allele and channel 1 for the red allele;
- cells 13–15 are constant padding (channel 2);
- channels are standardized on the training genotypes.

**Arms** (canonical EqM, size M: width 256, depth 6, 4 heads; `fit.make` with 3 input channels):
1. `direct` supervised: a scalar energy regressed on brightness, the SiT regressor.
2. `direct` combined: supervised + 0.1 · EqM, the thesis's Scalar EqM objective.
3. `dot` combined.

There is no label-free arm (§43: the library is uniform).

**Recipe.**
- **Target:** standardized brightness on the training genotypes, with E = −target, so f̂ = mean − E·sd.
- **Optimizer:** AdamW at lr 1e-4, weight decay 0, batch 256.
- **Length:** 20,000 steps, about 700 passes over the 7,168 training genotypes.
- **EMA:** 0.999. The canonical 0.9999 would keep about 13% weight on the initialization after 20k steps.
- **Primary weights:** the final EMA weights, chosen in advance. There is no model selection on held-out data. Fit at 5k, 10k and 20k steps is reported descriptively.
- One seed. Training uses the five reliable folds only (0, 2, 3, 4, 7), so 15 runs.
- **Compute:** FASRC A100, preemption-safe checkpoints (`fit._save_checkpoint`), about 20 min per run.

**Analysis.**
- **Per-fold curves:** for each fold, an isotonic fit of the walk-gain score on centered R² over that fold's noisy-oracle points (§43 noise, 9 σ × 3 seeds).
- **Residual:** each model's per-fold walk-gain score minus its fold's curve at the model's R².
- **"Above the curve":** all five fold residuals > 0, and a mean residual ≥ 0.05.
- **Arm comparisons** (direct combined − direct supervised; direct combined − dot combined): the per-fold residual differences. A difference is **consistent** only if all five have the same sign.

**Fixed readings.**
- **All arms on or below the curve:** the protein landscape is explained by the fit, as in Sudoku §41. Evolvability prediction then reduces to prediction accuracy.
- **Combined above the curve, supervised not:** the EqM term adds landscape structure beyond the fit. That is the thesis's positive result, to be confirmed on TrpB and GB1.
- **`direct` vs `dot` consistent:** a utility argument for the winner on this task. Otherwise a tie.
- Pilot scope applies: one landscape, unblinded EDA, one seed.

### §42 post hoc diagnostic: why `direct` fails at size S (2026-11-27; not registered, descriptive)

**Method.** `solve.py --diagnose` (`solve-diagnose.json`; `gpu_test` A100):
- One greedy step from 300 sampler boards at each parent clue count k = 3–15. Every such board is solvable.
- Measures:
  - `top1_valid`: the share of steps where the lowest-energy addition stays solvable;
  - AUROC over all additions, and over the locally legal additions only (global consistency);
  - whether wrong top-1 picks break a local rule;
  - the mean parent energy.

**Result.** The failure is confined to two out-of-range steps:

| Parent → child clues | `direct` S s0 | `direct` S s1 | `dot` S s0 / s1 | `direct` M, `dot` M (all seeds) |
|---|---:|---:|---:|---:|
| 3–10 → 4–11 | 1.00 | 1.00 | 1.00 | 1.00 |
| 11 → 12 | **0.25** | **0.01** | 0.99 / 0.98 | 0.99–1.00 |
| 12 → 13 | **0.43** | 1.00 | 1.00 | 1.00 |
| 13–15 → 14–16 | 1.00 | 1.00 | 1.00 | 1.00 |

- **The first out-of-range step (10 → 11) is still perfect for every model.**
- **`direct` S's wrong picks mostly break a local rule:** 65% (s0, 11 → 12), 83% (s0, 12 → 13) and 99% (s1, 11 → 12) are row, column or box duplicates. On those boards its energy *prefers* illegal additions: AUROC falls to 0.86 (s0) and 0.57 (s1). `dot`'s rare errors never break a local rule.
- **The energy's trend breaks at the same place.** Mean parent energy falls smoothly with k through the training range, for example `direct` S s1: −276 at k = 9, −298 at k = 10, −317 at k = 11. Then it jumps to −260 at k = 12, exactly where ranking fails. `dot` S's energy stays smooth (−364 → −348 → −303). Both M-size `direct` runs extrapolate smoothly and rank perfectly.
- **Supervised `direct`** is poor at every k, top-1 valid 0.06–0.84, as expected from an energy never shown a contradiction.

**Reading.**
- `direct` S has learned the rules: in range, and for k ≥ 13, its ranking is perfect.
- Its free scalar head extrapolates the clue-count dependence of the energy irregularly just beyond the training range (k = 12–13). There, the clue-count component swamps the rule component, so a duplicate digit can win.
- `dot`'s parametric energy (E = −x·G(x)) and the smaller M head extrapolate smoothly.
- So the S failure is an **extrapolation pathology of the unconstrained scalar head**, not a failure to learn the constraints. Its seed dependence (12 → 13 fails for s0 only) marks it as unstable rather than systematic.
- This is consistent with, though not evidence for, the late-training `direct` pathology seen at ImageNet scale in the research repo.
- **Thesis consequence:** the `direct` S result says nothing against `direct`'s in-range landscape. It is a warning about off-support energy values.

**§43 Phase 2 amendment (2026-11-27, at the user's direction, before any Phase 2 prediction exists): the primary outcome is evolvability prediction itself.**

The question is how well each model predicts evolvability, not whether its landscape beats its own fit.

- **Primary outcome:** the walk-gain score, Spearman(evolvability on f̂, true evolvability), on each held-out reliable fold, and its mean.
- **Primary comparisons**, as paired per-fold differences in walk-gain score:
  1. `direct` combined vs `direct` supervised: does the EqM term improve evolvability prediction?
  2. `direct` combined vs `dot` combined.
  3. Each arm vs the pairwise ridge baseline, the best Phase 1 baseline.
- **Consistent** means all five folds have the same sign.
- **References:** the replicate ceiling (0.858) bounds what any predictor can reach.
- **Demoted to secondary and descriptive:** the noisy-oracle residual and the "above the curve" test.

**Fixed readings.**
- **Combined > supervised, consistently:** the EqM term improves evolvability prediction.
- **`direct` vs `dot` consistent:** a utility argument for the winner.
- **An EqM arm > pairwise consistently:** EqM beats the classical epistasis baseline at predicting evolvability.
- Any other pattern is a tie on that comparison.

### §43 Phase 2 outcome (2026-11-27)

`p2-results.json`: final EMA weights at 20k steps, as registered, on the five reliable folds.

**Compute.** 15 runs on 3 `gpu_test` jobs (A100 40GB, 5 runs per GPU, about 2.5 h of wall time). The `gpu_requeue` array sat on Priority for about 45 min and was cancelled before it ran. The switch to `gpu_test` was at the user's request.

**Primary outcome: evolvability prediction** (walk-gain Spearman, held-out subcubes).

| Predictor | Walk-gain score | Per fold (0, 2, 3, 4, 7) | Centered R² | Best-step score |
|---|---:|---|---:|---:|
| Replicate ceiling | 0.858 | — | 0.934 | 0.935 |
| Pairwise ridge | 0.472 | — | 0.270 | 0.387 |
| `dot` combined | 0.453 | 0.77, 0.08, 0.36, 0.68, 0.37 | 0.110 | 0.291 |
| `direct` supervised | 0.424 | 0.54, −0.14, 0.55, 0.74, 0.43 | −0.073 | 0.276 |
| `direct` combined | 0.329 | 0.24, −0.21, 0.52, 0.71, 0.39 | −0.229 | 0.138 |

**Registered comparisons** (paired per fold; consistent means all five folds have the same sign).

| Comparison | Mean Δ | Consistent? | Reading |
|---|---:|---|---|
| `direct` combined − `direct` supervised | −0.094 | **yes, negative** | The EqM term made `direct`'s evolvability prediction worse in every fold |
| `direct` combined − `dot` combined | −0.124 | no (−0.54 to +0.15) | Tie |
| Each EqM arm − pairwise ridge | −0.02 to −0.14 | no | Tie: no EqM arm beats the classical epistasis baseline |

- **Secondary:** every arm lies below the noisy-oracle curve (residuals −0.15 to −0.21). None is "above".

**Reading.**
- **On Poelwijk, canonical EqM does not improve evolvability prediction.**
- The thesis's combined objective is consistently *worse* than supervised training alone for `direct`.
- No EqM arm beats a 91-parameter pairwise ridge.
- `direct` vs `dot` is a tie.

**Caveats.**
- **Unstable across checkpoints.** Scores swing by up to 0.3 between 5k, 10k and 20k steps (for example `direct` combined 0.13 → 0.44 → 0.33). `direct` combined at 10k (0.443) briefly exceeded supervised at 20k. The registered rule (final EMA, no selection) was applied as written.
- **Thin evidence base:** one seed, 7,168 training genotypes, about 700 passes, and five regions.
- **Hard extrapolation task.** All models extrapolate to an unseen combination of the three largest-effect sites, where even fit is near zero (R² −0.23 to 0.11).
- The pilot validates the instrument. It does not settle the thesis question, which needs TrpB and GB1 with seeds.

**What the pilot implies for the main study.**
1. Use ≥ 3 seeds, and choose checkpoints on an inner validation split of the training folds, given the checkpoint variance.
2. Report pairwise ridge as the bar to beat.
3. The positive case for the EqM term must come from a data regime where it can help. That points to the label-free or density arm on natural sequences (§43). Pure regression on a designed library leaves the generative term little to contribute.

## 44. Prospective S6: is the label-free landscape anything beyond the density? (registered 2026-11-27, before the curve is computed)

**Why.** §41 found that label-free `dot` and `direct` learn the training density (within-clue-count ρ ≈ 0.8) and that their landscape score tracks it, and it named the missing instrument: "a test of *beyond density* needs a density-matched null (the analogue of the noisy-oracle curve with −log p in place of −u)." This builds that null. It is the decisive test of whether the one positive finding in the Sudoku work is more than a restatement of density, and it decides whether the protein label-free arm is worth its acquisition cost.

**Construction (`landscape_test.density_curve`).** On each pair set, exactly as `landscape.noisy_oracle` but about density rather than solvedness:
- E = −log p + σ·sd(log p)·ε, with ε i.i.d. N(0, 1) per board, so the errors carry no relational structure;
- σ ∈ {0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5}, 3 seeds;
- log p is the sampler's board law (`log_p_sampler`), the same quantity the §40 premise check uses.

**Axes.** The fit axis is the **premise ρ**, the board-weighted within-clue-count Spearman(−E, log p) over boards with 4 ≤ k ≤ 10, which is exactly the statistic already reported for every trained model. The landscape axis is the **flipped L** on the ID split, the orientation density predicts. An isotonic fit of flipped L on premise ρ gives the curve.

**Test.** For each label-free run at its final step on EMA weights (`dot` and `direct`, sizes S and M, seeds 0 and 1; `none` and FM reported descriptively), the residual is its flipped L minus the curve at its own premise ρ. Significance uses the stored anchor-cluster bootstrap replicates, with Holm over the eight `dot`/`direct` runs within each pair set.

**Fixed readings.**
- **All runs on or below the curve:** the label-free landscape is the density's landscape and nothing more. The Sudoku positive result is fully explained, and the protein label-free arm is predicted to add nothing beyond a Potts/profile baseline.
- **`dot` or `direct` consistently above (all four runs of that arm reject, on both pair sets):** the EqM energy carries relational structure the density does not. That is a positive result worth taking to proteins, where the matched null is a Potts model.
- **One arm above and the other not:** the first-ever evidence separating `direct` from `dot` on landscape quality. Reported as such, with the caveat of two seeds.

**Disclosed:** the σ = 0 point is the exact density, whose L is tie-inflated as the exact oracle's was in §41; readings use the σ > 0 part of the curve. The trained energies and the curve are scored on identical pairs and graphs, so the comparison is paired by construction.

### §44 outcome (2026-11-27)

`s6-density-curve.json` (registered grid), `s6-results.json`; and the disclosed refinement below, `s6-density-curve-dense.json` and `s6-results-dense.json`.

**Registered verdict: not above the curve.** "Above" required all four runs of an arm to reject after Holm on **both** pair sets. S3b does not reject, so neither `dot` nor `direct` qualifies.

**But the evidence is uniformly positive, and it is the strongest positive signal in the programme.**

| Pair set | Mean residual | Raw p < 0.05 | Holm |
|---|---:|---|---|
| S2 | +0.071 | 8 of 8 (p 0.002–0.008) | **8 of 8 reject** |
| S3b | +0.051 | 8 of 8 (p 0.012–0.044) | 0 of 8 |

- **All 16 run × pair-set residuals are positive**, with a tight spread: `direct` +0.049 to +0.073, `dot` +0.048 to +0.072.
- `direct` and `dot` are again indistinguishable.
- **Base EqM and Flow Matching** scatter around the curve (−0.066 to +0.037), as a model with little density alignment should.

**Disclosed post-hoc refinement.** The registered σ grid put only two points near the models' ρ ≈ 0.80, across a steep stretch of the curve, so the interpolated null was the least certain quantity in the comparison. The grid was densified after seeing the first result, with σ ∈ {0.05, 0.12, 0.15, 0.18, 0.22, 0.25, 0.3} at 5 seeds, giving 41 curve points per pair set over ρ 0.72–0.85. This changed nothing material: residuals moved from +0.064 to +0.071 (S2) and +0.044 to +0.051 (S3b), and S3b's raw significance went from 3 of 8 to 8 of 8. The conclusion is not an artefact of curve interpolation.

**Reading.**
- **The label-free EqM landscape is not only the density's landscape.** At matched density alignment, the trained energies' geodesics track completion-set geometry better than a density estimate with structureless errors, by about +0.05 to +0.07 of L, roughly a quarter of the signal above the null band.
- **It does not meet the registered bar**, because Holm over eight highly correlated runs (2 arms × 2 sizes × 2 seeds, scored on shared pairs) is conservative, and S3b's bootstrap intervals are wider.
- **Honest summary: suggestive, consistent, not conclusive.** Replication at more seeds, or a pair set built for power, would settle it.
- **`direct` still shows no advantage over `dot`** on any landscape measure, in any study so far.

**Consequence for the protein campaign.** This is the first result that is not fully explained by a per-example quantity. It makes the label-free protein arm the experiment worth funding: train generatively on a natural sequence family and ask whether the EqM landscape predicts evolvability better than a Potts/profile model at matched sequence-likelihood agreement, which is the protein analogue of this exact test. The supervised and combined arms are not worth scaling: §41 and §43 both found them explained by, or worse than, their fit.

## 45. Main-dataset audit against the evolvability metric (2026-11-27)

**Why.** `dataset-assessment.md` chose TrpB and GB1 as the core datasets for a different question ("predict function and local neighborhoods") and recorded that the post-pilot selection needed "a focused audit, scoped by the metric". §43 now fixes the metric, so the audit can be run. A dataset is usable only if enough genotypes have a **fully measured** one-step neighborhood, sit above the assay floor, and have an improvement available. `experiments/landscapes/audit.py`, with a self-test on a synthetic landscape.

**GB1** (Wu et al. 2016, `I20fit`, wild-type VDGV = 1; 4 sites × 20 amino acids = 160,000 genotypes, 76 neighbors each). The usable count reproduces the published 149,361 exactly, which pins provenance.

| Quantity | Value |
|---|---:|
| Measured | 149,361 of 160,000 (93.4%) |
| **All 76 neighbors measured** | **27,002** (18.1% of measured) |
| ≥ 70 of 76 neighbors measured | 138,574 |
| Median fitness of complete-neighborhood centers | 0.0038 |
| **Below 1% of wild-type (the floor)** | **71.4%** |
| Mean beneficial fraction (margin 5% of wild-type) | 0.089 |
| Centers with at least one improving neighbor | 22,233 |
| **Usable centers (above floor and improvable)** | **7,664** |

- **Verdict: usable.** 7,664 usable starting genotypes is an order of magnitude more than the Poelwijk pilot's evaluation set, and the complete neighborhoods are exact, not imputed.
- **The dominant hazard is the floor, not coverage.** Nearly three quarters of complete-neighborhood centers are effectively dead. A model can score well on the pooled landscape by sorting dead from alive while saying nothing about evolvability among functional variants. **Any GB1 evolvability analysis must be restricted to the above-floor set and must report that restriction**, exactly as §43's reliable-fold rule does for Poelwijk.
- Completeness falls off a cliff by design: 93.4% of genotypes are measured, but requiring all 76 neighbors keeps only 18.1%. The partial-neighborhood counts are recorded so a relaxed rule (for example ≥ 70 of 76, with the walk restricted to measured neighbors) can be registered later if 7,664 proves too few.

**TrpB:** not yet audited. The primary Caltech archive separates measured from KNN-imputed variants, and the imputed ones must be excluded from ground truth, so its audit needs the primary tables rather than the FLIP2 repackaging. Deferred.

**Consequence.** GB1 can carry the main evolvability experiment. Combined with §44, the experiment worth running is the **label-free arm**: train generatively on a natural sequence family, then test the landscape against a Potts/profile null at matched sequence-likelihood agreement. The supervised and combined arms are not worth scaling (§41, §43).

## 46. Prospective G1: GB1 evolvability instrument, Phase 1 (registered 2026-11-27, before any score is computed)

**Why.** §45 found GB1 usable: 7,664 above-floor genotypes with fully measured 76-neighbor neighborhoods. §44 found the one positive signal in the programme, in the label-free regime. Before any EqM model is trained on GB1, the instrument must be built and gated, exactly as §43 Phase 1 did for Poelwijk. Phase 1 trains no EqM model.

**Landscape.** Wu et al. (2016), `I20fit`, wild-type VDGV = 1; 4 sites (39, 40, 41, 54) × 20 amino acids. 149,361 of 160,000 measured. Missing genotypes stay missing; they are never imputed as dead.

**Splits: a held-out amino acid at site 39.** Fold ℓ holds out every genotype whose site-39 residue is ℓ, so that residue never appears in training. Each held-out region is a complete 3-site sublandscape of 8,000 genotypes in which each genotype has 57 one-step neighbors (19 at each of sites 40, 41, 54). Walks are confined to the held-out region, so no training label can enter an evaluation walk. This is the direct analogue of §43's held-out subcube and is a strong generalization test: an unseen residue at a position.
- **Evaluable folds** are those with at least 200 evaluable centers (below), which keeps the count honest without reference to any model.

**Evolvability (exact, as §43).** Expected gain of a random adaptive walk, by dynamic programming over the improvement DAG, with margin m = 0.05 of wild-type. Secondary: beneficial fraction and best one-step gain.
- **Evaluable centers** within a fold: measured, **above the floor** (f ≥ 0.01 of wild-type, §45), and with all 57 in-fold neighbors measured. The restriction is declared here, before any score, because §45 showed that 71.4% of GB1 neighborhoods are dead and a model could otherwise score well by sorting dead from alive.
- Walks may step onto any measured in-fold genotype, including below-floor ones. Only the *centers* scored are restricted.

**Score.** For a predictor f̂: fit is the centered R² on evaluable centers, 1 − var(f̂ − f)/var(f); the landscape score is Spearman(evolvability on f̂, evolvability on f) over those centers. Both are reported per fold and as an unweighted mean over evaluable folds.

**References and baselines** (ridge, penalty by inner cross-validation grouped by site-39 residue within the training folds):
1. **Additive:** one coefficient per (site, residue), 80 terms.
2. **Pairwise:** additive plus all site-pair × residue-pair interactions.
3. **Noisy oracle:** f̂ = f + σ·sd_fold(f)·ε, i.i.d. per genotype, σ ∈ {0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2}, 3 seeds, noise scaled to each fold's own spread, as amended in §43.

There is **no replicate ceiling**: GB1 supplies one fitness estimate per genotype. The noisy-oracle curve therefore carries the whole "explained by fit" reference, and the absence of a measurement-noise ceiling is a stated limitation.

**Gate for Phase 2.** The noisy-oracle curve must span at least 0.3 in walk-gain score, and the best baseline must fall at least 0.1 below the curve's value at R² = 1. Otherwise GB1 cannot separate models on this metric and the result is reported as such.

**Phase 2 preview (not registered here).** The label-free arm: a generative energy over the 4-site genotype, with a Potts/profile model as the matched null, tested at equal sequence-likelihood agreement — the protein analogue of §44. The supervised and combined arms are not scaled (§41, §43).

**Phase 1 outcome (2026-11-27, `experiments/landscapes/g1-results.json`). Gate passed, and the instrument is sharper than §43's.**

12 of 20 site-39 residues are evaluable (C H I K L M Q R S V W Y), with 8,187 evaluable centers in total (248 for H to 1,902 for W). The other 8 residues have fewer than 200 above-floor centers with complete neighborhoods — consistent with §45: most of GB1 is dead.

| Predictor | Walk-gain score | Fit (centered R²) | Beneficial fraction | Best one-step |
|---|---:|---:|---:|---:|
| Noisy oracle, σ = 0.05 | 0.975 | +0.999 | 0.887 | 0.999 |
| Noisy oracle, σ = 0.5 | 0.718 | +0.925 | 0.309 | 0.962 |
| Noisy oracle, σ = 2 | 0.459 | −0.201 | 0.174 | 0.611 |
| **Pairwise ridge** | **0.562** | +0.426 | 0.609 | 0.474 |
| **Additive ridge** | **0.404** | +0.119 | 0.104 | −0.051 |

- **Gate:** curve span 0.580 (≥ 0.3 required); curve at R² = 1 is 0.976; best baseline 0.562; **gap 0.414** (≥ 0.1 required). **Pass.**
- **The metric is not a relabeled R².** The additive ridge sits **0.071 below** the curve: structureless noise with the same fit (σ ≈ 2, R² ≈ −0.2) predicts evolvability *better* (0.459 vs 0.404). Additive error is systematic in exactly the direction that misranks uphill moves, and its best-one-step correlation is −0.051, i.e. no ability at all to identify the best available step. Pairwise sits **0.037 above** the curve.
- **Headroom for Phase 2 is 0.41 of walk-gain score** between the pairwise baseline and the oracle ceiling, versus 0.39 in §43 Phase 1 — comparable, on 8,187 centers instead of ~1,000, with a harder split (an unseen amino acid rather than an unseen subcube).
- **Weak folds are informative, not noise.** K (0.14) and R (−0.03) resist both baselines; the strong folds (V 0.85, M 0.84, L 0.83) carry the mean. Phase 2 must report per-fold scores, since a mean can be bought by the easy folds alone.
- **Limitation restated:** no replicate ceiling exists for GB1, so "on the curve" is measured against the noisy oracle only, and the top of the curve (0.976) is an idealization that no real measurement attains.

## 47. Prospective G2: GB1 Phase 2, the label-free arm (registered 2026-11-28, before any model is trained on GB1)

**What "label-free" means for a protein, and why.** In the Sudoku studies the label-free arm trains on the *support of valid objects* — boards drawn from the valid-grid distribution — and never sees solvedness. The protein analogue is therefore a generative density over the **support of viable genotypes**, never over fitness magnitudes. Concretely: train on the set of measured, above-floor genotypes (f ≥ 0.01 of wild-type, §45) in the training folds, with no fitness value attached to any of them. The regime is *viability known, fitness unknown* — the position of a protein engineer holding a sorted functional library without per-variant quantification.

This replaces the external-MSA sketch in the §46 preview, which is now ruled out on arithmetic rather than judgement. The GB1 domain's Pfam family **PF01378** contains **24 proteins and 52 domain matches across 47 taxa** (InterPro, queried 2026-11-28). A Potts null over these four sites needs 80 fields plus 2,400 couplings; 52 sequences cannot identify it, so Neff/L ≪ 1 and any MSA-based null would measure alignment sparsity rather than landscape structure. An MSA arm is therefore not run, and its absence is a stated limitation: this experiment tests density-over-viability, not density-over-evolutionary-history.

**Honest accounting of what the viability call costs.** Thresholding at 0.01 of wild-type uses the measured fitness, so the label-free arm is not information-free: it receives one bit per training genotype. This is exactly the information the Sudoku arm receives from the rules of Sudoku, and it is strictly less than the supervised arms receive. The comparison that matters is against a null given the *same* bit, which is the point of the Potts baseline below.

**Training set.** 34,545 of 149,361 measured genotypes are above the floor (23.1%). Per fold the viable training set is 30,877 (C) to 33,418 (K) genotypes. The combined arm additionally sees fitness on all measured training genotypes, matching the §46 ridge baselines exactly.

**Encoding.** Each genotype is a (21, 4, 4) one-hot image: cells 0–3 carry the four sites over 20 amino-acid channels, cells 4–15 are a padding channel. This reuses `fit.make(..., in_channels=21)` with `input_size=4, patch_size=1` unchanged, as §43 did for the 13-site cube.

**Arms** (canonical EqM, `uncond=True`, as §40–§43):
1. `direct` label-free (`eqm_only`) — the thesis claim.
2. `dot` label-free (`eqm_only`) — the within-EqM control.
3. `direct` combined, 4. `dot` combined — tests at 8× the data whether the §43 Phase 2 finding (the EqM term makes `direct` worse) replicates.

Supervised-only is not run: §46's pairwise ridge is the fit reference, and §43 already reports the supervised arm.

**Folds.** Five of the twelve evaluable folds, selected by a rule fixed here: the folds nearest the 10th, 30th, 50th, 70th and 90th percentiles of the §46 **pairwise** per-fold walk-gain score. That rule yields **K (0.14), C (0.47), W (0.62), I (0.80), M (0.84)** — 4,238 evaluable centers in total. Stratifying deliberately across baseline difficulty means a win bought entirely on easy folds is visible as such.

**Two seeds** per arm × fold (40 runs). §43 Phase 2 ran one seed and its scores moved by up to 0.3 between checkpoints, which is why both this and the next item are registered.

**Checkpoint selection by inner validation.** A random 10% of each fold's training genotypes is held in reserve. Among eval steps {5,000, 10,000, 20,000} the selected checkpoint is the one maximizing calibrated R² on that inner split. Nothing from the held-out fold enters the selection. EMA weights only.

**Readout, identical for every predictor.** A density gives an energy, not a fitness, and the evolvability margin m = 0.05 is in wild-type units, so a scale must be fixed. For every arm and every null, f̂ is obtained by isotonic regression of fitness on −E, **fit on the inner split of the training folds only** and applied to the held-out fold. Using the same monotone readout everywhere keeps the metric identical across predictors; it is declared here because it is a choice, and because the label-free arm's fit axis depends on it.

**Matched null: the exact Potts density.** A maximum-entropy pairwise model over the four categorical sites — 80 fields, 2,400 couplings, the same parameter count as the §46 pairwise ridge but trained on binary viability instead of fitness. Because the state space is only 160,000, it is fit by **exact** regularized maximum likelihood (the partition function is a finite sum, restricted to measured genotypes) rather than pseudo-likelihood. L2 penalty chosen on the inner split by held-in log-likelihood. An independent-site profile model (80 parameters) is reported alongside.

**Primary outcome: evolvability prediction.** The walk-gain score of §46, paired per fold:
1. `direct` label-free − Potts null.
2. `direct` label-free − `dot` label-free.
3. Each label-free arm − the §46 pairwise ridge (0.562).
4. Combined − label-free, within each kind (the §43 replication).
Per-fold differences are reported individually; a mean is reported only beside them. Seeds are averaged within an arm × fold cell before differencing.

**Secondary: the §44 device.** Agreement with the viable support is measured label-free, as the AUROC of −E for viability on the held-out fold. Adding Gaussian noise to the Potts log-density sweeps that agreement and traces a curve of (agreement, walk-gain score); the question is whether EqM sits above it. This is secondary by the same reasoning as the §43 Phase 2 amendment: the primary interest is evolvability prediction itself.

**Stated limitations, fixed in advance.** (i) The viability call and the fitness used for scoring come from the same assay, so the density null and the evaluation are not independent samples. (ii) Absence from the viable support conflates "measured and dead" with "unmeasured"; the partition function is restricted to measured genotypes to limit this, but it is not eliminated. (iii) GB1 has no replicate, so the oracle ceiling (0.976, §46) is an idealization.

**§47 amendment (2026-11-28, before any EqM model is trained): the null's penalty is selected under the shift it is evaluated under.**

The registration said the Potts L2 penalty is "chosen on the inner split by held-in log-likelihood". Running the nulls exposed that as a defect in the comparison rather than a tuning detail. The inner split is a random 10% of the training genotypes, so it shares every site-39 residue with the training set and never tests transfer to an unseen residue. Selecting on it drove the penalty to the bottom of the grid (1e-4) in 9 of 10 fits, leaving 2,400 couplings under-regularized for exactly the shift the model is scored under. §46's ridge baselines do not have this problem: their penalty comes from `GroupKFold` grouped on the site-39 residue. Comparing a null tuned in-distribution against baselines tuned across residues is not a fair contest, and the direction of the unfairness favours the EqM arms.

**Amended procedure.** The L2 penalty is chosen by cross-residue cross-validation *within* the training folds: the 19 training residues are split into 4 groups, each group is held out in turn, and the penalty maximizing the held-out residues' viable log-likelihood (normalized over the held-out support) is selected. Nothing from the evaluation fold enters. This matches the §46 ridge exactly. The profile null is selected the same way.

**Pre-amendment outcome, disclosed** (`experiments/landscapes/g2-nulls-registered.json`, the registered protocol, kept unmodified):

| Null | Walk-gain (mean over the 5 folds) | Viability AUROC |
|---|---:|---:|
| Profile, 80 parameters | 0.478 | 0.921 |
| Potts, 2,480 parameters | 0.127 | 0.945 |

The pairwise null beat the independent-site null at the objective it was trained on and lost by 0.35 of walk-gain score at predicting evolvability — the signature of a penalty chosen for the wrong distribution. Both numbers are superseded by the amended fit; the pre-amendment file is retained so the change is auditable.

**Consequence for the primary outcome.** The bar the label-free EqM arms must clear is the **stronger of the two pre-registered nulls**, not the Potts alone. Both were registered (the profile as a reported reference), so taking the maximum is not post-hoc selection; reporting only the weaker one would be.

**§47 null-side outcome (2026-11-28, still before any EqM model is trained): the nulls dissociate fit from landscape geometry.**

Two defects were fixed before these numbers were taken, both at the root rather than averaged over:

1. *Sign convention.* `potts()` returns a log-density (higher = more viable) and was being handed to a readout that fits fitness increasing in −E. Isotonic regression constrained increasing on negatively-ordered data collapses to the constant mean, so every fold reported r² = 0.000 and a NaN walk-gain. It was caught by the viability AUROC still reading 0.945, i.e. the density itself was correctly oriented. The readout now **raises** rather than returning an unscoreable constant; a collapse is recorded, not silently absorbed, and for a label-free arm a collapse is itself a result (nothing supervises the sign of an unsupervised energy).
2. *Non-reproducibility.* Identical penalty and step count gave fold W 0.209 → 0.150 and fold I 0.210 → 0.101 across runs — swings of 0.06–0.11, the same magnitude as the effects being measured. Cause: float32 parameters with multithreaded reduction order, along the directions L2 pins only weakly; walk-gain is additionally sensitive because small score changes flip whether a neighbour clears the m = 0.05 margin. A strictly convex objective has a unique optimum, so this was a numerical defect and not a modelling one: the fit is now float64 under `torch.set_num_threads(1)`, refits are bit-identical (asserted in `self_test`), at 34.6 s per 1,000-step fit. Convergence was verified rather than assumed — 500/1,000/2,000/4,000 steps give nll −0.60717/−0.60711/−0.60654/−0.60689 with Spearman ≥ 0.9994 against the previous setting.

**Authoritative nulls** (`experiments/landscapes/g2-nulls.json`; cross-residue penalty selection, deterministic fits):

| Fold | n | Walk-gain Potts | Walk-gain profile | Calibrated r² Potts | r² profile | Viability AUROC Potts | AUROC profile | Cross-residue log-lik Potts | profile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K | 331 | 0.008 | **0.144** | 0.237 | −0.007 | 0.946 | 0.908 | 0.611 | 0.504 |
| C | 763 | 0.339 | **0.463** | 0.218 | 0.107 | 0.746 | 0.758 | 0.706 | 0.574 |
| W | 1,902 | 0.230 | **0.542** | 0.076 | 0.150 | 0.946 | 0.938 | 0.616 | 0.513 |
| I | 585 | 0.143 | **0.566** | 0.132 | 0.255 | 0.941 | 0.916 | 0.620 | 0.516 |
| M | 657 | 0.157 | **0.627** | 0.159 | 0.250 | 0.945 | 0.921 | 0.623 | 0.519 |
| **mean** | | **0.175** | **0.469** | 0.164 | 0.151 | 0.905 | 0.888 | 0.635 | 0.525 |

The 2,480-parameter Potts beats the 80-parameter profile on held-out-*residue* viable log-likelihood on **5 of 5 folds** (+0.110 nats), on viability AUROC on 4 of 5, and is level on calibrated r² (+0.013, 2 of 5) — and loses on evolvability prediction on **5 of 5 folds**, by a mean of 0.293 walk-gain score. Every sign is consistent; the comparison is between two deterministic fits, so this is not seed noise.

**The amendment's own explanation is falsified.** The amendment above attributed the pre-amendment gap to "a penalty chosen for the wrong distribution". Cross-residue selection still chooses l2 = 1e-4, at the grid floor, on all ten fits, and the gap persists essentially undiminished (0.351 → 0.293, of which part is the determinism fix). Under-regularization was therefore not the cause. The amendment is left standing because the amended procedure is the correct one on its own merits — it matches §46's ridge — but its diagnosis was wrong and is retracted here.

**The actual mechanism is structural, and the algebra is exact.** For a held-out site-39 residue ℓ, no training genotype contains ℓ, so the likelihood gradient of every coupling incident on site 39 at residue ℓ is identically zero and L2 pins `J₀₁[ℓ,·] = J₀₂[ℓ,·] = J₀₃[ℓ,·] = 0`; the field `h₀[ℓ]` is a constant across the entire 8,000-genotype cube and so cannot affect any ranking. Within the held-out cube the Potts therefore ranks by `h₁+h₂+h₃ + J₁₂+J₁₃+J₂₃` and the profile by `h₁+h₂+h₃`. The *only* difference between the two predictors on the scored region is the three couplings among sites 40/41/54, each estimated by averaging over the 19 site-39 contexts present in training. GB1's known site-39 epistasis is exactly what makes that average a poor estimate of the coupling in the held-out context: a context-averaged coupling transfers worse than no coupling at all, while a field, being a marginal, transfers fine.

**Why this matters beyond the null.** Cross-residue CV *prefers* those couplings — it keeps them at minimal penalty and they raise held-out-residue likelihood on every fold — while they degrade evolvability prediction on every fold. Likelihood and landscape geometry come apart inside the baseline, with opposite signs and no fold disagreeing. This is the thesis's central fit-versus-landscape distinction appearing before any EqM model has been trained, and it is the strongest available evidence that the §46 metric is not a repackaging of goodness of fit: the better density is the worse landscape. It also means a model cannot reach a good walk-gain score by improving its fit to the viable support alone, which is precisely the failure mode the §44 device was built to detect.

**The bar.** Per the amendment, the label-free EqM arms must clear the stronger pre-registered null: **profile, mean walk-gain 0.469**, and per fold K 0.144 / C 0.463 / W 0.542 / I 0.566 / M 0.627. The supervised reference remains §46's pairwise ridge at 0.562 against an oracle ceiling of 0.976.

**§47 Phase 2 outcome (2026-11-28): the label-free arms do not clear the bar, and the readout is the binding constraint.**

The registered grid ran complete: 4 arms × 5 folds × 2 seeds = 40 runs, all to 20,000 steps (`gpu_test`, jobs 64558709/64558712, 1:26:50 and 1:51:35; eval dumps at 5k/10k/20k present in every run). Analysis `64600755`. Results in `experiments/landscapes/g2-results.json`.

Throughout, *walk-gain score* is Spearman ρ between predicted and true adaptive-walk gain over a fold's centers — a rank correlation, not a fitness gain. Per-fold cells are seed means; the eval step is chosen per run on the inner split by calibrated r², as registered.

| Arm | K | C | W | I | M | **mean ρ** | mean r² | mean viability AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` label-free | 0.000 | 0.128 | 0.134 | 0.106 | 0.276 | **0.129** | 0.011 | 0.653 |
| `dot` label-free | 0.000 | 0.254 | 0.000 | 0.000 | 0.133 | **0.077** | 0.001 | 0.643 |
| `direct` combined | −0.097 | 0.621 | 0.682 | 0.768 | 0.498 | **0.494** | 0.450 | 0.810 |
| `dot` combined | 0.288 | 0.173 | 0.600 | 0.766 | −0.006 | **0.364** | 0.582 | 0.771 |
| profile null (bar) | 0.144 | 0.463 | 0.542 | 0.566 | 0.627 | **0.469** | 0.151 | 0.889 |
| Potts null (refit) | −0.066 | 0.194 | 0.208 | 0.160 | 0.106 | **0.120** | 0.164 | 0.905 |
| pairwise ridge (§46) | 0.143 | 0.466 | 0.617 | 0.796 | 0.836 | **0.572** | | |

**Primary outcome: negative.** The label-free arms miss the 0.469 bar by 0.340 (`direct`) and 0.392 (`dot`), on every fold. They clear only the far weaker refit Potts null, and only barely (`direct` +0.009, 2 of 5 folds; `dot` −0.043). Eight of the 40 runs — all label-free — produced a predictor with no variation over the held-out cube and therefore score ρ = 0 by the registered collapse convention: fold K for both kinds, plus `dot` on W and I.

**The negative result is confounded, and the confound must be stated.** The label-free arms reach viability AUROC 0.653/0.643 against the nulls' 0.905/0.889. The arm therefore failed at *its own* objective — recovering the viable support — before any question of geometry arises. So this does **not** establish "a good label-free density yields no useful geometry"; it establishes only that these label-free EqM fits are poor densities, and poor densities give poor geometry. Their calibrated r² of 0.011/0.001 says the same thing. Distinguishing the two claims requires a label-free arm that matches the null's AUROC, which this grid did not produce; until then the §47 label-free question is answered *for this instantiation*, not in general.

**The direct-vs-dot contrast is consistent in sign but weak.** `direct` beats `dot` by +0.051 label-free (3 of 5 folds) and +0.130 combined (4 of 5 folds). Sign agreement across both objectives is the thesis's predicted direction, but neither margin is all-same-sign across folds, and fold K and fold M each invert in one objective. With two seeds and five folds this is suggestive, not established.

**The supervised arms bracket the bar.** `direct` combined (0.494) edges past the profile null (0.469); `dot` combined (0.364) does not. Both trail §46's pairwise ridge (0.572 on these five folds) against an oracle ceiling of 0.976. Adding labels is worth +0.365 (`direct`) and +0.287 (`dot`) of ρ over label-free — far larger than any difference between architectures.

**Instrument finding: the isotonic readout is tie-dominated, and this is the binding constraint on the metric.** Measured on the cached null energies: all 160,000 Potts energies are distinct (median gap 2.7e−5, far above float64 noise), but the isotonic readout maps them onto only ~700–860 distinct values genome-wide, ~76–94 over an 8,000-genotype held-out cube, and **49 of 763 centers** on fold C (51/585 on I, 31/331 on K). Roughly 94% of center pairs are therefore ties in the predictor. Three otherwise puzzling observations are one phenomenon:

1. *ρ is a discontinuous functional of the energy.* A last-bit change in E can move a genotype across an isotonic block boundary, changing which neighbours clear the m = 0.05 margin and so reshaping the improvement DAG.
2. *The registered noise sweep is non-monotone at the top.* Adding σ = 0.25·sd of Gaussian noise to the Potts log-density **raises** ρ from 0.120 to 0.349 before it decays (σ = 0.5 → 0.199, 1 → 0.056, 2 → 0.020, 4 → −0.001), while viability AUROC falls monotonically (0.905 → 0.889 → 0.851 → 0.760 → 0.653 → 0.580). Jitter breaks ties the readout created, restoring orderings the DP can use. The "curve an EqM energy must sit above" therefore peaks off-zero, and comparing against σ = 0 alone understates it.
3. *The eight degenerate runs* are the case where a weak energy's range over the held-out cube falls inside a single isotonic block.

This does not invalidate the paired comparisons — the readout is fit on inner training data only and applied identically to every predictor, so all arms pay the same cost — but it does mean absolute ρ values are compressed and are unstable for weak predictors. Any claim resting on a small absolute ρ difference is not safe at present.

**Correction to the authoritative Potts row.** Refitting the nulls on `sapphire` reproduced the profile exactly (0.144/0.463/0.542/0.566/0.627, mean 0.4685) but moved the Potts from mean 0.175 to **0.120** (K 0.008 → −0.066, C 0.339 → 0.194), while its r² and AUROC held to ±0.006. `self_test` asserts bit-identical refits on one machine, so this is not nondeterminism: it is item 1 above acting on last-bit differences in a different CPU's reduction order, and the smooth/discontinuous split across statistics is its signature. Consequently the Potts walk-gain score is reported as machine-dependent at the ±0.05 level and is **not** a point estimate. The primary bar is unaffected, because the profile — the stronger null and the registered bar — is reproducible to three decimals. `fit_nulls` now caches each null energy with its fit info and reuses it, so every later comparison references one fixed artifact rather than a recomputation.

**Two instrument defects fixed during analysis**, both at the level of the bug class:

- *ρ on a constant predictor.* `spearmanr` returns NaN, which is not a score: it survives every downstream mean and would report an uninformative arm as unevaluable. The protocol already defines "no ordering left" as 0.0, so ρ := 0 for a zero-variance predictor is now defined once in `gb1.Folds._rho` rather than guarded at a call site. Verified no NaN exists in `g1-results.json`, so §45/§46 numbers cannot move retroactively.
- *Precondition ordering.* `p2_analyze` read `g1-results.json` on its last line, after the null refit and all 40 scorings; a missing file destroyed 22 minutes of completed compute with nothing written (job 64596502). All external inputs now load at function entry, where violating a precondition is free.

**What this settles and what it does not.** Settled: the label-free EqM arms as instantiated here do not predict evolvability better than an 80-parameter independent-site profile, and the gap is large and consistent across all five folds. Not settled: whether that failure is about label-free geometry or about these particular fits, since their own viability AUROC is 0.25 below the null's. Also unsettled and now quantified: the metric's absolute scale, which the isotonic readout compresses to ~50 effective levels per fold.

**§47 amendment 2 (2026-11-29, registered BEFORE the rescore it specifies): the readout is not a neutral instrument.**

**Retraction of the tie mechanism.** The §47 Phase 2 outcome above explains the metric's instability by tie-domination in the predictor: the isotonic readout maps a fold's 763 centers onto 49 distinct fitness values, so ~94% of center pairs tie, and ρ was said to degenerate as a result. The measurement of block structure stands (49/763 on C, 51/585 on I, 31/331 on K; all 160,000 Potts energies distinct at median gap 2.7e−5). The *inference* from it does not. Counted directly on the predicted-evolvability vectors, the isotonic readout yields **more** distinct values than a strictly increasing calibration (fold C: 656 vs 567) and **fewer** exact zeros (0.084 vs 0.258), which is the opposite of what tie-domination of the scored vector predicts. The paragraph's three-anomalies-one-cause claim is therefore withdrawn as stated.

**What survives, stated narrowly.** The isotonic readout is piecewise constant, so the registered margin m = 0.05 is applied against pool boundaries whose placement is determined by inner-split noise rather than by how the energy orders genotypes. Within a pool all neighbours are exactly tied and no move is improving; across a boundary the jump can exceed the margin. The improvement DAG is thus partly an artifact of where isotonic pooled. This is consistent with the machine-dependence of the Potts ρ (a last-bit change can move a genotype across a boundary) and with the off-zero peak of the noise sweep (σ = 0.25 reaches 0.349, most of the way to the strictly increasing calibration's 0.452), but it is a weaker and more local claim than the one retracted, and no mechanism is asserted beyond it.

**The diagnostic that forced this, and the exact scope of what is already known.** Recalibrating the *same* cached Potts energies by ordinary least squares of fitness on −E, fit on the inner split only, moves the null from mean ρ 0.120 to **0.452** (K −0.066 → 0.015, C 0.194 → 0.377, W 0.208 → 0.551, I 0.160 → 0.641, M 0.106 → 0.674). The readout therefore costs ≈ 0.33 ρ — roughly 2.5× the entire `direct`-minus-`dot` effect (0.130) the study is powered to detect. To keep this registration honest about peeking: **this null-side diagnostic was computed before this amendment was written; no EqM arm has been rescored under any alternative calibration.** The instrument is known; the outcome is not.

**A second, independent asymmetry.** `gb1.ridge` returns `m.predict(X)` — continuous, fitness-calibrated predictions — and goes straight to `folds.score`. The isotonic readout is applied *only* to energies (`g1_eqm.py` lines 302, 314, 359). The registered §46 reference (pairwise ridge, 0.572 on these five folds) has therefore never paid the readout cost that every null and every EqM arm pays, so `direct_labelfree_vs_ridge` and `dot_labelfree_vs_ridge` compare across two different instruments and are not interpretable as stated. The EqM-versus-null comparisons are unaffected, because both sides pass through the identical readout — which is why the registered primary bar remains sound.

**Registered sensitivity analysis.** Specified in full before it is run:

1. *Alternative calibration.* `linear`: least-squares fit of fitness on −E on the inner split only, applied to all 160,000 genotypes, identical inputs and split discipline to the isotonic readout. It is strictly increasing iff the slope is positive; a non-positive slope is recorded as a collapse exactly as the isotonic path records one, and is not retried or reparameterized.
2. *Scope.* Both nulls and all 40 runs at all three eval steps, from the cached energies already on disk. No retraining, no refitting of any penalty, no new hyperparameter selection.
3. *Eval-step selection.* Unchanged: per run, by calibrated r² on the inner split, computed under whichever calibration is being reported. Selecting under one calibration and scoring under the other is prohibited.
4. *Fair-instrument control.* The §46 ridge predictions are additionally passed through the isotonic readout, to measure what the readout costs a predictor already known to be strong. This is the only way to put the bar and the supervised reference on one instrument.
5. *Primary outcome is unchanged.* The registered isotonic result stays primary. The sensitivity is reported alongside it and does not replace it.

**Pre-committed decision rules.**

- If the label-free arms miss the stronger null under **both** calibrations, the §47 negative outcome stands as reported.
- If they clear it under `linear` but not under isotonic, the result is reported as **calibration-dependent** and explicitly not as a win; the stated conclusion becomes that the instrument, not the model, decides the §47 verdict at the current effect size.
- If `direct` − `dot` changes sign between calibrations, that contrast is reported as unresolved at this sample size, and no architectural claim is made from it.
- If the ridge control loses more than ≈ 0.1 ρ to the isotonic readout, the §46 reference is restated as instrument-dependent and the 0.572 figure is withdrawn as a cross-arm benchmark.
- Any outcome in which the two calibrations disagree is grounds for fixing the readout before further grid time, not for choosing the more favourable number.

**§47 amendment-2 outcome (2026-11-29, job 64709400, `g2-rescore.json`).** Both calibrations scored from the cached energies, no retraining. The isotonic column reproduced the registered primary exactly (`direct` combined 0.4941 vs 0.4944 reported, `dot` 0.3641 vs 0.3642), confirming the null cache and the rescore path agree with the authoritative run.

| Arm | calibration | K | C | W | I | M | **mean ρ** |
|---|---|---:|---:|---:|---:|---:|---:|
| Potts null | isotonic | −0.066 | 0.194 | 0.208 | 0.160 | 0.106 | **0.120** |
| profile null | isotonic | 0.144 | 0.463 | 0.542 | 0.566 | 0.627 | **0.469** |
| Potts null | linear | 0.015 | 0.377 | 0.551 | 0.641 | 0.674 | **0.452** |
| profile null | linear | 0.183 | 0.315 | 0.472 | 0.598 | 0.617 | **0.437** |
| `direct` label-free | isotonic | 0.000 | 0.128 | 0.134 | 0.106 | 0.276 | **0.129** |
| `direct` label-free | linear | −0.185 | 0.336 | 0.281 | 0.275 | 0.131 | **0.168** |
| `dot` label-free | isotonic | 0.000 | 0.254 | 0.000 | 0.000 | 0.133 | **0.077** |
| `dot` label-free | linear | −0.102 | 0.356 | 0.125 | 0.082 | 0.099 | **0.112** |
| `direct` combined | isotonic | −0.097 | 0.621 | 0.682 | 0.768 | 0.498 | **0.494** |
| `direct` combined | linear | −0.089 | 0.811 | 0.674 | 0.744 | 0.430 | **0.514** |
| `dot` combined | isotonic | 0.288 | 0.173 | 0.600 | 0.765 | −0.006 | **0.364** |
| `dot` combined | linear | 0.577 | 0.280 | 0.738 | 0.770 | 0.120 | **0.497** |

**Rule 1 fires: the §47 negative outcome stands.** Label-free misses the stronger null under both calibrations — 0.129 vs 0.469 (−0.340) under isotonic, 0.168 vs 0.452 (−0.284) under linear — and on every fold in both. This is the registered primary question and it is now robust to the instrument. The confound stated in §47 is likewise unchanged, since AUROC is computed on the energy and no calibration touches it.

**Rule 4 fires: the 0.572 reference is withdrawn as a cross-arm benchmark.** Passing the §46 pairwise-ridge predictions through the registered isotonic readout costs mean **0.156 ρ** (K 0.142 → −0.128, cost 0.271; C 0.471 → 0.428, 0.043; W 0.616 → 0.442, 0.174; I 0.796 → 0.604, 0.192; M 0.835 → 0.733, 0.103), above the pre-committed ≈ 0.1 threshold. The §46 figure is therefore instrument-dependent and `direct_labelfree_vs_ridge` / `dot_labelfree_vs_ridge` as reported in §47 are void.

**The control reverses the sign of the EqM-versus-supervised comparison.** On one instrument, ridge scores **0.416** and `direct` combined scores **0.494**: the supervised-EqM arm *exceeds* the pairwise-ridge reference by **+0.078**, where the §47 table showed it trailing by −0.077. The §47 sentence "both trail §46's pairwise ridge" is withdrawn. This rests on a single control and ridge has not been rescored under `linear`, so the claim registered going forward is the weaker one: at equal instrument the two are not separated by these five folds in favour of ridge, and the apparent supervised deficit in §47 was a readout artifact. Provenance of the control: the cached per-fold ridge predictions reproduce §46's published walk-gain to ≤ 4.2e−3 (max on C, ≤ 4.4e−4 on the other four), so the `no_readout` column is the §46 quantity and not a refit.

**Rule 3 does not fire, but the contrast is now effectively absent.** `direct` − `dot` keeps its sign in both objectives under both calibrations (label-free +0.051 isotonic, +0.055 linear). The combined margin, however, collapses from **0.130 to 0.017** — a 7.6× shrink driven almost entirely by `dot` combined rising 0.364 → 0.497. The sign-change rule is therefore not triggered, yet the architectural effect the study was powered to detect is 0.017 ρ under the strictly increasing calibration, far below what 5 folds × 2 seeds can resolve. The honest reading is that most of the apparent `direct` advantage in the supervised objective was a property of the readout, not of the architecture.

**Rule 5 fires: the readout must be fixed before further grid time.** The two calibrations disagree on three substantive points, so neither can be adopted as the instrument by preference:

1. *The null ordering inverts.* Isotonic: profile 0.469 ≫ Potts 0.120. Linear: Potts 0.452 > profile 0.437. The identity of the "stronger null" — and therefore of the registered bar — is calibration-dependent. **The §47 dissociation claim is retracted:** §47 reported that the Potts null has the better density (AUROC 0.905 vs 0.889) but the worse landscape (0.120 vs 0.469) and read this as evidence that density quality and landscape quality dissociate. Under `linear` the landscape ordering agrees with the density ordering, so the dissociation is an artifact of the isotonic readout and not a property of the two nulls. The structural coupling-algebra argument offered in §47 to explain it explains an effect that does not survive recalibration and is withdrawn with it.
2. *The secondary metrics flip sign under `linear`.* Beneficial-fraction ρ for the nulls goes from +0.457 (Potts) and +0.486 (profile) under isotonic to **−0.180** and **−0.035** under linear. A calibration that improves walk-gain ρ by 0.33 while anti-correlating the beneficial fraction is not a better instrument; it is a different one, trading error between the two functionals of the same margin test.
3. *The effect of interest moves by more than itself.* The `direct` − `dot` combined margin changes by 0.113 between calibrations, 6.6× its own value under `linear`.

**Consequence for the plan.** Goal step 4 (raising power on `direct`-vs-`dot` from 5 to 12 folds) is **not** authorized by this result and is cancelled as specified: the pre-committed rule forbids spending grid time to resolve a 0.017 effect measured on an instrument the same analysis shows to be non-neutral. The next work on this metric is the readout itself — a calibration under which the margin test m = 0.05 is applied against a monotone scale without destroying the beneficial-fraction ordering — and only then a power decision. The label-free confound (AUROC 0.65 vs 0.89) is independent of the readout, since AUROC is computed pre-calibration, and proceeds unaffected.

**What the rescore settles.** The registered primary negative is instrument-robust and stands. Every *secondary* §47 conclusion that rested on absolute or cross-arm ρ — the dissociation between density and landscape quality, the supervised deficit against ridge, and the magnitude (though not the sign) of `direct` over `dot` — is withdrawn. §47's own warning that "any claim resting on a small absolute ρ difference is not safe at present" is confirmed, and is now the binding constraint on the §47 programme.

**§47 amendment 3 (2026-11-29, job 64731505, `g2-support.json`): the label-free confound is an identifiability failure, not a fitting failure.**

§47 recorded that the label-free arms reach viability AUROC 0.65 against the nulls' 0.89 and concluded they "failed at *their own* objective — recovering the viable support — before any question of geometry arises." That conclusion is **retracted**: they did not fail their objective, they satisfied it exactly, and the reason the geometry is poor is that the objective never constrained it.

The probe re-reads the same final EMA weights of all 20 seed-0 runs and asks two questions of each energy: how well does it separate viable from dead genotypes (the quantity §47 measured), and how well does it separate clean genotypes from the *same* genotypes corrupted along the training path x_t = t·x1 + (1−t)·x0 at t = 0.5 (the quantity the transport loss actually rewards). Forward passes only; no training, no refitting.

| Arm | viability AUROC | clean/corrupt AUROC | ρ vs profile energy | ρ vs Potts energy |
|---|---:|---:|---:|---:|
| `direct` label-free | 0.641 | **1.000** | +0.298 | +0.205 |
| `dot` label-free | 0.640 | **1.000** | +0.310 | +0.210 |
| `direct` combined | 0.834 | 0.884 | +0.730 | +0.736 |
| `dot` combined | 0.774 | 0.951 | +0.655 | +0.682 |

**The label-free energy is a perfect clean/corrupt discriminator.** AUROC is exactly 1.000 on all ten label-free runs individually, not merely in the mean — a saturated separation, with every clean genotype ranked above every corrupted one. Meanwhile viability sits at 0.64. The transport objective is therefore *solved*, by an energy that encodes where a point lies on the noise→data path and little about which genotypes are alive.

**Why the objective cannot do better, structurally.** The corruption is Gaussian and the support is discrete. A dead genotype is an exact one-hot image with the same norm, the same per-site simplex structure and the same distance distribution to a Gaussian draw as a viable one. Nothing in the loss distinguishes the 23.1% above-floor one-hots from the other 76.9%: an energy that has learned "clean one-hot versus corrupted" has already driven the loss to its floor, and viability is a direction the gradient never has to resolve. The label-free energy is thus identified only up to the clean/corrupt direction. This is a property of the objective-support pair, not of the optimizer, the architecture, the step budget or the seed — which is why §47's implied remedy (a better label-free fit) cannot clear the confound. **A perfect label-free fit still yields poor geometry here.**

**The combined arm shows the trade is real rather than a capacity limit.** Adding the supervised term *costs* clean/corrupt accuracy (1.000 → 0.884 for `direct`, → 0.951 for `dot`) and buys viability (0.641 → 0.834, 0.640 → 0.774). The same network at the same size moves along that trade-off, so the label-free arms are not failing for want of capacity; they are optimizing something else to convergence. Supervision supplies information the transport loss does not contain.

**The label-free energy is not vacuous.** ρ = +0.30 against the profile energy and +0.21 against the Potts energy over the viable set says it recovers part of the independent-site marginal structure — more than nothing, far less than the combined arm's +0.73/+0.66. So the ordering is: label-free recovers marginals weakly, supervision recovers the viability boundary, and neither route makes the label-free arm competitive on evolvability.

**Consequence for the §47 claim.** The §47 primary negative is unchanged and is now better explained: the label-free arms miss the profile bar not because they are poor density fits but because the density objective on a discrete support does not identify viability, and evolvability prediction requires exactly the viability ordering it leaves free. The sentence "this does not establish that a good label-free density yields no useful geometry; it establishes only that these label-free EqM fits are poor densities" is **withdrawn**: the fits are not poor by their own criterion, and the correct statement is that on this support the label-free criterion is insufficient by construction. Testing the original §47 question — whether a genuinely good label-free *density* gives useful geometry — requires an objective whose optimum is the density over the discrete support (a discrete/masked corruption, or a contrastive term over non-viable one-hots), not a longer run of this one.

**Instrument note.** Job 64731505 ran the probe with the energy negated, so its output is reflected relative to `p2_analyze`, which scores `auroc(-e, alive)` on the raw `fit.energy`. The committed `g2-support.json` is the exact reflection of that output (AUROC → 1−AUROC, ρ → −ρ, identities that hold including the ties-at-half convention), and `g2-support-raw.json` preserves the job's own bytes. `g1_eqm.py` now carries `p2_analyze`'s orientation, so a rerun reproduces the committed file. The probe independently reproduces §47's viability AUROCs (0.641/0.640/0.834/0.774 against 0.653/0.643/0.810/0.771), the residual being that the probe reads the final EMA checkpoint where §47 reads the inner-r²-selected step.

**Cross-reference.** The `g2_launch.sh` smoke gate passed on the *absence* of error text in a log and waited for `squeue` to go empty, so a dropped connection, a purged job or a missing log all read as success and would have submitted 40 GPU-h against an unvalidated code path. It now requires positive evidence: a terminal `sacct` state of COMPLETED with exit 0:0. This is the third instance of the "absence is not evidence / evidence stored as a recomputation" family in §47 (after the uncached null energies and the discarded ridge predictions) and is fixed at the gate rather than per caller.

## 48. Prospective G2 Checkpoints 2.3/2.4: the three-way ablation on calibration-invariant metrics (registered 2026-11-30; metric protocol fixed before any ablation statistic was computed)

Checkpoint 2.3 of the informed proposal asks whether the GB1 landscape *enriches for experimentally beneficial variants*, and 2.4 asks what each ingredient of the method contributes. §47 cannot answer either. It reports a single lump — "adding labels is worth +0.365 walk-gain ρ" — in which three distinct interventions are superimposed: the scalar-EqM **architecture** replacing a pairwise linear model, the **EqM transport objective**, and **supervision** by fitness labels. §47 also reports every number through the isotonic readout, and §47 amendment 2 rule 5 forbids any further claim that the readout can move.

This section resolves both problems at once by changing the metric rather than the readout. **Spearman ρ and precision@k are functions of the order of the predictor alone**, so composing any strictly increasing calibration — isotonic, linear, or none at all — leaves them exactly invariant. The retracted readout therefore cannot enter these statistics, and the §47 amendment-2 prohibition is satisfied without first fixing the readout. The readout remains necessary only where the margin m = 0.05 is applied in fitness *units* (the evolvability DP, hence walk-gain), and no walk-gain number appears in this section.

**The missing arm.** `fit.loss` has carried a `supervised` objective since §41 and `S4_ARMS` exercises it on Sudoku, but GB1's `P2_ARMS` contained only `eqm_only` and `combined`. The ablation is therefore not a reanalysis: it requires the same architecture, split, budget and eval protocol trained on fitness labels *alone*. Those 20 runs are appended to `P2_GRID` at indices 40–59, never inserted, because `P2_GRID` is the sbatch array's index space and the 40 runs of §47 are committed evidence whose identities must not move.

**Registered metrics.** Per run, on the held-out fold's measured genotypes only:

1. **ρ** — Spearman of −E against fitness. Zero-variance predictors score 0, not nan, by `gb1.Folds._rho`.
2. **precision@k** for k = 1%, 5%, 10% of the fold — the fraction of the true top-k that appears in the predicted top-k. Reported with its chance level q as `lift = precision/q`, because a fold in which 23.1% of genotypes clear the floor has no 50/50 baseline. This is the Checkpoint 2.3 quantity: it is exactly "if I pick the k variants this landscape ranks highest, how many are really in the top k".
3. **viability AUROC** on the raw energy, as in §47 — already calibration-free, carried for continuity.

**Eval-step selection is by inner-split Spearman**, not by the inner-split calibrated r² of `p2_analyze`. r² is a function of the calibration; selecting on it would reintroduce the retracted readout through the *selection rule* even though every reported statistic is invariant to it. This is a deliberate departure from §47's protocol and applies to all three objectives equally, including a rescoring of §47's 40 runs, so no arm is selected under a different rule than its comparator.

**Registered decomposition.** With all three objectives on one architecture, one split, one budget and one metric, §47's lump splits additively:

- `architecture` = supervised − ridge(order 2) — same label information, scalar-EqM function class instead of pairwise-linear.
- `supervision` = supervised − eqm_only — same architecture, labels added, no transport term.
- `eqm_on_top` = combined − supervised — what the transport term buys *on top of* supervision.
- The last two sum identically to `combined − eqm_only`, which is the §47 lump.

The ridge anchor uses the cached per-fold §46 predictions, which reproduce the published §46 walk-gain to ≤ 4.2e−3 and are predictions, not a refit. Both nulls are rescored on the same held-out sets as additional references. Cells average the two seeds, as in §47.

**Registered mutation-distance curve.** Each held-out genotype's Hamming distance from the wild type VDGV, stratified 1–4, with strata below 50 members not scored rather than scored noisily. A fold holds out a site-39 residue, so distance 1 is empty by construction. This curve tests whether a predictor ranks *locally* — the regime an adaptive walk actually occupies — or only sorts the far shell where most genotypes are dead.

**Registered training-set-size curve.** The supervised arm refit at 50% and 25% of its training set (indices 60–99; the existing runs are the 100% point). The subsample is drawn from one permutation seeded by `SPLIT_SEED`, so the sizes are **nested** (25% ⊂ 50% ⊂ 100%) and the axis varies the data while `cfg['seed']` varies only the optimizer. Normalization statistics and the label standardization are computed from the subsampled training set, not the full one, or the smaller sizes would leak the discarded labels through `(F − m)/s` and the curve would flatten. The inner split and the held-out fold are untouched at every size.

**Pre-committed decision rules.**

1. If `supervision` ≤ 0 on ρ — a supervised regression that cannot out-rank a label-free density on held-out fitness — the result is recorded as a **harness defect**, not as a finding about EqM, and the arm is debugged before anything is concluded. Enforced in code: `g2-ablation.json` carries the field `harness_defect_supervised_not_above_eqm_only`.
2. No statistic that depends on the readout is reported in this section, including walk-gain. If a question cannot be answered calibration-free, it is deferred to the readout fix, not answered with a readout-dependent number.
3. `architecture` is claimed only if it holds with one sign on all five folds; a mean with mixed signs is reported as unresolved at this sample size.

**Provenance, stated honestly.** The metric set (Spearman and enrichment@k), the prohibition on readout-dependent numbers, the three-way decomposition and the harness-defect rule were fixed in the goal statement of 2026-11-29 before `p2_ablate` was written or run. The 20 supervised runs (job 64751188) trained before any ablation statistic existed. This *section* was written after the ρ and precision@k tables below were computed and before the training-set-size runs were submitted, so the size curve is registered ahead of its data and the ablation itself is registered ahead of its interpretation but not ahead of its arithmetic. The eval-step rule and the three decomposition identities were not altered after seeing any number.

### §48 outcome, part 1: the decomposition and the mutation-distance curve (2026-11-30, jobs 64751188 + `g2-ablation.json`)

The 20 supervised runs completed on `gpu_requeue` (tasks 8–11, all `COMPLETED` exit `0:0`, 17 min per packed task — the supervised objective has no double-backward through ∇E and measured ≈ 13× the EqM arms' throughput). All 60 runs were then scored from the cached energies in 18 s. **Decision rule 1 did not fire**: `supervision` is positive on every fold for both kinds, so the arm received its labels and these are results.

| metric | `eqm_only` | `supervised` | `combined` | ridge (order 2) |
|---|---:|---:|---:|---:|
| `direct` ρ | 0.279 | **0.591** | 0.540 | 0.459 |
| `dot` ρ | 0.258 | 0.480 | 0.427 | 0.459 |
| `direct` precision@1% | 0.009 | **0.617** | 0.610 | 0.559 |
| `dot` precision@1% | 0.007 | 0.644 | 0.646 | 0.559 |

The §47 lump decomposes as (ρ; `direct` / `dot`, five-fold means):

| component | `direct` | `dot` | sign unanimous over folds |
|---|---:|---:|---|
| `architecture` = supervised − ridge | **+0.132** | +0.021 | yes (5/5) / **no** (M −0.156) |
| `supervision` = supervised − eqm_only | **+0.311** | +0.223 | yes (5/5) / yes (5/5) |
| `eqm_on_top` = combined − supervised | **−0.051** | −0.053 | yes (5/5) / yes (5/5) |
| `total` = combined − eqm_only (the §47 lump) | +0.261 | +0.169 | yes / yes |

**1. Supervision is where essentially all of the performance lives.** +0.311 ρ of the +0.261 total for `direct`, and the whole of the precision@1% effect: +0.608 of +0.601. Labels, not the objective, are what make this landscape rank.

**2. The label-free arm has exactly chance enrichment.** precision@1% is 0.009 for `direct` and 0.007 for `dot` against a chance level of 0.010 — lift 0.91 and 0.65. §47 reached a version of this through the readout; it is now readout-free and far sharper. On the same held-out cubes the Potts and profile densities score ρ 0.47–0.80, so this is not a hard task that nothing can do; it is specifically the label-free EqM energy that cannot pick a top-k. Combined with §47 amendment 3 — those same energies are *perfect* clean/corrupt discriminators, AUROC 1.000 — the picture is complete: the label-free objective is solved, and its solution carries no information about which variants are beneficial. **Checkpoint 2.3 is met by the supervised and combined arms and is not met by the label-free arm, by a margin that no calibration can move.**

**3. The transport term is a net cost once labels are present.** `eqm_on_top` is negative on all five seed-averaged fold cells for both kinds, −0.051 and −0.053 ρ. At the level of individual fold × seed cells the effect is consistent but not uniform — negative in 8/10 cells for `direct` (sd 0.047) and 7/10 for `dot` (sd 0.065) — so it is reported as a reliable sign at fold resolution and as an effect of roughly one within-cell standard deviation, not as a per-run certainty. This is the most consequential number in the section for the thesis argument. §47 could not see it, because it had no `supervised` arm: `combined` was the best thing it had, so the transport term looked like the source of the performance. It is not. On GB1, at this size and budget, EqM training subtracts from ranking quality relative to pure supervision on the same architecture. The remaining defensible claim for the objective is not that it improves evolvability prediction but that it buys the support geometry measured in §47 amendment 3 (clean/corrupt 0.884–0.951 against the supervised arm's untested value) at a cost of ≈ 0.05 ρ. Whether that geometry is worth anything downstream is exactly Checkpoint 3.x and is not settled here.

**4. The architecture claim holds for `direct` and fails rule 3 for `dot`.** `direct`-supervised beats pairwise ridge by +0.132 ρ with identical label information, positive on all five folds (K +0.074, C +0.136, W +0.239, I +0.164, M +0.045). `dot` averages +0.021 but is negative on M (−0.156), so by pre-committed rule 3 **no architecture claim is made for `dot`**. The scalar-EqM function class is therefore doing real work over a pairwise-linear model of the same labels, and it is the `direct` parameterization specifically that does it.

**5. `direct` beats `dot` on all five folds in all three objectives — 15/15.** Mean margins +0.022 (`eqm_only`), +0.110 (`supervised`), +0.113 (`combined`). **This supersedes §47 amendment 2's finding that the margin "collapses from 0.130 to 0.017" and that the architectural contrast is unresolved.** The collapse was the readout moving the number: on a metric the readout cannot touch, the margin is ≈ 0.11 with unanimous sign across 15 fold × objective cells. Amendment 2's rule-3 verdict ("no architectural claim is made from it") is withdrawn and replaced by this, with the scope limit that the claim is about *ranking* held-out fitness, not about walk-gain, which remains blocked on the readout.

**6. The checkpoint-selection pattern is itself a result, and it bounds two of the numbers above** (post hoc and descriptive: this per-step sweep was not registered, and it changes no registered statistic — the selection rule stays inner-split Spearman and every number in the tables above is unaltered). The selected eval step is 20,000 in **20/20** supervised runs, 5,000 in **19/20** `eqm_only` runs, and mixed for `combined` (9/5/6 across 5k/10k/20k). Scoring every run at every step rather than at its selected one shows why:

| objective | ρ at 5k | ρ at 10k | ρ at 20k |
|---|---:|---:|---:|
| `eqm_only` | 0.268 | 0.261 | **0.248** |
| `supervised` | 0.461 | 0.500 | **0.536** |
| `combined` | 0.484 | 0.439 | 0.452 |

Two consequences. First, the supervised arm **never peaks inside the budget** — 18/20 runs are still improving from 10k to 20k — so `supervision` (+0.311) and `architecture` (+0.132) are **lower bounds**, and the true gap to the label-free arm is wider than reported. All arms received the identical 20,000 steps, so this is not a compute asymmetry; each arm is scored at its own best checkpoint, which is the registered protocol.

Second, and more interesting: **the label-free arm's held-out ranking degrades monotonically as the transport objective is optimized further** — 0.268 → 0.261 → 0.248, with 18/20 runs worse at 20k than at 5k. This is §47 amendment 3's identifiability argument observed as a *training dynamic* rather than inferred from an endpoint. If the objective were under-optimized, more steps would help; if it were merely uninformative about viability, more steps would be neutral. Instead the ranking gets actively worse, which is what "the loss is being driven down along a direction orthogonal to the one evolvability needs" predicts: late training buys clean/corrupt separation (AUROC 1.000 by the end, amendment 3) by reshaping an energy whose viability ordering is unconstrained. The label-free arm is not a model that needs more training; it is a model whose objective points away from the target.

**Mutation-distance curve** (ρ, mean over folds and seeds; stratum 1 is empty by construction because every fold holds out a site-39 residue):

| distance from VDGV | n per fold | `eqm_only` | `supervised` | `combined` |
|---|---:|---:|---:|---:|
| 2 | 56 | −0.246 | 0.877 | 0.874 |
| 3 | 1,061 | +0.003 | 0.796 | 0.783 |
| 4 | 6,604 | +0.295 | 0.538 | 0.476 |

The supervised arms decay monotonically with distance, which is what extrapolation away from the training distribution should look like, and they are *strongest* in the near shell — the regime an adaptive walk actually occupies. The label-free arm does the exact opposite: **negative at distance 2, zero at distance 3, and positive only in the far shell**, which is the stratum where the viable fraction is lowest and where ρ against fitness is largely a dead-versus-alive sort. Its aggregate ρ of 0.279 is therefore not weak local ranking; it is no local ranking at all plus a viability signal in the far shell. This is an independent confirmation of amendment 3's identifiability argument from a direction amendment 3 did not test, and it is the strongest available statement of why a good label-free density fit does not yield applicable geometry on this support.

**What §48 part 1 supersedes in §47.** (i) The "+0.365 for adding labels" lump is replaced by the three-way decomposition above; the lump conflated a +0.31 supervision effect with a −0.05 transport effect and a +0.13 architecture effect. (ii) §47's implicit attribution of the `combined` arm's performance to EqM training is withdrawn: `supervised` alone is better. (iii) §47 amendment 2's "unresolved at this sample size" verdict on `direct` − `dot` is superseded for ranking metrics, as described in point 5. (iv) §47's viability-AUROC framing of the label-free deficit is retained but is no longer the sharpest statement of it; chance-level precision@1% is.

### §48 outcome, part 2: the training-set-size curve (2026-11-30, job 64988386)

All eight tasks `COMPLETED` exit `0:0` (≈ 17 min each), 40 run dirs, 40 `DONE`, 120 `energy-*.npz`, no errors. `p2_ablate` was rerun over all 100 runs; the in-artifact `step_curve` reproduces the post-hoc sweep of point 6 exactly (`eqm_only` 0.2683/0.2605/0.2478 against the 0.268/0.261/0.248 computed separately), which cross-validates the two code paths.

| arm | n_train | ρ | precision@1% | lift@1% | precision@5% |
|---|---:|---:|---:|---:|---:|
| `direct` supervised, 100% | 127,474 | 0.591 | 0.617 | 61.7 | 0.738 |
| `direct` supervised, 50% | 63,737 | 0.584 | 0.599 | 59.9 | 0.730 |
| `direct` supervised, 25% | 31,868 | 0.583 | 0.514 | 51.4 | 0.700 |
| `dot` supervised, 100% | 127,474 | 0.480 | 0.644 | 64.3 | 0.756 |
| `dot` supervised, 50% | 63,737 | 0.496 | 0.614 | 61.4 | 0.745 |
| `dot` supervised, 25% | 31,868 | 0.489 | 0.589 | 58.9 | 0.731 |

**The two metrics dissociate on the data axis, and the dissociation is the result.** Global rank correlation is **saturated**: a 4× reduction in training data costs `direct` 0.007 ρ (0.591 → 0.583), and `dot` is non-monotone (0.480 → 0.496 → 0.489), i.e. within noise. Top-of-ranking precision is **not** saturated: precision@1% falls 0.617 → 0.514 for `direct` (−0.103) and 0.644 → 0.589 for `dot` (−0.055), monotonically in both, with precision@5% falling more gently (0.738 → 0.700). So 32,000 labelled genotypes already fix the global ordering of this landscape, and what the remaining 95,000 buy is **resolution at the top** — which is precisely the quantity Checkpoint 2.3 is about. A study that reported only ρ would have concluded that GB1 labels are exhausted at a quarter of the data and that collecting more is wasted; the enrichment metric says the opposite for the only regime a protein engineer uses.

This also settles a confound in part 1's architecture claim. **`direct` at 25% of the labels still beats pairwise ridge at 100% of them, on all five folds** (K +0.073, C +0.133, W +0.255, I +0.149, M +0.012; mean +0.124 against the +0.132 at full data). The +0.132 `architecture` effect is therefore not a data-volume artifact and not a capacity-versus-sample-size trade: the scalar-EqM function class extracts more from a quarter of the labels than a pairwise-linear model extracts from all of them. Rule 3's unanimity requirement is met at the reduced size as well.

**What part 2 does not show.** The size axis was run for the supervised arm only, so this says nothing about how `eqm_only` or `combined` scale with data — in particular, the hypothesis that the transport term is a regularizer that would pay off at *small* labelled sample size is untested and is the natural next experiment (it is the one condition under which `eqm_on_top` could plausibly turn positive). The curve has three points and no sub-25% regime, so no functional form is fitted and no extrapolation to the low-data limit is claimed.

**Checkpoint status.** 2.3 (does the landscape enrich for beneficial variants) and 2.4 (what each ingredient contributes) are **met**, on metrics no calibration can move, for the supervised and combined arms; not met for the label-free arm, at chance. The December 2026 deliverable is complete. What remains blocked on the readout is every statement in evolvability units — walk-gain, the margin test, and all of Checkpoint 3.x — because those apply m = 0.05 in fitness units and so cannot be made calibration-invariant by changing the metric.

## 49. Prospective: the calibration-invariant evolvability instrument (registered 2026-12-01, before any evolvability number is recomputed under it)

§48 answered Checkpoints 2.3/2.4 by changing the metric to one the readout cannot move. That route is closed for Question 3: evolvability applies an improvement margin, so it cannot be made order-invariant by choosing a different summary statistic. §47 amendment 2 rule 5 therefore left every evolvability number blocked, and the thesis's named outcome — predicting evolvability — has been unmeasurable since 2026-11-29.

**The defect is structural, and is not "the readout is miscalibrated".** `Folds.score` runs the same DP on the truth and on the prediction:

```python
up = measured[nbr] & (np.nan_to_num(f[nbr], nan=-np.inf) > f[:, None]+margin)
...
return dict(walk_gain=W-f, beneficial=up.mean(1), best_step=...)
```

The predicted side depends on the calibration **twice**, by two different mechanisms. (i) `p[nbr] > p[i] + m` is a *shifted* comparison, so the improvement DAG's topology is not invariant under a strictly monotone reparameterization of `p`. (ii) `W − f` is a difference of *values*, so even holding the DAG fixed, the gain magnitudes are not invariant. Supplying a better `p → fitness` map satisfies both dependencies; it does not remove either. Any such map is fit on an inner split, and §47 amendment 2 measured what that costs: ≈ 0.33 ρ on the nulls, 0.156 ρ on a ridge control, with the null *ordering* inverting between two equally defensible maps. A metric whose cross-arm comparisons are decided by a nuisance map fit on 10% of the training data is the bug class; a better map is a patch inside it.

**The fix removes the dependence rather than satisfying it.** The predicted side of the DP is run in **quantile units**: `u = rankdata(p)/n` over the fold's measured genotypes (average ranks for ties), with the improvement margin δ in quantile units. The empirical quantile is a monotone map, so the DAG topology and all three gain summaries become functions of the **order of `p` alone**, exactly as §48's ρ and precision@k are. The truth side is untouched and keeps `m = 0.05` of wild-type.

**Why the asymmetry is correct and not a fudge.** `m = 0.05` is motivated by assay noise, which is defined in fitness units — and it is retained in precisely the place where fitness units exist, namely the ground-truth walk we are trying to predict. The model side does not need a physically calibrated margin; it needs to rank starting sequences by predicted improvement potential. The reported score remains Spearman ρ between a predicted walk-gain and a **physically defined** true walk-gain, so the quantity being predicted is unchanged from §46. What changes is that the predictor's contribution enters only through its ordering.

**δ is a property of the data, not of any model.** For each fold, δ is the quantile equivalent of `m` on the inner split's fitness CDF: the mean probability mass spanned by a step of `m` in fitness units, `mean_i [ F̂(f_i + m) − F̂(f_i) ]` over the inner split. It is computed from `F` alone and is therefore **identical for every arm, null and baseline**. This is the cross-arm comparability that amendment 2 rule 4 found the isotonic readout destroys: there, each predictor got its own fitted map and the comparison crossed instruments; here, every predictor is scored against the same threshold.

**Registered protocol.**

1. **Scope:** all 100 cached runs plus both nulls and the cached pairwise-ridge predictions, from the energies already on disk. No retraining, no refitting.
2. **Eval-step selection:** inner-split Spearman of −E against fitness, identical to §48 and for the same reason — selecting on a calibrated r² would reintroduce a nuisance map through the selection rule.
3. **Reported statistics:** ρ for `walk_gain`, `beneficial` and `best_step`, per fold and per seed. `r²` is **not** reported: it compares a quantile to a fitness and is meaningless here, which is itself a consequence of having removed the units.
4. **Collapse convention:** a constant predictor maps to a constant quantile, hence an empty DAG and zero walk-gain everywhere, which `Folds._rho` already scores 0.0. A collapsed arm therefore scores 0 rather than raising — the §47 `readout()` ValueError path has no analogue and is not used.
5. **Retirement:** the isotonic and linear readouts are retired from the primary path. §46's 0.572 and every §47 walk-gain number become instrument-dependent history and are **not** comparators for anything computed under §49. §48's order-only statistics are unaffected, since they never used a readout.

**Pre-committed decision rules.**

- The primary question is whether `eqm_on_top` — the transport term's contribution on top of supervision — is positive on **evolvability**, given that §48 established it is −0.051 on global rank correlation. A positive value is the thesis's central claim in its strongest available form: the landscape carries applicable local structure that ordinary supervision on the same architecture does not.
- If `eqm_on_top` is positive on evolvability while negative on ranking, that dissociation is the headline result and must be reported with both numbers together; it is not grounds for dropping the ranking result.
- If `eqm_on_top` is negative on evolvability as well, the thesis's positive claim fails on GB1 at this size and budget, and that is reported plainly. The §47 amendment-3 identifiability argument already predicts it for the label-free arm; it does not predict it for `combined`, so a negative there is a substantive finding and not a foregone one.
- If a label-free arm scores above the stronger null on evolvability under this instrument, the §47 primary negative is **restated** as instrument-dependent, since §47's version was decided under a readout this section retires.
- Sign conventions are fixed before running: `direct` − `dot`, `supervised` − `eqm_only`, `combined` − `supervised`, each averaged over seeds within a fold cell, as in §47 and §48.

### §49 amendment 1 (2026-12-01): the quantile-margin construction fails its own oracle check and is replaced before any model number is reported

The instrument registered above was run once, on all 100 cached runs, and **its output is void**. The defect was caught by an oracle check — scoring the *true fitness* as if it were a prediction — run before any result was written up. It is recorded here rather than discarded, because the failure mode is instructive and the discarded numbers would otherwise look publishable.

**What failed.** δ, the quantile equivalent of `m = 0.05`, came out at **0.432–0.437** across the five folds. GB1's fitness distribution is overwhelmingly concentrated near zero — percentiles 1/10/50/90/99 are 0.000, 0.000, 0.003, 0.046, 2.152 — so a step of 0.05 in fitness units from a typical genotype spans **43% of the probability mass**. Requiring a neighbour to be 43 percentiles higher leaves the predicted improvement DAG almost edgeless, so the predicted walk gain is constant at zero and `Folds._rho` scores it 0.0.

| fold | oracle ρ, walk gain | oracle ρ, beneficial | oracle ρ, best step |
|---|---:|---:|---:|
| K | 0.0000 | 0.0000 | −0.0613 |
| C | 0.1085 | −0.0146 | −0.2974 |
| W | 0.0000 | 0.0000 | 0.1391 |
| I | 0.0000 | 0.0000 | 0.0436 |
| M | 0.0000 | 0.0000 | 0.1807 |

**The instrument could not recover the truth from the truth.** Every model number it produced was therefore measuring the degeneracy of the metric, not a property of a model — and those numbers were not innocuous: they showed `eqm_on_top` *positive* on both kinds (+0.032, +0.020), label-free beating the best null by +0.12, and ridge on top, i.e. a pattern that inverts §48 and would have been read as the thesis's central claim confirmed. It is a reconstruction of noise around a near-constant predicted walk. **Those numbers are retracted in full and no part of them is carried forward.** The raw output is preserved as `g2-evolve-void.json`.

**Why the construction was wrong in principle, not merely mistuned.** A single global margin in quantile units cannot represent a margin in fitness units unless the fitness CDF is uniform. The probability mass spanned by a fixed fitness step varies by orders of magnitude across GB1's range, so no scalar δ reproduces the true edge set — and the true edge set is what the truth side uses. Tuning δ would trade one distorted DAG for another; the construction had no fixed point at the truth.

**The replacement: quantile matching, not a quantile margin.** The predicted side is mapped onto the reference fitness distribution, `p̂ = Q̂_inner(rank(p)/n)`, where `Q̂_inner` is the inner split's empirical fitness quantile function. The physical margin `m = 0.05` is then applied unchanged on **both** sides.

This keeps everything §49 was registered to achieve and fixes what it got wrong:

- **Order-only, hence calibration-free.** `p̂` depends on `p` only through its ranks, so it is exactly invariant under every strictly increasing reparameterization — asserted in `self_test` against an affine map, `expm1`, and a 2.3-power.
- **In fitness units**, so the margin is applied on the scale where it is physically motivated, on both sides of the comparison.
- **One instrument for every arm.** `Q̂_inner` is a function of `F` alone; two predictors with the same ordering map to identical values. No degree of freedom is estimated from a predictor's own values, which is precisely what made the isotonic readout non-neutral across arms (amendment 2, rule 4).
- **It is the canonical monotone representative** of the predictor's equivalence class under increasing maps, so "which calibration" is no longer a choice at all — there is exactly one member of the class that matches the reference distribution.
- **It passes the oracle check**: ρ = 0.986–0.999 for walk gain, beneficial fraction and best step across all five folds, and is bit-identical under reparameterization. The residual below 1.0 is the inner split's finite quantile resolution, not a bias.

**Process change.** The oracle check is now a permanent assertion inside `Folds.score_q`'s caller and inside `self_test`, not a one-off diagnostic: `p2_evolve` refuses to report any model if the instrument scores below 0.95 on the truth. An instrument whose own ceiling is unmeasured cannot distinguish a weak model from a broken metric, and this section is the proof — the void numbers were internally consistent, had plausible magnitudes, and pointed at the conclusion the thesis wants. Reported ρ values are read against the oracle ceiling, which is recorded per fold in `g2-evolve.json`.

All pre-committed decision rules from §49 carry over unchanged and are still undetermined, because no valid model number has been computed under this instrument.

### §49 outcome: evolvability without a readout (2026-12-01, `g2-evolve.json`)

All 100 cached runs, both nulls and the cached ridge predictions, scored on the amendment-1 instrument. Oracle ceiling, recorded in the artifact and reported beside the models: **K 0.999, C 0.993, W 0.992, I 0.995, M 0.986** — so these ρ are read against ≈ 1 and a shortfall is the model's, not the metric's.

Walk-gain ρ, seeds averaged within fold cells, five-fold means:

| | `eqm_only` | `supervised` | `combined` | ridge o2 | profile | Potts |
|---|---:|---:|---:|---:|---:|---:|
| `direct` | 0.172 | **0.559** | 0.547 | 0.414 | 0.416 | −0.090 |
| `dot` | 0.183 | 0.526 | **0.585** | 0.414 | 0.416 | −0.090 |

| component | `direct` | `dot` | unanimous over folds |
|---|---:|---:|---|
| `architecture` = supervised − ridge | +0.145 | +0.111 | **no** (M negative for both; K also for `direct`) |
| `supervision` = supervised − eqm_only | +0.387 | +0.342 | **no** (K −0.109 for `direct`, C −0.029 for `dot`) |
| `eqm_on_top` = combined − supervised | **−0.012** | **+0.059** | **no** (signs mixed within both kinds) |
| `labelfree_vs_best_null` | −0.243 | −0.232 | **yes, 5/5 negative for both** |

**1. The §47 primary negative is confirmed, and is now instrument-independent.** The label-free arms sit **below the stronger null on all five folds for both kinds**, by 0.23–0.24 ρ. The §49 rule that would have restated §47 as instrument-dependent did **not** fire. This matters more than it looks: §47's central negative was measured through a readout that §47 amendment 2 then showed to be non-neutral and that §49 retires entirely. The negative survives its instrument being thrown away, which is the strongest form in which it can be held. Taken with amendment 3 (the transport objective is *solved*, clean/corrupt AUROC 1.000) and §48 (chance-level enrichment), the label-free result is now established three independent ways.

**2. The thesis's central positive claim is not established, and is not refuted either.** `eqm_on_top` — what the transport term adds on top of supervision on the metric the thesis is named for — is **−0.012 for `direct` and +0.059 for `dot`**, with mixed signs within both kinds (`direct` K +0.264, M −0.255; `dot` M +0.188, C −0.021). The fold-to-fold spread is an order of magnitude larger than the mean. By the pre-committed unanimity requirement this is **unresolved at five folds**, and it must be reported that way rather than as either a positive or a negative.

What can be said is narrower and still worth saying: §48 found `eqm_on_top` reliably *negative* on global ranking (−0.051, 5/5 folds both kinds). On evolvability the same comparison is not reliably negative, and for `dot` the point estimate is positive. **So the transport term's cost is specific to global ranking and does not demonstrably carry over to the local improvement structure evolvability measures.** That is the dissociation §49 was registered to look for, in its weakest honest form: the sign flips but does not stabilize.

**3. `direct`'s advantage over `dot` is a ranking phenomenon, not an evolvability one.** §48 found `direct` > `dot` on 15/15 fold × objective cells on ρ-against-fitness. On evolvability the same contrast has means of −0.011 (`eqm_only`), +0.034 (`supervised`) and −0.037 (`combined`), **none unanimous** — fold K alone moves the supervised contrast by −0.626 while fold C moves it by +0.502. The §48 architectural claim therefore does **not** extend to evolvability at this sample size, and §48's scope limit ("about ranking held-out fitness, not about walk-gain") was the right one to have written.

**4. Supervision again does nearly all the work, and the scalar architecture beats ridge on mean but not unanimously.** `supervision` is +0.387/+0.342 against `eqm_on_top`'s ≈ 0, so on evolvability as on ranking, the labels are the mechanism. `architecture` is +0.145/+0.111 but fails unanimity on fold M, so by rule 3 no architecture claim is made on evolvability — in contrast to §48, where `direct` cleared 5/5 against ridge on ranking.

**5. A §47 amendment-2 open question closes.** Rule 5 fired there partly because the null ordering inverted between calibrations (isotonic: profile 0.469 ≫ Potts 0.120; linear: Potts 0.452 > profile 0.437), leaving the identity of the "stronger null" calibration-dependent. On the readout-free instrument the ordering is unambiguous and extreme: **profile +0.416, Potts −0.090**. The pairwise Potts density is *anti*-correlated with evolvability on four of five folds despite being the better density fit (§47: AUROC 0.905 vs 0.889). So the density-versus-landscape dissociation that §47 claimed and amendment 2 retracted as an isotonic artifact is **reinstated** — it is real, it is visible without any calibration, and it is stronger than §47 stated. Adding pairwise couplings improves the density and destroys the evolvability ordering.

**Consolidated reading.** On the thesis's named outcome, with no readout anywhere in the measurement: supervision predicts evolvability (ρ ≈ 0.53–0.56 against an oracle ceiling of ≈ 0.99), the scalar architecture is probably worth ≈ 0.11–0.15 over pairwise ridge but not provably so at five folds, EqM training on top of supervision is worth nothing resolvable, and the label-free density arm is decisively below the independent-site null. The thesis's negative results are now robust and multiply-confirmed; its positive claim about EqM-specific geometry is undetermined on GB1 and would need either more folds or a landscape where the label-free objective is identified (amendment 3) to resolve.

**Checkpoint status.** 3.3 and 3.4 are measurable again and partially answered: neighbourhood summaries (walk gain, beneficial fraction, best one-step gain) are predicted at ρ ≈ 0.5 by the supervised arms, and the §49 instrument supplies the identical-summaries-from-supervised-predictors comparison that 3.4 requires. What 3.4 asks beyond this — whether an advantage persists *at matched sequence-level accuracy* — is not answered, because no EqM advantage is established to condition on.
