# Scalar EqM: experimental reassessment and specification

October 21, 2026. **Research design; no new protein training authorized by this document.**

> **Current decision — October 22:** all 111 follow-up fits are complete. All 37 code cells completed a fresh native Jupyter replay from the notebook directory. The auxiliary GPU class-index allocation was corrected; two small vector-field tolerance misses remain recorded, so MPS was not timed. No new fits are authorized. The wider scalar passes the known-field and native finite-source controls; the original C2 and both direct-scalar C3 advancement gates remain negative. Stronger free/dot prediction is exploratory and materially state dependent in frozen-model queries. Biological evaluation is not certified, and protein training remains paused. See §§29–36 for interpretation, canonical fidelity, rerun boundaries and restricted data audits, and the [executed results](../../experiments/controlled-fields/results.ipynb). The recommendation below records the initial design.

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

## 2. What the completed work establishes

**Verified artifacts:** [pilot notebook](../../Datasets%20and%20Data%20Loading/poelwijk/pilot.ipynb), original `results.npz`, frozen ESM cache/split, [adapter](../../models/scalar_eqm.py), and licensed canonical snapshot `research-repo@45b9556b779899b0472628ba0f5a522a195a4081`. Shared-function energy/field/loss/parameter-gradient checks passed. The protein MLP is an explicit backbone adaptation, not the image transformer.

The primary pilot had 6,285 training variants, 896 validation and 896 test variants in disjoint complete balls; it is one 13-site landscape. The supervised/combined mean test Spearman values were 0.8297/0.8295; their MSEs were 0.002726/0.002759. Neighborhood changes were small and mixed. This supports **no clear gain for that fixed recipe**, not a general negative conclusion about Scalar EqM.

The original EqM-only arm lacked fitness supervision during optimization; calibration and checkpoint selection did use permitted training/validation labels. Its weak brightness ranking is therefore not a failure to recover a supervised target. Its energy offset is unidentifiable, so raw uncalibrated brightness error is not a valid quality measure for that arm.

A separate descriptive check using only old training labels found **1,126 centers whose entire 13-neighbor ball is in training**. Measured current brightness versus signed 90th-percentile improvement had Spearman −0.239. Among 1,103 adjacent pairs after sorting by current brightness, with brightness gaps ≤0.02 training SD (0.00812), median absolute opportunity difference was 0.07162. This shows measured local opportunity can vary at similar current brightness in this development landscape; noise and overlapping neighborhoods prevent treating these pairs as independent evidence of predictability or later evolution. The check uses the existing source table sorted by binary genotype, XOR one-site neighbors, and the saved split mask; no predictor was fitted. It supports evaluating neighborhoods directly instead of using sequence-level correlation as their substitute.

Training-only diagnostics found small raw EqM gradients relative to brightness gradients. An exact replay reproduced the saved combined seed-0 checkpoint. Stronger weights 1/10/100 did not pass the fixed joint-fit gate; weights 10/100 reduced field loss but greatly damaged brightness fitting, with unstable histories. These diagnose **one shared-scalar, initialization, Adam/learning-rate and budget combination**. Raw gradient ratios do not equal Adam step contributions, and failure does not distinguish intrinsic incompatibility from optimization or capacity limits.

The one-token, single-class, noise-unconditional head also has a functional redundancy worth distinguishing from capacity. Its time/class conditioning is constant; writing its AdaLN outputs as shift/scale gives E=w-transpose[(1+scale)*LayerNorm(h)+shift]+b. At fixed parameters this folds into one affine readout on normalized features. Thus 140,289 trainable parameters versus the old 57,729 does not establish a corresponding increase in functional capacity. Folding changes parameter gradients/optimization and is not an unnoticed fidelity-preserving training edit. Keep the common canonical-derived head for the controlled comparisons; do not interpret unused offset gradients as autograd failure or start an architecture sweep to explain the old result.

The single-attractor toy checked differentiation and learning; it did not establish multi-basin performance or a fair scientific advantage. Its generic vector/dot controls had different capacities. Test neighborhoods were disjoint in labels but share a landscape and are not independent proteins. Poelwijk labels were also viewed during EDA; repeated design decisions make it development evidence now. No reshuffle restores pristine evaluation. Trial 2 is a technical replication, not independent biological validation.

**Cleanup performed:** removed executable strength-calibration, post-pilot probing and exact-replay code. Their recorded numerical/figure evidence remains as static notebook records. Reproducible original pilot code, canonical equivalence checks, source data, embeddings and original result archive remain. Protein fitting/timing fits are disabled by default. Original pre-reconciliation notebook content remains recoverable from its existing metadata.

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

Reproduce the analytic and empirical curl/identification checks with [target_checks.py](target_checks.py). It only reads training membership/scaling/embeddings for its empirical check; it reads neither assay labels nor predictive test outcomes and writes no artifacts.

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

## 5. Minimal controlled sequence

### C0 — target and implementation audit (this redesign)

**Question:** is an apparent field error mathematically avoidable, and is the biological score identified? **Evidence:** canonical sign/reductions/autograd checks, Bayes decomposition, curl witnesses and gauge/weighted-law counterexamples above. **Decision:** exact scalar recovery of the unrestricted native field and raw-energy fitness ordering are not valid universal pass criteria. Proceed with different oracles; do not debug those assumptions by more protein fitting.

### C1 — known conservative landscape: parameterization and optimization

Use \(W(x,y)=\tfrac14(x^2-1)^2+\tfrac12(y-0.5x)^2+0.1x\) on [−2,2]². It has two unequal minima and a saddle; the coupling creates interacting coordinates. Target \(F=-\nabla W\) directly. This is **field regression, not the native generative EqM corruption objective**. Test whether parameterizations can learn a true conservative field before studying the latter.

Compare direct scalar \(-\nabla E\), free vector \(G\), and native-sign dot energy \(E_{dot}=-x\cdot G(x)\). Use the same two-layer width-64 SiLU backbone, constant conditioning and normalized/adaLN head wiring; change only scalar versus vector readout. Reuse canonical initialization/derivative logic where applicable. Clone every shared initial tensor from the same seeded reference, rather than assuming the same RNG seed gives identical backbones after differently sized readout allocations. Assert equality of shared tensors and hash the paired draw streams. Set all output readouts to zero for this controlled comparison and disclose that choice. Report exact counts; shared-width readouts differ slightly. Report both fixed-update and equal-wall-time performance rather than claiming perfect capacity equality.

Seeds 0/1/2; CPU FP32, four threads, batch 256, Adam 0.001, 5,000 updates; default Adam betas (0.9,0.999), eps 1e−8, no weight decay, clipping or EMA. Independent uniform training/validation/test point streams; fixed 4,096 validation and 32,768 test points from NumPy streams 20261021/20261022; training streams use the declared run seed. Fixed final update, no selected checkpoint. Gauge relative energy at the origin. Metrics: field NMSE, energy RMSE divided by SD(W) for conservative methods, antisymmetric Jacobian/loop integral, minima-to-saddle barrier-height error, runtime and sampled memory. Report barrier estimates only for the explicit energies; the vector control may report path integrals along two fixed paths, including their disagreement. From 1,024 common fresh starts (NumPy seed 20261023), compare basin assignment to true-field descent for 1,000 steps of size 0.01; count divergence/out-of-domain paths as failures.

**Operational pass:** direct scalar field NMSE ≤0.05, relative-energy normalized RMSE ≤0.10 and basin agreement ≥95%, for each seed. The exact-field preflight in `target_checks.py` verifies two minima/one saddle, finite monotonically decreasing W, and ≥99% arrival within 0.1 of a minimum for these starts/steps. Recheck it if the numerical fixture changes before fitting any model. A nonfinite fit or failure of the field/energy thresholds on validation permits one predeclared rescue learning rate 0.0001, applied to all three methods with the same cap and reported alongside the primary run. Lock all primary/rescue fits before evaluating test points and the final basin trajectories; a final test failure does not trigger another retry. Persistent failure ends architecture search here and becomes a documented limitation; it does not trigger protein scaling.

### C2 — native EqM with oracle target noise and conservative projection

Use one 2-D three-component Gaussian mixture: means (−1.5,−0.5), (1.5,−0.5), (0,1.5); weights (0.6,0.3,0.1); covariance eigenvalues (0.04,0.16), rotated by 0, pi/4, −pi/6 respectively. Use canonical Gaussian corruption, uniform hidden gamma, c(gamma), field sign and coordinate/batch means, then retain corrupted inputs only when they lie in [−4,4]². This explicit finite-domain restriction makes the projection comparator and neural risk refer to the same objective; the conditional target F*(u) is unchanged within the domain. Same models/seeds/update budget as C1; fresh draws and retention are paired across methods. Report the rejection fraction.

Compute the exact conditional-mean field by Gaussian posterior formulas integrated over gamma, splitting quadrature at 0.8; double quadrature order until relative change <1e−5 on the validation grid. Include posterior second moments to estimate irreducible target noise. Construct the weighted scalar projection on [−4,4]² using 65² and 129² grids, one gauge and natural residual-flux boundary conditions; require normalized projection-risk change <0.005 before using it as an approximate comparator. Report domain truncation and grid error separately.

**Decisive metrics, on the stated conditional-domain input law:** free-vector excess over Bayes risk; scalar/dot excess over the conservative projection; curl/loop integrals; held-out corrupted-input error by gamma; field evaluations, time and memory. Do **not** compare learned energies to negative log mixture density as energy ground truth. Evaluate 1,024 common standard-Gaussian starts restricted to the domain, 1,000 Euler field steps of size 0.01, against oracle-field Euler iteration; count domain exits/nonfinite paths as failures. An unrestricted field is not automatically an energy gradient, so do not call its iteration energy descent. Report endpoint agreement and failure rate against the common oracle starts. Separately compare generated samples with 1,024 fresh mixture samples using average projected 1-Wasserstein distance over 128 fixed random unit directions (seed 20261024), and component frequencies assigned by maximum known mixture responsibility. Report the valid-sample fraction alongside distances; never hide failures by silently dropping them. If the oracle sampler itself misses mixture proportions or diverges, that is a target/sampler limitation, not neural fitting failure.

**Gate:** vector relative excess field error ≤0.05 and conservative models' additional error above their approximate projection ≤0.05 of oracle field energy, in each seed. A learned sampler may not exceed the oracle failure fraction by more than 5 percentage points. An oracle sampler failure limits generation claims; C3 may still test the conditional phenotype adaptation after the field-fit gate, with that limitation stated. If scalar fails the validation projection-risk check while vector passes its validation field check, use the same one-rate rescue cap as C1, with all methods equally eligible. Final test metrics are evaluated only after the allowed fits are locked; they cannot trigger another rescue. Otherwise report the approximation/optimization tradeoff and stop expansion. Passing means the method is understood sufficiently for the adaptation test, not that scalar is superior.

### C3 — test the identified phenotype target and its null controls

Use one fixed nonlinear function problem and an independent-label negative control. Generate a 13×2 Gaussian matrix with NumPy seed 20261026; QR with positive diagonal defines A. Draw latent h from equal mixtures N((−1,0),0.1I) and N((1,0),0.1I); observe z=Ah+0.05 eta. Set (v1,v2)=A-transpose z and phenotype y=sin(2v1)+0.5v1v2+0.2v2². This is a **deterministic function of observed z**, so the phenotype-field root guarantee applies. The oracle predictor is that known function, not an assumed energy/likelihood identity.

Generate 64 labeled fit examples, 64 separate validation examples and 4,096 separate test examples from streams 20261027/20261029/20261030. Feature and phenotype scaling use fit rows only. On the same z pools, generate independent N(0,1) labels from stream 20261031 for a second task; refit every method. All methods/seeds share the same examples. Do not infer a general protein benefit from either toy.

| Model | Why it is necessary |
|---|---|
| Ordinary MLP f(z), MSE | Direct function-prediction baseline |
| Quadratic conditional EqM, analytic prediction f(z) | Exact MSE-equivalent population-objective null; isolates finite-draw effects |
| Full E(u,z), trained on constructed relative quadratic potential values | Same conditional scalar architecture, gauge freedom and iterative inference, without EqM gradient matching |
| Full E(u,z), trained on native phenotype field target | Proposed biological adaptation |
| Free field −kappa*u + G(u,z), same target | Same inference iterations without scalar differentiation |
| Dot energy kappa*u²/2 − u*G(u,z), same target | Existing explicit-energy construction in the generated coordinate |

Use a **common analytic quadratic base** so the null control does not get a favorable restoring field for free: full scalar/potential models have E=kappa*u²/2 + R_theta(u,z), the free-field model has F=−kappa*u + G_theta(u,z), and dot energy is kappa*u²/2 − u*G_theta(u,z). Zero-initialize residual readouts, so all these fields and the quadratic null initially equal −kappa*u; all point predictions initially equal the fit-set mean. This is an intentional task-specific parameterization, not the original zero-total-field canonical initialization. Test initial-field equality explicitly. The common base also avoids a completely flat initial potential; it is not a guarantee of unique fitted equilibria or globally exact oracle-field approximation.

Use the same width-128 two-layer SiLU/constant-conditioning/normalized head family. Context-only predictors have D inputs; conditional models have D+1, with the phenotype coordinate first. Clone all compatible context/hidden/conditioning initial tensors; extra phenotype-input weights are shared across conditional models. Zero residual/output readouts and report exact parameter counts, including the small extra input-column difference. Only the phenotype field coordinate is trained; context gradients are not mutation predictions. A thin context wrapper can reuse canonical `ProteinScalarEqM(D+1)` as the residual energy R and add the analytic base to its energy/phenotype field, while using the scalar-coordinate transport, but its field slicing/autograd/finite-difference parity must be checked before fits. Return only the phenotype coordinate to the native transport and average over that scalar, not D+1 context coordinates. The old mixed `protein_loss` is not this objective: do not add a separate brightness term to the phenotype-field arm. Validate raw loss/parameter-gradient equality on fixed inputs. Inference needs input autograd with `create_graph=False` and detached state at each step; avoid retaining a 64-step graph or using inference mode for fields. The free/dot adapters must be identified as task-specific controls.

CPU FP32/four threads; batch 256; 5,000 updates per fit; C1 Adam defaults. Give each method the same two learning-rate opportunities {0.0001, 0.001} on seed 0 of the structured task, choosing by validation prediction MSE only (ties: smaller rate, then earlier checkpoint). Reuse its selected seed-0 fit and run seeds 1/2 at the chosen rate. The independent-label task uses those already selected method-specific rates, with no new rate search. This is 24 structured-task fits plus 18 negative-control fits, not a width/depth/weight sweep. No pretraining or auxiliary loss weights. The common update/tuning caps do not imply equal wall time. Nonfinite fits count against the budget; if neither rate yields a valid checkpoint for an arm, record failure rather than inventing another rescue. Pair labeled minibatches and all gamma/noise draws. Field losses are the native raw squared errors divided by fixed kappa²=51.84 for optimizer-scale comparability; log both raw and normalized values. This does not change their population minimizers. Validate every 250 updates, selecting earliest minimum point-prediction MSE. Lock all selected states before opening test metrics; all routes receive identical selection opportunities.

**Prediction algorithm:** ordinary MLP and quadratic null return f(z) analytically. Never feed a validation/test phenotype (even a corrupted one) into prediction or initialize the solver from it; only z and fit-set scaling are available. Labels are used for scoring after the prediction is complete. The other four models start at standardized u=0 and take exactly 64 steps using the raw learned field and step size 0.05 (not the normalized training loss), holding z fixed; use u64 as the point prediction, transformed back to phenotype units. A finite-step result is not automatically an equilibrium or a calibrated distribution. Record terminal field residuals and divergence; never clip or substitute a baseline after a failure. Any nonfinite prediction fails the primary gate; finite-case errors must be accompanied by coverage. On 64 fixed fit contexts, additionally inspect starts −2,−1,0,1,2 for root stability without choosing a best start or changing the primary algorithm. Report training and inference time separately: ordinary regression needs one forward pass, while iterative prediction is more expensive.

Log function/field/potential losses, parameter-gradient norms and finite-update checks from initialization. Evaluate scalar fields against their input derivative and conditional gauge invariance. Confirm the quadratic-null identity numerically before training. Only compare conditional relative energy profiles within the same z; never rank different sequences by their raw E(u,z) values.

**Gate:** require at least 5% mean reduction in independent structured-task function MSE relative to **each of ordinary MSE, the quadratic null and matched potential regression**, with favorable directions in all three seeds. If scratch normalized MSE is already ≤1e−4, mark insufficient headroom rather than expanding the fixture after seeing results. Flag a negative-control analysis/leakage failure if any method has absolute test Spearman >0.1 or MSE ≥10% below the known population-mean predictor; investigate before proceeding. Report free-field and dot results even if better than direct scalar. No advantage over these null/ordinary controls → stop this adaptation before a new protein test, while retaining C1/C2 as methodological evidence. These are effort-allocation rules, not significance tests or proof of biological efficacy.

Each executed stage should produce a compact table/figure set and one selected-state/prediction/trace archive with source, split, scaling and RNG hashes. Keep unsuccessful arms and tuning traces. Reuse the canonical snapshot/adapter and concise notebook helpers; no general sweep framework is needed. C1 figures should show true/learned potentials, field errors and common-start paths; C2 should show the oracle/projection/curl distinction; C3 should show prediction errors and fixed-context phenotype-field profiles, without selecting flattering examples.

## 6. Focused protein evaluation, conditional on C1–C3

**Claim:** does the label-aware scalar phenotype-field adaptation improve restricted-site local-opportunity prediction with scarce function labels? This is not full-protein transfer or evolutionary-outcome prediction.

**Data-access gate before fitting:** prefer the measured-only TrpB four-site assay; GB1 is the predeclared backup if a metadata-only audit cannot support the proposed geometry. These are candidates, not certified pristine tests: prior notes say some public tables were inspected, and historical access records do not certify untouched rows. At present **no new confirmatory test is certified protected**. Audit exact prior label access, source versions, assay identity, full-sequence overlaps, reference/site maps, measurement status and censoring before naming a protected subset. Do not open either candidate's proposed test values to choose between them. Never fill test truth with KNN/imputed/inferred variants. If neither source supplies genuinely unexamined, usable outcomes, do not manufacture a fresh test by resplitting Poelwijk. Retain development-only claims or arrange an independently held measurement set.

**One extrapolation split:** training sequence pool has mutation distance ≤2 from the declared four-site reference. Reserve 64 measured distance-3 validation variants, chosen by genotype/measurement-presence metadata only. Test centers have distance 4; their one-step neighbors have distance 3 or 4. Require ≥32 disjoint fully measured test balls with no validation overlap; a four-site 20-letter ball has 77 vertices. Select centers greedily by a fixed genotype-seeded permutation before opening scores. For four sites, distance≤2 contains at most 2,243 genotypes, distance 3 contains 27,436, and distance 4 contains 130,321 before measurement filtering. This coverage is a feasibility requirement, not an assertion that either assay meets it. If insufficient, stop this neighborhood protocol and revise it before any outcome access—do not quietly impute or drop difficult neighbors. Report complete-ball selection bias and measurement/censoring rules. No test-ball sequence enters fitting or fitted feature transforms, even without labels; this is an inductive comparison. Model selection does see the 64 distance-3 labels, so do not claim zero label access at that distance.

**Extrapolation identification limit:** a fourth-order term that vanishes whenever any site is WT can change distance-4 outcomes while leaving all fit/validation labels unchanged. No label-only method is guaranteed to identify arbitrary such interactions. This is a test of declared inductive biases, not an implementation-correctness requirement. Include the pairwise baseline below and retain failures rather than searching for a favorable region.

**Representation:** primary is concatenated centered categorical encoding at the four mutated sites: for K=20, use sqrt(K) times (one_hot(amino_acid) − 1/K), with fixed site alphabets including reference residues. This preserves squared distance 2K×Hamming and gives four-site clean norm squared 4(K−1), comparable to an 80-D standard Gaussian without fitting rare-category scaling. Do not standardize individual categorical coordinates. Poelwijk's existing binary ±1 encoding has squared distance 4×Hamming. The direct representation removes protein-encoder assumptions. Only phenotype is corrupted; categorical distances are not interpreted as Gaussian mutation trajectories. Pretrained ESM-2 8M is one later descriptive sensitivity on development data, not a cross-product of initial confirmatory runs; a new confirmatory representation comparison needs a separately protected evaluation: use the existing revision/pooling convention, training-pool feature scaling and the same downstream predictor. Whole-sequence embeddings must not be mistaken for realizable continuous mutations. No protein encoder is fine-tuned.

**Label and method budget:** one genotype-seeded subset of 256 training labels, plus the same 64 validation labels, for every method; no activity-stratified label acquisition. There is no unlabeled pretraining in this comparison. Function mean/SD use the 256 labeled rows only; ESM feature transforms may use the common unlabeled training pool; the primary categorical encoding is fixed. Stop rather than silently enlarging the label budget if the selected labels have zero variance. Use the six C3 routes with the same fixed training/inference/selection budgets. Give each method the same two-rate seed-0 validation search, reuse its chosen fit, then run seeds 1/2 with the chosen rate: 24 neural fits total. No test-based rate or checkpoint choice is allowed. Add deterministic additive and pairwise categorical ridge references (alpha=1), fitted to the same 256 labels. The pairwise reference uses the 76 non-reference site indicators and 2,166 pairwise products, with feature scaling from the common unlabeled distance≤2 candidate pool and target scaling from the 256 labels; it is an epistasis baseline, not another neural search. Compare accuracy at the common update budget and disclose derivative-training and iterative-inference cost; do not claim a matched-wall-time advantage. The same labeled subset across seeds isolates optimization variation conditional on that subset. This is one low-label setting, not a learning-curve claim. A full-label scratch ceiling is optional descriptive development work, not another confirmatory model sweep. Match shared backbone, label/query access and update caps; report parameter counts and actual wall time.

**Endpoints:** enumerate actual discrete one-step mutants within the four sites. Primary is center-mean absolute error of the **signed 90th percentile neighbor-minus-center function difference**, divided by training-label SD. Freeze the quantile convention (`linear`) and ties by genotype. This endpoint avoids a function/noise threshold being the primary decision. It is an operational upper-tail summary under uniform sampling of the declared one-step mutations, not the best possible mutation or an evolutionary endpoint. For orientation, the 90th percentile roughly corresponds to the median best of seven IID neighbor draws with replacement; it is not the expected outcome of a multi-round campaign. Secondary: sequence MSE/Spearman/top-10% precision; WT-level fraction above the assay's published WT reference (not a universal functional/nonfunctional boundary); beneficial fraction above an operational 0.1 training-label SD, with 0/0.05 SD sensitivity. Verify WT reference units (which may be log units), and compare improvement margins to training-replicate uncertainty before registering their interpretation; if unsupported, call them operational measurement thresholds, not credible biological improvements. Keep missing measurements unknown and report censoring.

Report two predeclared center-information tracks: (i) fully blind predictions, including the center; (ii) measured center function provided equally to every method only at scoring, counting one additional assay query per center. Track (ii) only replaces the center term in each reported neighborhood difference; it does not seed neighbor solvers, alter conditioning inputs, refit/calibrate a model or become additional training data. It isolates neighbor prediction from shared center error. Include the deterministic current-function-only heuristic that assigns every neighbor the measured center value. More elaborate fitted current-function-to-neighborhood baselines would require additional training-neighborhood labels and must not receive them outside the common budget. Both tracks concern local opportunities; neither by itself demonstrates information about future directed evolution.

**Decision and uncertainty:** the primary contrast is direct scalar phenotype EqM versus ordinary function MSE, with the quadratic null and matched potential-regression controls required for attribution—not the best test-performing arm. Use a proposed 5% primary-error reduction / ≤10% sequence-MSE degradation feasibility gate, requiring a favorable primary direction in all three seeds. A field-training-specific interpretation additionally requires the primary direction to hold against the matched potential-regression and quadratic-null controls; otherwise describe any gain as shared with those controls. Do not choose between the two center-information tracks using test results: the fully blind track is primary, the measured-center track secondary. Report all routes; scalar-vs-free-field and scalar-vs-dot are secondary parameterization contrasts. Since phenotype dimension is one, these do not isolate a conservativeness advantage. Architecture-matched relative-potential regression shares the analytic base, gauge freedom and root-iteration budget. Seed SD is optimization variability, not biological replication. Report paired per-center errors and conditional resampling summaries with dependence limitations; no cross-protein significance claim from one assay. Hash/freeze all fitted states and predictions before unlocking test outcomes. After final scoring, do not tune this method on that test.

**Evolvability gate (source feasibility first, not after months of modeling):** independently audit comparably evolved starting backgrounds and endpoints before committing to an evolvability claim. First test whether measured neighborhoods add information beyond measured starting function under grouped outcome validation. Count independent starting backgrounds, not repeated mutants/campaign observations. If coverage or independent backgrounds are inadequate, explicitly narrow the demonstrated application to local opportunities; do not launch a large landscape-modeling effort to compensate for a missing endpoint.

## 7. Order, bounded effort and hardware

| Order | Work / uncertainty resolved | Maximum initial fitting work | Proceed / revise / stop |
|---|---|---|---|
| C0, now | Identity of field/energy/function; cleanup and existing evidence | No training; quadrature/linear-algebra checks only | Done as mathematical/empirical target audit; advisor review of assumptions remains important |
| Data gate | Protected outcomes, geometry, measurement validity | Metadata/provenance only, no new test values | Fail → no confirmatory protein run |
| C1 | Can each parameterization fit a true multi-basin conservative field? | 9 fits ×5,000 updates; one globally matched LR rescue only if triggered | Pass scalar correctness gate or stop architecture search |
| C2 | Conservative restriction versus optimization; native target and sampler | 9 fits ×5,000; same bounded rescue rule | Require oracle-relative learning, quantify any tradeoff; do not demand impossible Bayes matching |
| C3 | Does the identified phenotype-field adaptation beat its regression/null controls? | 24 structured-task fits +18 independent-label fits; equal two-rate tuning budget; 5,000 updates/fit | Fail the structured-task/null gates → stop this adaptation before protein evaluation |
| Protein | One assay, one representation, one label budget | 24 neural fits (including equal two-rate seed-0 selection) ×5,000 updates, plus two ridge references | Apply frozen primary contrast; no post-test rescue |
| Later only | Representation sensitivity, other assays, true evolution | Separate preregistration after earlier decisions | No automatic full benchmark or generation branch |

For C1/C2, the rescue cap is shared: at most one extra learning rate per stage, available to every method. C3/protein instead have the explicitly budgeted two-rate validation selection above; there is no further rescue. No width/depth/schedule search. Never retry a completed final test comparison under a new setting while treating the same test as confirmatory.

Measured local reference: 1,000 updates for the 320-D/128-width protein head took roughly 7.4 s supervised, 17.4 s combined and 15.2 s EqM-only on four CPU threads; MPS was slower. The existing 8,192-sequence ESM cache took about 157 s to compute on MPS, excluding download. These are historical measurements, not timings of the proposed objectives or a promise of future runtime.

Planning estimates: allow 10–30 minutes CPU for C1+C2 and oracle/projection work, 30–90 minutes for C3 including diagnostics and iterative prediction, and 20–60 minutes for one conditional protein comparison after the data gate; reserve an additional 1–2 hours for implementation checks, inspection and writing. These are loose envelopes extrapolated from small heads, to be revised after one instrumented warm-up—not authorization to fill time with more runs. New full-sequence embedding time depends on assay size and must be measured separately. No rented GPU or cluster is justified for these heads. A frozen encoder may use local MPS; large encoders or fine-tuning require a new resource decision.

## 8. Unresolved questions and review conditions

- The curl derivation and empirical witness identify a real restriction, but the size of its effect on useful sampling/generalization is untested. Ambient Gaussian-noise dimension still matters even when the clean covariance spectrum is low rank. C2 addresses that; local nonzero curl alone does not prove scalar inferiority.
- The conditional phenotype target is label-aware but provides no additional labels. C3 must demonstrate value beyond its MSE-equivalent quadratic null and matched potential-regression control, not just beat a weak predictor.
- No candidate protein test has yet been certified unexamined. Existing dataset availability and published benchmark membership do not establish protection or independence.
- The four-site complete-ball coverage, assay reference units, floors and uncertainty still need label-restricted auditing. This document does not authorize changing thresholds after seeing test values.
- The revised route models E(phenotype, protein context), not an identified scalar fitness energy E(protein). Its interpretation must be agreed explicitly before protein execution; if E(protein) is essential, keep that objective-design question open rather than relabeling these predictions. Conditional noisy outcomes and calibrated uncertainty remain separate research questions.

**Ready-for-execution checklist:** exact fixture/oracle definitions and source hashes; shared model/optimizer budgets; saved raw component diagnostics; labeled/unlabeled access manifests; primary contrast and stop rules; an explicit dataset custodian/unlock boundary. If these cannot be satisfied, keep the experiment in development and do not consume new evaluation outcomes.

## 9. Execution results — October 21

**Decision: C1 passed; C2 did not clear its frozen comparison gate. C3 and protein fitting were not run.** Eighteen fixed-budget fits were completed on CPU (nine per stage, three seeds); no rescue was triggered and no test-driven refit occurred. [Executed results and metadata-only protein audit](../../experiments/controlled-fields/results.ipynb) contain tables, figures and qualifications. The two runners and immutable archives are adjacent to that notebook; each archive embeds executed source, the pre-run specification, final states, paired draw hashes, traces and predictions.

| Check | Result across seeds 0/1/2 | Interpretation |
|---|---|---|
| C1 direct scalar | Field NMSE 0.000064–0.000332; energy NRMSE 0.0073–0.0286; nearest-minimum basin agreement 99.61–99.80% | Passed every scalar correctness threshold |
| C1 dot energy | Field NMSE 0.000020–0.000045 | Lower field error than direct scalar in all three seeds; no demonstrated direct-scalar advantage |
| C2 conservative projection | Residual / oracle field energy 0.065946 on 65² and 0.065909 on 129² | Approximately 6.59% finite-domain conservative restriction; not neural optimization error |
| C2 direct scalar | Additional field error above projection 0.0344–0.0393 of oracle field energy | Passed its 0.05 field-fit threshold |
| C2 dot energy | Additional error 0.0161–0.0207 | Passed its field-fit threshold; lower error than direct scalar |
| C2 free vector | Bayes-relative excess 0.05031–0.05340 | All seeds narrowly exceeded the 0.05 threshold; stage gate failed |
| C2 sampling | All trajectories finite/in-domain; eight of nine fits assigned zero endpoints to the rare third component | Stability and average field risk do not establish useful basin coverage |

The C2 threshold misses are operational stop decisions, not statistical evidence of a large vector-model deficiency or a general verdict against EqM. The scalar and dot field criteria passed; the complete comparison did not. This does not test or reject the conditional phenotype adaptation. No biological prediction advantage has been measured in this execution.

The exact hidden-gamma oracle sent 7.03% of the fixed 1,024 starts to endpoints assigned to component 3, versus a nominal mixture weight of 10%; its sliced W1 to fresh mixture samples was 0.4223. Only scalar seed 1 retained that component (8.11%); the other eight learned arms assigned no endpoints to it. Component assignment uses maximum known mixture responsibility, not an assertion that all local critical points have been found. A **post-run, non-training diagnostic** applied interpolated derivatives of both saved projection grids to the same starts/steps: both assigned 0% to component 3, with full valid coverage. Thus the approximate conservative projection itself can alter basin coverage on this fixture; vector approximation error can also lose the component. This diagnostic is numerical, finite-domain and grid-dependent, and did not change the predeclared gate. Neither a scalar energy nor a small field error guarantees the intended generative distribution.

**Reporting qualifications:** the original C1 archive's `basin_agreement` combines nearest-minimum agreement with arrival within 0.1 of that minimum; the notebook separately recomputes both quantities from saved endpoints. The joint criterion is stricter and does not change the scalar pass. The vector seed-1 joint value (52.93%) must not be described as its basin-assignment accuracy (97.66%): its arrival fraction was 54.88%. C1 equal-wall-time checks used the last in-memory checkpoint below each common budget; final states and the selected steps/times are archived, but those intermediate weights are not. Source hashes, all paired training-stream hashes and independent field-metric reconstruction were checked. C2 fixed-input native loss and trainable-parameter gradients matched the explicit calculation before fitting. Additional checks on copied trained scalar/dot states verified energy derivatives and selected parameter gradients by float64 finite differences (an explicit precision-only cast at the constant t=0 embedding boundary is documented in the notebook). The original Poelwijk archive, encoder cache, source ZIP and canonical implementation remain unchanged, and its fitting flag remains disabled.

**Protein access audit:** the primary [Caltech TrpB record](https://data.caltech.edu/records/h5rah-5z170), revision 5, exposes distinct measured-summary and imputed ZIP members. Only the API and ZIP central directory were inspected; no member payload or new assay value was opened. The local FLIP2 header lacks source-landscape/measurement-status columns, and prior row-level outcome access is not certified. Exact source/member identifiers and checksums are recorded in notebook metadata. Complete-ball feasibility, quality/censoring rules and protected outcome custody remain unverified. The protein-data gate is therefore not cleared; Poelwijk remains development evidence.

**Next decision:** review the conservative-field/sampling claim in light of the projection diagnostic and the dot control, before authorizing a newly frozen experiment on fresh evaluation draws. Do not loosen this completed test's gate, tune on it, or proceed directly to a loss-weight sweep or protein training. The conditional phenotype hypothesis remains a separate, untested candidate; any decision to run it despite C2 must explicitly revise the stage-dependency rationale rather than claim this gate passed.

## 10. Replacement C2: separate optimization noise, field restriction and dynamics

**Prospectively frozen before the new fits, October 21.** The user requested a meta-level redesign and execution after §9. Original C2 remains a failed completed comparison; its scores and thresholds will not be changed. The replacement is a **development diagnostic on the same known law**, with fresh evaluation draws, not a claim that a new split makes the already studied fixture pristine.

### Why replace the global gate

C2 conflated attainable field approximation, noisy finite-budget optimization, topology after conservative projection, and distributional sampling. Its direct scalar already passed its projection-relative threshold; three narrow vector-control misses should not stand in for a failure of scalar differentiation or automatically reject a distinct one-dimensional phenotype prediction objective. Conversely, merely reducing vector error below 0.05 would not repair a lost basin. Equal average field risk does not imply equal critical points or basin volumes.

The strongest next diagnostic changes **one training ingredient**, not the mixture, noise schedule, architecture, initialization or threshold: replace each sampled native target T with its conditional expectation F*(U)=E[T|U]. For any field F_theta, including -grad E_theta,

L_native(theta) = E[||F_theta(U)-F*(U)||²]/D + E[tr Cov(T|U)]/D.

The second term is parameter-independent, so the population objectives and expected parameter gradients agree. Conditioning removes target noise, but not minibatch-input noise, conservative approximation error, finite capacity or optimizer error. The old empirical noise fraction was about 75% of target second moment; that is **not** a claim that 75% of parameter-gradient variance is removable. The conditional mean is hidden-gamma, not time conditioning. This derivation is a regression identity applied to the [native EqM target](https://arxiv.org/html/2510.02300v3), not a new likelihood interpretation. Exact access to F* is privileged synthetic-oracle information and cannot be assumed for a real protein assay.

### Paired execution and budget

Reuse all nine immutable native C2 final states as the sampled-target arm. Train **nine** oracle-target arms: scalar/vector/dot × seeds 0/1/2. Reconstruct exactly the original shared initial tensors and the entire 5,000 ×256 clean/gamma/noise streams, asserting their hashes against C1/C2 evidence. Both arms have identical input laws, sample streams, initial tensors, Adam 0.001 defaults, 5,000 updates, FP32/four CPU threads, and zero output initialization. Their expected objective is equal, but their realized gradients and optimizer histories intentionally differ. No learning-rate rescue, architecture change, extra updates, early stopping, selected checkpoint or new native fit is permitted. Validate parity between native loss/gradients and the fixed-draw expression, and between conditional-mean loss/gradients and the expanded expected-native-risk expression, before fitting.

Cache the exact 64-node-per-segment conditional means for paired corrupted training inputs, casting only teacher outputs to FP32 for fitting. Check first-block quadrature against order 128; require relative change <1e-5. Keep source and input/teacher hashes. Record oracle preparation separately from training cost; fixed updates do not make oracle-assisted training equal-cost or deployable. Check conditional second moments against realized native-target second moments over the full streams. Keep all final states and traces, including unfavorable arms.

Fresh validation corrupted inputs: NumPy 20261041, n=4096. Fresh final corrupted inputs: 20261042, n=32768, generated after all new states are locked. Same domain [-4,4]² and retention rule. No evaluation-based retries. New sampler starts: 1024 N(0,I), restricted to the domain, seed 20261043; unchanged 1000 steps at 0.01. New source-reference samples: seed 20261044, n=1024. New 128 sliced-W1 directions: seed 20261045. The original frozen source law and old 65²/129² projections remain the comparators; no easier mixture is substituted.

### Distinct answers and criteria

1. **Field learning adequate:** direct scalar oracle-target additional error above the 129² projection ≤0.05 of oracle field energy in every seed, with the free-vector oracle-target positive control ≤0.05 Bayes-relative excess in every seed. Report dot by exactly the same criteria, but it does not veto a correctly learned direct-scalar field. Preserve grid-refinement uncertainty and all native scores. This is an engineering accuracy criterion, not proof of practical benefit.
2. **Target noise explains much of the finite-budget gap:** predeclared primary comparison is free-vector Bayes excess, oracle-target versus native, on identical fresh inputs. Call the hypothesis supported only if mean reduction is ≥25%, with a favorable direction in every seed. Report each paired seed and the scalar/dot comparisons. A smaller improvement or a failed field criterion is a valid negative result; do not search for a favorable rate or fixture.
3. **Dynamical fidelity, separately per arm:** compare endpoint-component assignments to the appropriate attainable reference—Bayes field for vector, interpolated 129² conservative projection for scalar/dot. Require ≥95% assignment agreement and no more than 5 percentage points additional invalid/domain-exit paths for a sampler-fidelity pass. Count failures against agreement; report endpoint RMSE, both reference comparisons, component frequencies and sliced W1. Check both projection grids on these fresh starts. These labels are mixture-component proxies, not an exhaustive critical-point inventory. Passing field risk is not a sampler pass, and matching the projection is not recovering the source distribution.
4. **Generative interpretation:** retain any missing component and oracle-versus-source discrepancy as a limitation. No density-sampling guarantee or generic energy-to-fitness claim is granted by any of these tests. No single “all methods passed” Boolean replaces these distinct answers.

### Consequence for the thesis

A successful noise diagnostic would suggest variance/sample-budget interventions for future **native** optimization, not simply larger models or GPU training. A conservative projection that loses a component is a structural finding requiring a narrower generation claim or a changed objective, not more fitting to that same optimum. A noise-conditioned scalar flow could be a distinct conservative conditional-target control, but would change the native unconditional EqM hypothesis and is not added as another branch here.

The conditional phenotype experiment in §5 C3 asks a different identified regression question in one generated coordinate. Its eligibility depends on correct derivatives/target implementation, an adequate scalar learner and its own quadratic/null/ordinary-regression tests—not on a 2-D vector comparator crossing an arbitrary 5% margin or on a claim of full mixture generation. If field learning is adequate, the predeclared C3 protocol can be the next separate experiment; it must still earn its own advancement gate. This explicit dependency revision does not convert the old C2 to a pass or authorize protein training without C3 and protected-data certification.

## 11. Replacement execution and application follow-up

The §10 diagnostic completed nine oracle-target fits and reused the nine native fits. Its source, all states/paired hashes/traces, fresh predictions and source snapshot are in `experiments/controlled-fields/c2-oracle-results.npz` (SHA256 `e1a9a85e2b250b78236b4d22259e2d39d60421c94fcd9da7e3e79e4bbb953168`). [Executed notebook](../../experiments/controlled-fields/results.ipynb) displays the complete comparison. Original C1/C2 archives remain byte-identical.

**Field learning adequate: yes. Target-noise hypothesis supported: yes.** Paired vector Bayes-relative errors changed from 0.04924/0.04955/0.05265 to 0.01360/0.01257/0.01422: 73.33% mean reduction, favorable in every seed. Scalar excess above projection fell from 3.60–4.03% to 1.49–1.62%; dot from 1.71–2.12% to 0.79–0.99%. All new arms passed their field criteria. Oracle preparation cost 263.3 s and fitting 230.8 s; exact-target knowledge and its cost are additional, so this is a diagnosis rather than a deployable training-speed gain.

**Sampling remains qualified.** All new scalar/dot arms passed assignment fidelity to their projected reference; both projections and all six new conservative arms assigned no endpoint to the rare component. The Bayes reference assigned 8.89%. Oracle-target vector recovered it in two seeds but missed it in seed 0; its sampler-fidelity criterion passed 2/3 seeds versus 0/3 native vector arms. The sampled scalar seed-1 model retained it even though its field risk was higher. Therefore minimizing the field objective more accurately is not equivalent to preserving source-mode coverage. Neither more network capacity nor target-noise reduction alone repairs an optimum whose conservative projection loses a basin.

The old C2 remains failed under its original rule; its narrow numerical vector misses were not a broad rejection of scalar learning. New evaluation draws on the known law do not make this an independent confirmatory study. The continuous 2-D source is a stress test, not the finite-data/high-dimensional regime of the image paper. The defensible next native-optimization experiment would reduce gradient variance with a separately budgeted larger effective batch/averaging; it would still need independent sampling checks. No such additional native sweep is run here.

Under the explicit dependency revision frozen in §10, the already authorized **C3 synthetic phenotype comparison** completed the six-method / 42-fit / two-rate seed-0 protocol in §5; final results are in §14. It uses the native sampled target, not privileged oracle labels beyond the declared 64 training examples. Its initial shared tensors, common quadratic fields, one-coordinate native loss/parameter gradients, energy sign and conditional gauge checks passed before fitting. Complete fits are checkpointed durably. Test examples/labels are generated only after all selected states lock. C3 must pass its own ordinary-MSE/quadratic-null/potential-regression and independent-label gates before a protein run; the protected-data gate remains separately uncleared.

## 12. Prospective C3 corruption-averaging ablation

**Registered while the original C3 is fitting, before any C3 test outcome has been opened.** The nine C2 oracle fits support a target-noise explanation, but their oracle needs the known source law. For the conditional phenotype task with one observed training label per unique context, the empirical conditional clean law is a point mass at that training label. Therefore E[T|u,z_i] can be computed from y_i and the known corruption process alone; it needs neither the analytic synthetic function nor additional labels. It is also available for an empirical protein training table with one fixed phenotype per context. Replicates/multiple outcomes for an identical context would require the corresponding empirical mixture, not this single-label shortcut; measurement uncertainty is not solved by averaging artificial corruption.

Add **one** prespecified scalar arm, using this conditional mean in place of sampled T. Preserve the original six-method C3 test and its native-scalar primary gate. This is a separately reported prospective variance ablation, not a test-triggered rescue, and no best-on-test variant is selected. The new arm gets the same two rates on structured seed 0, reuses its chosen fit, runs structured seeds 1/2 at that rate and runs independent-label seeds 0/1/2 without new rate search: **seven additional fits**, for 49 total C3 fits. Same 64+64 label access, initial tensors, minibatch/gamma/noise streams, kappa, 5,000 updates, one-coordinate reduction, validation/checkpoint rule and 64-step inference. Reuse the exact C3 model and fit routine with an explicit isolated conditional-mean-loss binding; do not patch the canonical implementation or the running native C3 source. Keep completed fits durable and lock the new states before reading native C3 test outcomes.

For fixed label y, native u=g*y+(1-g)*epsilon and T=c(g)*(y-epsilon) imply E[T|u,y]=a(u,y)*(y-u), where a averages c(g)/(1-g) under the posterior density proportional to phi((u-g*y)/(1-g))/(1-g). Thus 4≤a≤20 and the root remains y. For stable quadrature set s=-log(1-g): posterior mass becomes phi(y+(u-y)*exp(s)) ds, and the coefficient is 4*exp(s) below log(5), 20 above. Integrate in two segments, with a per-point upper bound log((abs(y)+12)/abs(u-y)), at least log(5); omitted Gaussian tails are negligible on the declared finite label/noise regime. Exact u=y is handled by the zero-field limit. Use 64 nodes/segment, compare with 128 over a fixed probe grid and with an independent gamma-space quadrature away from the root. Verify coefficient bounds and conditional-risk/parameter-gradient identities before fitting. This is a numerical approximation to a known conditional mean, not a new noise schedule or time-conditioned network.

Use the same final test pools as native C3, with the seven states fixed first. Report its paired MSE against native scalar and against ordinary MSE, the quadratic null and potential regression. A positive application result requires the original ≥5% mean improvement against each of those three controls, favorable directions in all three seeds, finite prediction coverage and no independent-label analysis flags. Report native and averaged variants separately, whether favorable or not. Ordinary MSE already supplies the fully corruption-averaged quadratic-null population objective; another averaged-quadratic arm is unnecessary. Do not claim parameterization superiority against vector/dot arms with different target-noise treatment. No new protein run is authorized by a toy result; protected data and interpretation remain separate gates.

## 13. Practical C2 target averaging, without a source-distribution oracle

**Prospectively specified before its fits.** The §12 averaging identity is more general than the unique-context interpretation: conditioning on the observed clean label during training is legitimate even with replicated/noisy labels. The resulting target estimates E[T|U,Y,Z], not necessarily the full E[T|U,Z], but averaging over Y restores the same expected parameter gradient. A mixture over replicate labels is needed to compute the full context-conditional Bayes target, not to preserve the training objective under this partial averaging. Artificial-corruption averaging does not remove measurement noise.

For unconditional C2, use the nested estimators T, E[T|U,X] and E[T|U], where X is the clean training example. The last requires the source oracle; **E[T|U,X] needs only the clean/corrupted training pair and the known Gaussian corruption law**. All three have the same population loss minimizer and expected parameter gradient, with decreasing conditional target uncertainty. This supplies a practical counterpart to §10, rather than treating privileged oracle performance as a deployable method.

For D=2, set delta=U-X, r=||delta|| and p=X·delta/r. The change of variable t=1/(1-g) gives a normal density proportional to exp(-||X+t*delta||²/2) truncated to t≥1. Its canonical target multiplier is b(t)=4*min(t,5). Hence

a(U,X)=E[b|U,X]=4*(1+integral_1^5 SF(r*t+p)/SF(r+p) dt),

and E[b²|U,X]=16*(1+2*integral_1^5 t*SF(r*t+p)/SF(r+p) dt). The averaged vector target is a*(X-U); its coordinate-mean second moment is ||delta||²*E[b²]/2. Stable log survival ratios and fixed 64-node quadrature on the bounded interval [1,5] avoid endpoint singularity; require agreement with 128 nodes and independent gamma-space quadrature on fixed training probes before fits. Handle delta=0 by its zero-field limit. This implementation is explicitly 2-D; the general-dimensional posterior is available through a one-dimensional integral but is not silently implemented by this D=2 shortcut.

**Execution:** nine additional clean-conditioned-mean fits, same scalar/vector/dot initializations, exact original training streams, 5,000 updates, batch 256, Adam 0.001 and CPU/FP32. No tuning or rescue. Reuse all nine native and nine full-oracle controls. Queue behind the two C3 jobs, avoiding a third simultaneous training workload. Condition only the target, not the model input; no source means, weights or covariance enter the averaging function. Cache targets and record their preparation time separately. Check native second moments and expected-native versus averaged-loss parameter gradients before fitting.

Evaluate on the same explicitly **development-only** C2 replacement input/start/reference pools to retain a paired three-estimator comparison; no fresh-confirmatory claim is made. Keep 0.05 Bayes-relative vector / additional-above-projection scalar and dot thresholds in every seed. Report whether all nine practical field criteria pass, each paired change and separate sampler fidelity, using the same Bayes/vector and projection/conservative reference definitions. No mode-coverage guarantee follows. A failure is retained and does not trigger another target, rate or fixture search. This is one theoretically specified variance ablation, not a broader sweep, and does not alter the original C2 verdict or either C3 gate.

## 14. Final follow-up outcomes and decision

All **67 new synthetic fits** completed: nine full-oracle C2, nine practical clean-conditioned C2, 42 native C3 and seven averaged-target C3. Original native C2 states were reused; original C1/C2 and protein archives were preserved. No protein training was resumed. The executed notebook contains every seed, traces, field/sampling comparisons, prediction profiles, numerical critical-point checks and a per-draw quadratic-null loss/gradient equivalence check.

### Replace the single C2 veto with separate questions

| Question | Result | Interpretation |
|---|---|---|
| Can these architectures learn the attainable field? | Full-oracle averaging passes the field criteria; vector excess falls 73.33%, improving every seed. | Target noise explains much of the original finite-budget optimization gap. This privileged source oracle is a diagnostic. |
| Does practical corruption averaging reliably fix native C2? | Vector excess 0.04769/0.04652/0.05642; only two seeds pass. Mean paired improvement 0.53%, third seed worse. Scalar/dot field criteria pass. | **No all-seed practical C2 pass.** Averaging removes about 2.27 of 24.37 conditional target-variance units, not all uncertainty or an identified fraction of gradient variance. |
| Does accurate field fitting imply source recovery? | Both projection grids miss the rare component; full-oracle scalar/dot match their projection and also miss it. | Keep field learning and generation separate. Multistart numerical searches find two minima and a saddle on each projected grid versus three stable Bayes roots; this is a finite-domain numerical diagnosis, not an exhaustive continuum theorem. |
| Does direct-scalar EqM improve prediction beyond matched regression? | Native and practical averaged scalar both fail their registered C3 application gate. | Prediction benefit must earn biological advancement independently; a green oracle field diagnostic is insufficient. |

### Prediction comparison

Mean normalized test MSE over the three optimization seeds (lower is better):

| Method | MSE |
|---|---:|
| Ordinary MSE regression | 0.02631 |
| Quadratic EqM null | 0.01964 |
| Potential regression | 0.02231 |
| Native direct scalar | 0.02565 |
| Practical averaged direct scalar | 0.02078 |
| Free vector field, exploratory | 0.01517 |
| Dot energy, exploratory | 0.01382 |

Practical averaging improves scalar MSE 18.99% and ordinary-regression MSE 21.00%, with favorable directions in every seed. However, it is **5.83% worse than the quadratic null** on mean MSE. Its 6.87% mean improvement over potential regression also fails the every-seed requirement. Native direct scalar fails its gate as well. Predictions are finite and neither variant triggers the independent-label flags. These are three optimization seeds on one synthetic fixture and one fixed labeled split, not three independent datasets or evidence of protein generalization. Free/dot are useful exploratory leads, not retroactive replacements for the registered direct-scalar candidate. In a single generated coordinate every smooth field is conservative, so C3 cannot identify a benefit from conservativeness itself.

For the quadratic null E(u,z)=kappa*(u-f(z))²/2, its sampled EqM loss divided by kappa² is exactly ordinary squared error against the augmented pseudo-label u+(c(g)/kappa)*(y-epsilon). The notebook verifies identical losses and all parameter gradients on the same draw. Thus the null's gains over ordinary MSE can arise without training through a general scalar energy's input gradient; beating plain regression alone does not establish the proposed contribution.

**Decision:** preserve the original failed C2 verdict and use the replacement as characterization, with matched prediction/null performance as the application gate. Stop the current direct-scalar-to-protein progression. Do not add a rate, fixture, architecture or batch search to turn this test green. Any subsequent method experiment needs a new prospective hypothesis and independent evaluation; the strong dot/free toy results do not select that hypothesis automatically. Protein work additionally requires the still-uncertified protected-data audit. No GPU/full-training decision follows from this toy experiment.

### Verification and provenance

An independent replay audit checked all 27 C2 model states and all selected native/averaged C3 predictors, recomputed full saved test metrics and field risks, reconstructed selection/augmentation streams, checked source/specification/state hashes and verified training-only scaling. Averaged C3 states locked before native C3 final outcomes existed. Original data and canonical implementation archives remain byte-identical. All new analytical notebook cells executed successfully; no additional fitting occurred during replay.

The current `c3_mean.py` adds one archive-readiness wait condition after launch, preventing a future reader from opening an incompletely written parent ZIP. The exact executing source is embedded in its archive; AST comparison confirms only this I/O wait condition differs. All training, target, selection and prediction code matches. This exception is recorded rather than claiming byte identity between the current runner and its executing snapshot.

## 15. Ten-hour continuation: outcome-blinded feasibility and failure diagnosis

**Registered October 22 before the following analyses.** Continue the existing goal without reopening its completed gates. No extra fitting, learning-rate trials, solver selection, test-based method promotion or protein training is authorized by this analysis. Preserve every existing result archive and original pilot state.

1. **C3 failure diagnosis, inference only:** replay every selected structured-task state on the original fit/validation sets and the fixed first 512 test contexts. Report fit/validation MSE, 64-step terminal residual, and the difference between the registered 64-step prediction and a fixed 256-step continuation at the same 0.05 step. For all iterative methods, inspect local field slopes at the registered prediction and changes from starts −2/0/2 on these same contexts. Do not select a better start, checkpoint or step count, and do not replace official scores. Use observed train/validation errors and convergence diagnostics to distinguish evidence of fit/generalization error from numerical truncation; these probes cannot prove a unique causal explanation.
2. **TrpB geometry without outcome inspection:** inspect the header of the already identified measured simplified primary CSV, then parse only genotypes and measurement-presence flags if its schema permits. Never display, retain in an artifact or numerically analyze function values. The importer necessarily accesses/decompresses CSV payload bytes; report that new machine access explicitly, separately from exposure of scores to the analyst. Keep imputed files unopened. Validate source member size/CRC and record exact source revision and hashes. Reconstruct the published reference/site map from primary methods or author metadata. Register a fixed genotype-only ordering before complete-ball selection; preserve the 64 distance-3 validation exclusion, distance-4 centers and 32 disjoint 77-vertex balls rule. Lack of quality flags or uncertain prior access cannot be converted to protection by successful geometry.
3. **Durable deliverables:** append executed diagnostics to the existing results notebook, record the genotype-only manifest and custody limitations if feasible, update the experiment recommendation, and preserve original source/result hashes. This work can establish feasibility or expose another stop condition; it cannot make the failed C3 application gates pass.

### §15 executed outcomes

**C3 numerical truncation is not the observed bottleneck.** Replayed every selected structured-task model on the 64 fit/64 validation examples and fixed first 512 test contexts. Native direct-scalar fit/validation normalized MSE averaged 0.005155/0.029909; practical averaged scalar 0.001303/0.021548; quadratic null 0.001368/0.024918. All iterative models had terminal field RMS below 1e-6 on this probe. Across all 15 iterative states, 64→256-step continuation changed no prediction by more than 2.24e-8 standardized phenotype units; changing the start between −2/0/2 changed predictions by at most 8.35e-7. All probed local Euler slopes were stable. The result supports a fitted-field/generalization explanation rather than too few solver steps; it does not uniquely identify the remaining causal mechanism. Full 4,096-point official scores and gates remain unchanged. Do not spend the next budget on longer inference or more initializations.

**TrpB complete-neighborhood geometry is feasible.** The specified primary measured CSV has 193,170 rows including stop variants; 159,129 standard-amino-acid genotypes have numeric fitness-token presence. Their distances from VFVS at sites 183/184/227/228 are 1/76/2,166/27,368/129,518 for distances 0/1/2/3/4. All 2,243 possible distance≤2 genotypes are available. A fixed genotype-only reservation selects 64 distance-3 validation sequences. Of 104,255 complete distance-4-centered 77-vertex balls, 103,285 avoid validation overlap. The fixed SHA256 ordering selected 32 mutually disjoint balls (2,464 unique full sequences), with no fit/validation overlap. Independent tensor-based availability counting and full deterministic selection replay agree. This confirms geometry on the chosen availability definition, not outcome reliability or protection.

The single new [genotype-only manifest](../../experiments/controlled-fields/trpb-geometry.npz), SHA256 `8c6fe34a699a057291d5da220b2981b3ced129c263567c22c8f1ed9227d937a0`, stores genotypes, presence flags, split reservations, reference and exact extractor source; **no fitness values or activity flags**. The importer accessed/decompressed the CSV payload and tested fitness-string syntax without numerical outcome analysis or score exposure to the analyst. This is a new access event, so the earlier no-decompression audit statement remains historical, not a description of October 22. Source member CRC32 is `022bb57d`, raw SHA256 `d7e3ab4bcb721819ddf79ac0c9d322046dcdc4ce7d0df7d5ccd423fee771cb76`. The imputed member was not opened. No claim is made to have recomputed the 3.3-GB publisher ZIP checksum.

The [primary paper's methods](https://doi.org/10.1073/pnas.2400439121) exclude insufficient-count variants, subtract stop-variant growth, normalize each timepoint by its maximum, then average across timepoints/replicates. The published phenotype therefore includes dataset-wide calibration; it is not untransformed growth or a training-only normalization. The simplified CSV has no per-replicate uncertainty/censoring columns. Per-row quality, usable uncertainty thresholds and exact prior outcome access remain uncertified. Successful geometry does not clear these gates or the failed C3 gates. Do not call the frozen genotype reservation a pristine confirmatory test.

## 16. Prospective numerical robustness of the C2 projection finding

**Registered October 22 before calculation.** The missing rare-component basin is currently a finite-domain, edge-discretization observation. Before developing it into a thesis claim, distinguish it from boundary/truncation and discretization artifacts. This is numerical oracle analysis, not new model training or another attempt to clear a completed C2/C3 gate.

Retain the same mixture and exact hidden-gamma oracle, order 64 per segment (refine to 128 on fixed probes). Reuse the original edge-projection results on domain [−4,4]² at 65²/129². Add edge projection at 257² on that domain; edge projections at 129²/257² on [−6,6]²; and an independent bilinear finite-element weighted-gradient projection at 129²/257² on each domain. The finite-element objective integrates both gradient coordinates at a fixed 2×2 Gauss rule in every cell, fixes the center-node gauge and uses natural residual-flux boundaries. These are seven new solves; no resolution/domain search beyond this list. Verify residual normal equations and known conservative-potential recovery before interpreting mixture results.

For topology, use the same cubic nodal-energy interpolant convention as the prior diagnostic; search from the three component means plus the fixed 9×9 grid on [−3,3]², report all distinct converged stationary points and Hessian signs, and check the field near every component. This is not exhaustive continuum certification. Report native finite-element/edge objective values with their quadrature conventions, and compare interpolated fields and projected-energy differences on fixed common queries without calling different quadratures identical risks. Larger domains change the conditioned-domain objective and are sensitivity analyses, not replacements for the original experiment. Preserve all outcomes, including any recovered rare-component minimum, and qualify the current structural interpretation accordingly.

### §16 executed outcome

All seven new solves completed. The original/reused grids plus every new edge/bilinear projection found two minima and one saddle with the fixed 84 starts; none recovered a rare-component minimum. New fields differed from the original 129² projection by 0.034–0.243% on the fixed common grid. Normal-equation residuals were below 4e-13; both schemes first recovered the exactly representable conservative preflight potential. The conclusion survives the specified discretization, resolution and boundary sensitivities, while remaining numerical rather than exhaustive continuum evidence. The [source/energy/result archive](../../experiments/controlled-fields/c2-projection-robustness.npz) SHA256 is `bd9b3c75d22da0b095d64e76e79eda5c30993d48878a2bed0718b2730f2c3893`.

## 17. Prospective replication across labeled subsets

**Registered October 22 before the new fits and test generation.** The §14 negative prediction result is conditional on one 64-example fit set and one validation set. Optimization seeds do not establish robustness to which examples were labeled. Test that specific uncertainty with a fixed replication, not a search for a green gate. This is a separate follow-up to the completed development comparison; no original verdict is overwritten, no winning route is promoted into protein work, and protein advancement remains closed regardless of this replication's outcome pending a separately justified decision and data certification.

Reuse the exact C3 synthetic function, original 13×2 matrix A, architecture, canonical implementation, scalar target, normalization, analytic base kappa=7.2, matched initial tensors, 5,000 updates, batch 256, validation every 250 updates and earliest-minimum selection. Include all seven existing methods: ordinary MSE, quadratic null (equivalently augmented-label regression), potential regression, native direct scalar, free vector, dot energy and practical averaged scalar. Fix every rate at 0.001, already selected for every route in the first comparison. No new rate, architecture, averaging formula, label budget, start or solver search. Preserve 64-step zero-start inference at step 0.05. Reuse the archived C3 trainer and model declarations and the archived practical conditional-target helper through explicit isolated loss bindings; do not patch canonical or previous runners.

Use three independent fit/validation/test draws. For replication r=0/1/2, source NumPy seeds are 20261061+10r (64 fit), 20261062+10r (64 validation), 20261063+10r (4,096 test). Fit-set-only feature and phenotype scaling. Optimization seeds 0/1/2 on the structured function; all methods share the labeled subset and minibatch/gamma/noise streams within seed. Add an independent-label control for optimization seed 0 for each method/subset, using NumPy seed 20261064+10r to draw 64 fit, 64 validation and then 4,096 test labels in order. Total: three subsets × (seven methods × three structured seeds + seven methods × one independent seed) = **84 fits**. Any nonfinite fit consumes its opportunity and is reported; no retries. Keep partial fits durable. Lock all selected states for all subsets before generating any new test labels, and hash predictions before scoring.

**Primary descriptive contrast:** practical averaged direct scalar versus the quadratic/augmented-regression null. Report each subset's mean MSE over its three optimization seeds and the paired fractional difference; report how many subsets favor each method. Also report native scalar versus all three registered regression controls, all seven method scores, fit/validation errors, selected steps, finite coverage, cost and independent-label flags. Keep the original ≥5%/every-seed advancement rule only as a clearly labeled descriptive check, not a newly authorized biological gate. With only three labeled subsets, avoid significance claims; test contexts and optimizer seeds are not independent labeled-data replications. Interpret any changed ordering as uncertainty in generality, not retroactive success of the first test. Do not add more subsets after seeing these outcomes.

## 18. Genotype-only identification certificate for the proposed endpoint

**Registered October 22 before calculation; no assay labels or fitting.** Extend the fourth-order extrapolation caveat in §6 to the actual signed-q90 neighborhood endpoint and both center-information tracks. On the frozen TrpB genotype manifest, construct a synthetic additive phenotype from fixed alphabet indices and site weights [1,2,3,4]. Define a second synthetic phenotype by adding 20 fit-pool SD to nine lexicographically first distance-4 neighbors of each of the 32 selected centers. The balls are disjoint and each has 72 distance-4 neighbors, so these 288 perturbed genotypes are distinct, are not any center, and are outside every distance≤2 fit genotype and every distance-3 validation genotype. Each point perturbation is a product of four nonreference categorical indicators, hence an allowed fourth-order interaction with no signal on distance≤3.

Verify exact equality of the two landscapes over the entire 2,243-genotype fit pool, all 64 reserved validation genotypes and every measured center. Compute both landscapes' exact 76-neighbor signed 90th-percentile differences with NumPy's `linear` convention; report their separation in the known synthetic fit-pool SD. This deliberately large counterexample is an identification certificate, not a realistic noise model, empirical statement about TrpB, extra benchmark selected to favor EqM or a claim that actual protein extrapolation is impossible. For any identical-data predictor, at least one of the two endpoint errors is at least half their separation by the triangle inequality. The same information limit applies to ordinary regression and phenotype EqM; it motivates explicit structural assumptions and the pairwise baseline, not an algorithmic winner.

### §18 executed outcome

The two synthetic landscapes match all 2,243 fit-pool labels, 64 validation labels and 32 measured centers exactly. Their 32 signed-q90 neighborhood endpoints differ by 17.156–19.348 synthetic fit-pool SD (median 18.369). Thus some error of at least 8.578 synthetic SD is unavoidable in one of these two worlds for any identical-information predictor. This is a formal counterexample for unrestricted fourth-order effects, not an estimate of protein epistasis. Measured centers do not eliminate the need to infer higher-order neighbor outcomes. Pairwise extrapolation, EqM and a flexible regressor therefore need explicit inductive assumptions and empirical validation; none obtains unseen interaction information merely from its objective.

The primary Caltech metadata was rechecked on October 22: public version v2 / API record revision 5, unchanged file size/checksum, dataset rights `CC0-1.0`. This verifies source identity and the published rights declaration; it does not resolve measurement reliability or prior outcome exposure. No thesis manuscript prose or template chapters were changed; these files remain experimental research records.

## 19. Prospective dimension diagnostic for the hidden-noise oracle

**Registered October 22 before calculation; no fitting.** The 2-D mixture counterexample does not characterize the paper's qualified high-dimensional/finite-data regime. Separately test hidden-noise concentration and local Jacobian asymmetry for continuous Gaussian sources at D=2/8/32/128/512. In each case half the coordinates have variance 0.25 and half variance 4, keeping anisotropy fixed. Use 1,024 clean/noise/uniform-gamma draws per D from NumPy seed 20261080+D, native c(gamma), and also evaluate the same clean points. These are five prespecified dimensions, not a search for a dimension that passes a new gate.

Integrate the known Gaussian posterior over gamma with 256 Gauss-Legendre nodes per segment [0,0.8]/[0.8,1]. Work in log density and exploit the two equal-variance coordinate groups. For group j, F_i=u_i E[b_j(gamma)|u], b_j=c(gamma)*(gamma*variance_j-(1-gamma))/(gamma²*variance_j+(1-gamma)²). The Jacobian is delta_ij E[b_i]+u_i*u_j Cov(b_i,-1/v_j). Report posterior gamma SD, absolute and relative Frobenius norm of J−Jᵀ, and field RMS at clean versus corrupted draws. Validate D=2 against the independent adaptive Gaussian integral already in `target_checks.py`, validate directional derivatives in every D and refine 256→512 nodes on fixed probes. No conservative projection or neural approximation is computed in these high-dimensional cases; reduced relative local asymmetry would not establish negligible global projection risk or source recovery. Continuous Gaussian examples still do not reproduce the paper's finite empirical support assumptions. Keep those scopes explicit regardless of trends.

### §19 executed outcome

Median posterior-gamma SD falls from 0.27165 at D=2 to 0.03202 at D=512, while median absolute Jacobian asymmetry rises from 0.92388 to 15.23300. Relative asymmetry is nonmonotone: medians 0.21565/0.51255/0.49884/0.35652/0.17236 at D=2/8/32/128/512; its D=512 90th percentile is 0.89214. Clean-point per-coordinate field RMS falls at high D but remains nonzero (0.97525 at D=512). Thus concentration alone is not evidence of exact conservativeness or vanishing absolute asymmetry. No high-dimensional global projection cost or source-recovery claim is established. Adaptive D=2 integration, full-Jacobian norm reconstruction, directional derivatives in every D and 256→512 quadrature checks pass. These continuous Gaussian populations remain outside the finite empirical-support assumptions of the cited EqM analysis.

## 20. Prospective canonical-head and far-field audit

**Registered October 22 before probes; no fitting.** The preserved direct-scalar head applies non-affine LayerNorm before a fixed-condition affine scalar readout. For H hidden coordinates, the normalized token has Euclidean norm at most sqrt(H). With fixed t=0/class=0 conditioning, write v=w*(1+scale), C=w·shift+b; then |E(x)−C|≤sqrt(H)||v|| for the one-token adapter. Check this bound on all saved scalar states and distinguish it from an unproved universal gradient-decay claim. A globally bounded energy alone cannot supply a normalizable exp(−E) density on unbounded Euclidean space. This is an architectural fact, not a defect relative to an EqM objective that provides no likelihood identity. The analytic quadratic base in C3 intentionally changes this tail behavior.

Evaluate all nine C1 states and the native/full-oracle/practical C2 states (nine each, without counting duplicated native controls twice) on 64 equally spaced directions, angles 2*pi*k/64+pi/128, and radii 1/2/4/8/16/32/64/128/256. Report median/min/max field norm, energy range for explicit energies and the direct-head energy bound. C1's known polynomial field is available at every radius; compare C2's known oracle only through radius 32 to avoid underflow. These radii outside the registered training domains are descriptive extrapolation probes, not new accuracy gates or claims that any method was trained for arbitrarily large inputs. Do not reuse a low gradient norm as a density or fidelity score; the paper's reported OOD experiment uses energy and its dot variant, a separate claim. Retain every method/seed and leave the original C1/C2/C3 verdicts unchanged.

### §20 executed outcome

All 36 states were replayed and all 12 direct-head energy bounds held on the fixed rays. Directional-median field norms (then median over seeds) fell from radius 2 to radius 256 as follows: C1 scalar 2.6412→0.02566, C2 native scalar 6.2132→0.01598, full-oracle scalar 6.4936→0.05989 and practical scalar 6.2328→0.01604. Vector and dot field norms instead saturated at nonzero levels on these rays. None is thereby certified accurate arbitrarily far outside its training domain. The observation reinforces that a small field norm need not certify proximity to data or accurate extrapolation. It does not alter any finite-domain gate, imply a canonical implementation mismatch, or reproduce the paper's energy-based OOD benchmark. The bounded-energy argument applies on unbounded input space; a bounded domain or the C3 quadratic base changes the normalization question.

## 21. Prospective noisy-phenotype identification check

**Registered October 22 before calculation; no labels or fits.** The deterministic phenotype-root result in §4D does not establish a conditional-mean predictor when outcomes are noisy. Evaluate the exact one-coordinate native Bayes field for five fixed clean-outcome laws: a point mass at 1; Gaussian N(0,0.04); Gaussian N(1,0.04); Gaussian N(1,0.25); and a mixture 0.8*N(−1,0.01)+0.2*N(1,0.01). Use the same native Gaussian corruption, uniform hidden gamma and c(gamma). These examples are a target-identification audit, not a new learned benchmark or attempt to clear C3.

For nondegenerate Gaussian components, integrate analytic conditional moments with 128 Gauss-Legendre nodes per segment, refining to 256 on a fixed grid. Use log posterior weights; validate fixed-point fields against an independent adaptive one-dimensional integral. For the point-mass control, reuse the checked clean-conditioned target helper. From u=0 take the declared 64 steps at 0.05, and separately locate field roots on [−4,4] by fixed-grid bracketing and classify local stability by finite differences. Report mean, variance, oracle solver output, squared bias from the conditional mean, and expected point-prediction MSE Var(Y)+(prediction−mean)² versus the Bayes-mean MSE Var(Y). Do not call a field root the conditional mean or a calibrated uncertainty estimate unless this calculation supports it. No neural state, protected outcome or completed gate is changed.

### §21 executed outcome

Deterministic and zero-mean symmetric controls return their means. For N(1,0.04), the oracle 64-step output is 1.15279, with expected MSE 0.06335 versus the mean predictor's 0.04. For N(1,0.25), it is 1.70165, with MSE 0.74231 versus 0.25. For the skewed mixture, it is −1.03444 versus mean −0.6, with MSE 0.83874 versus 0.65. The Gaussian-mixture quadratures agree with independent adaptive integrals; root bracketing and derivative signs confirm stable equilibria. These calculations establish that even a perfectly learned native phenotype field and effectively converged solver need not identify the conditional mean under noise. The actual magnitude for a protein assay requires training-only replicate-uncertainty evidence, not extrapolation from these chosen noise levels. The quadratic-null objective remains ordinary MSE in expectation for noisy Y as well, so its population optimum targets the mean even when the unrestricted field/root algorithm does not. No previously completed gate changes.

## 22. Prospective training-only TrpB replicate audit

**Registered October 22 before numerical assay access.** Header-only inspection of the primary measured summary identified two replicate scores, raw/background-subtracted growth rates and initial sequencing counts. Resolve the noise-scale uncertainty using **256 training genotypes only**, chosen from the frozen distance≤2 pool by ascending SHA256 of `scalar-eqm-trpb-training-audit-v1/20261022/` plus genotype (lexical tie break). Freeze this selection before fetching numeric rows. This extends the data audit; it is not protein model fitting and does not clear the failed C3 or prior-access gates.

Read only the already identified measured summary and simplified members, verify their published-member CRC/size and SHA256, and discard every nonselected row before any numeric conversion. No validation or test outcome, activity flag, imputed row or score-based selection is allowed. Record that the importer necessarily decompresses the full CSV payload in memory; numerical values exposed/saved are restricted to the 256 training genotypes. Keep the exact importer, genotype selection and selected training values in one compact audit archive, with hashes and a strict field allowlist. This is a new training-label access event; earlier no-outcome-access statements remain historical.

Verify normalized summary-average versus simplified fitness, replicate averaging, initial-count fields and the source reference/site mapping. Report training-label SD, replicate disagreement RMS/median/90th percentile, and RMS-disagreement/2 as an **assumption-dependent** SD of the two-replicate mean. That estimate requires independent equal-variance replicate errors and is affected by shared calibration/biological biases; two replicates cannot identify all error components. Compare it descriptively with training-label SD and the operational 0.1-SD beneficial threshold. Do not call that threshold statistically credible merely because the aggregate estimate is smaller. Keep all 256 rows regardless of activity or quality findings; report invalid/missing entries rather than switching genotypes or sources. Per-timepoint coverage/censoring and historical outcome custody may remain uncertified. No new model is trained and no held-out score is numerically inspected.

### §22 executed outcome

All 256 preselected training rows were available and finite; every other row was discarded before numeric conversion. Summary replicate averaging and simplified fitness agree to floating precision; initial-count averages agree exactly, with minimum average input count 34. Training-label SD is 0.129241; replicate-disagreement RMS is 0.010812. Under the stated independent/equal-variance assumptions, the averaged-label noise SD is 0.005406, or 4.183% of training-label SD. The operational 0.1-SD threshold is 0.012924; this alone does not certify individual beneficial mutations or their uncertainty. These low-distance training statistics are not a held-out uncertainty audit and do not explain the noise-free C3 result.

The [training-only audit archive](../../experiments/controlled-fields/trpb-training-audit.npz), SHA256 `e6eda80d56e930f37e7adc6e6dbbb1358f4c7de9b566e98e37c5acb9b9cf61ff`, preserves the exact selection, selected values, source hashes/importer and frozen specification. Its selection SHA256 is `9f240c4d47fd3b3bb6741700f69af10a407ef4861ff18a3785fa67f1355b1038`. An independent notebook audit recomputes selection/statistics and executes the actual importer row loop with a poisoned nonselected row, verifying that it never touches nonselected outcome fields. No validation/test numeric outcome, activity flag, imputed member or protein model was used. Historical custody, shared-error components and per-timepoint quality remain uncertified; the protein gate stays closed.

## 23. Prospective conservative-candidate bound in the dimension diagnostic

**Registered October 22 before calculation; no neural fitting.** Local Jacobian asymmetry does not measure the global weighted cost of enforcing a gradient field. For the same two-group Gaussian sources, construct one explicit, piecewise differentiable potential and measure its field risk. This supplies a candidate-based **upper bound** on the best conservative risk for that known law, not an exact high-dimensional projection or lower bound.

Let n=D/2, r_j² be each group's squared norm, v_j(g)=g²*variance_j+(1−g)², and b_j(g)=c(g)*(g*variance_j−(1−g))/v_j(g). Use the exact posterior mean ghat=E[g|u]. Define C(0)=0 and C'(g)=n/2*sum_j b'_j(g)*v_j(g), then E_candidate(u)=−sum_j b_j(ghat)*r_j²/2+C(ghat). Its field follows by the chain rule, with d(ghat)/du_i=u_i*Cov(g,−1/v_j|u). Validate this derivative against direct finite differences of the integrated potential at fixed probes, excluding only probes whose ghat lies within 0.001 of the schedule's derivative knot for that derivative check (all risk points remain included). The potential is continuous but may have a derivative jump at ghat=0.8; do not invoke a globally smooth sampling theorem for it.

Evaluate D=2/8/32/128/512, 32,768 fresh native corrupted draws per D from NumPy seed 20261120+D, with 256 nodes per gamma segment and fixed 512-node refinement probes. Use the exact radial marginal sampler r_j²=v_j(g)*chi-square_n with independent group draws conditional on uniform g; rotational invariance makes the field-risk calculation depend only on these radii. Report candidate excess over the Bayes field divided by Bayes field energy; also report the exact population-optimal diagonal-quadratic conservative baseline, whose group coefficients are 3*(E[c*g]*variance_j−E[c*(1−g)])/(variance_j+1). These are fixed formulas, not fitted/tuned networks. Keep the candidate even if poor at every dimension. Monte Carlo risk estimates are not certified full-space integrals. No sampling or protein-advancement claim and no completed gate follows; an upper bound may be informative even when local curl persists.

### §23 executed outcome

The explicit conservative candidate's relative excess estimates are 0.38802/0.35780/0.18766/0.06816/0.01823 at D=2/8/32/128/512; the fixed diagonal-quadratic reference gives 0.05211/0.13409/0.24644/0.32173/0.35127. All direct-potential derivative and quadrature checks pass. The candidate is poor in low dimensions but supplies an estimated 1.823% Bayes-relative upper bound at D=512 (Monte Carlo ratio SE 0.0394 percentage points). This demonstrates why persistent local curl does not itself establish a large conservative restriction cost. It is not an exact projection, a result for the canonical finite-width network, a density or sampling guarantee, or evidence of protein prediction benefit. The source-specific formula uses privileged known Gaussian moments.

## 24. Prospective audit of the protein adapter's linear bottleneck

**Registered October 22 before rank/oracle measurements; no assay labels or fitting.** The original adapter replaces the image backbone with an MLP beginning with a 320→128 affine map. If E(x)=h(Wx+b), then its field lies in row(W), its Hessian has rank at most rank(W), and both E and the field are invariant along ker(W). Thus the adaptation has at least 192 flat embedding directions, even though its canonical head, sign, target and autograd calculations match upstream. This does not prevent useful scalar regression from a lower-dimensional sufficient representation. C3 uses a different 14-input/128-width conditional model and trains only the phenotype coordinate; the proposed primary categorical representation has 80 coordinates. This bottleneck does not explain C3’s negative comparison. It does restrict a full-embedding generative field; low clean-data rank does not remove ambient Gaussian-noise coordinates. For an isotropic source with a nonzero radial Bayes field, rotational invariance gives a population model-family lower bound of (D−rank(W))/D on relative field excess (60% for rank 128 in D=320). Do not transfer that exact percentage to the anisotropic protein library.

Audit all 18 saved primary/low-count pilot states: supervised/combined/EqM-only × seeds 0/1/2. Read only saved model tensors, training membership, feature transforms and cached embeddings; no assay outcomes or stored predictive scores. Verify numerical matrix rank, field membership in row(W), and energy/field invariance under fixed ±1/±10 displacements along one unit null vector. For derivative precision only, use float64 copies and cast the fixed t=0 embedding at the first timestep-MLP linear boundary; keep all canonical source and saved tensors unchanged.

For each existing primary/low-count training library, use 24 fresh corrupted geometry queries with NumPy seed 20261240/20261241, four at each gamma 0.1/0.3/0.5/0.7/0.85/0.95. Compute the known uniform empirical-library Bayes field using the existing `finite_library_field` helper at orders 128 and 256; require relative agreement <1e-5 before interpreting results. Report the fraction of that oracle field energy outside each frozen model's row space. This is a model-specific lower bound on excess on the fixed query set, not a population lower bound for every possible learned W or evidence about function prediction. No layer is widened, no pilot is resumed and no model or archived score is overwritten. Document whether a future full-embedding EqM comparison would need a field-compatible backbone or explicitly disclosed analytic full-rank base, with matched ordinary controls.

### §24 executed outcome and fidelity verdict

Every one of the 18 saved adapters has rank 128 and 192 flat directions. Float64 field membership and null-direction energy/field invariance checks pass; empirical-library quadrature changes are below 1.5e-15. On the fixed queries, oracle field energy outside the learned row space is 56.8–59.4% for primary supervised, 59.3–60.1% for primary combined and 32.8–47.1% for primary EqM-only; low-count states show 45.9–59.4% across objectives. These are frozen-model query-set constraints, not universal protein-distribution percentages or function-prediction errors.

**Fidelity:** the native scalar head/conditioning, field sign, corruption law, target scale, reductions and autograd remain preserved and verified. The intentionally substituted MLP backbone is not function-class equivalent to the image backbone: its compression materially restricts full-embedding fields. This previously unquantified limitation must accompany the pilot interpretation. Existing assay-prediction results and timing records remain valid for their saved restricted adapters; they do not establish full-field capacity or transfer to a different backbone. A future noncompressive/full-rank-base design would require new parity checks, matched controls, timings and fits; old results cannot be relabeled as that design. No canonical source, adapter or pilot state was changed, and the original three-seed pilot remains disabled.

## 25. Prospective full-rank field capacity check

**Registered October 22 before fitting.** Test the concrete backbone limitation without changing the completed biological experiment. Use a known conservative field F(x)=−x and energy W(x)=||x||²/2 in D=320. Inputs are independent epsilon~N(0,I) multiplied by sigma~Uniform(0.05,2), covering a range of radii. This deliberately simple full-rank field isolates capacity/training behavior; it does **not** replace the original multimodal C1/C2 or count as protein/generalization evidence.

Compare scalar/vector/dot with the old width 128 and one fixed overcomplete width 512. The latter removes the linear compression and leaves room beyond LayerNorm's removed latent directions; it also increases capacity/parameter count, so an observed improvement is not a pure causal estimate of rank alone. Do not search intermediate/larger widths. Reuse canonical scalar/conditioning/initialization and the C1 control wiring, with only dimension-aware vector readout shape. Within each width/seed clone every compatible initial tensor and zero every readout. Optimization seeds 0/1/2; same paired source-point streams across methods and widths; CPU FP32/four threads, batch 256, Adam 0.001 defaults, 5,000 updates. Field-coordinate mean squared loss; no brightness, transport objective, analytic field base, clipping, early checkpoint selection, rescue or learning-rate search. Total **18 fits**. Keep all states/traces and finite failures; no retries.

Fixed validation: 4,096 scale-mixture points, NumPy 20261301. Fixed final test: 32,768 points, 20261302, generated only after all final states lock. Log validation every 250 updates but evaluate fixed final states. Report field NMSE, parameter counts, timed fit cost, direct-scalar row-space rank, empirical null-space error floor and energy RMSE after origin gauge, normalized by true energy SD. The width-128 isotropic population floor is at least 60% for the scalar model; compute each frozen model's exact finite-query floor rather than requiring a Monte Carlo estimate to equal 60% exactly. Treat full-width scalar NMSE ≤0.05 in each seed as a descriptive adequacy check, never a protein gate. Also report all vector/dot outcomes.

From 1,024 common standard-Gaussian starts (NumPy 20261303), take 1,000 fixed Euler steps at 0.05 and report final coordinate RMS, invalid coverage and true-energy changes. Nonfinite paths or norm>100*sqrt(D) are failures, with no clipping/substitution. These are extrapolation/stability diagnostics with no best-start/solver choice. The scalar's frozen null component should remain invariant under plain GD; quantify numerical drift. New functional/timing results apply only to this diagnostic, not to the untouched protein pilot.

## 26. Completed labeled-subset replication verdict

All 84 fits completed and all selected predictions had finite coverage. Independent reconstruction checked every source/scaling/data/augmentation stream, every checkpoint choice, all 84 model replays on 512 test contexts, all full 4,096-point saved metrics, fit/validation replay, costs and lock hashes. There were no independent-label analysis flags. Final archive SHA256: `fee5c4e6877bc8ad8ea652d810109e02db81404c904513fa32b0ef490eae0a70`.

Mean normalized MSE across three optimization seeds per new labeled subset:

| Method | Subset 0 MSE | Subset 1 MSE | Subset 2 MSE |
|---|---:|---:|---:|
| mse | 0.024588 | 0.015849 | 0.019865 |
| quadratic | 0.021368 | 0.013502 | 0.018099 |
| potential | 0.019018 | 0.014012 | 0.021002 |
| scalar | 0.024784 | 0.018583 | 0.019101 |
| vector | 0.008360 | 0.007228 | 0.010013 |
| dot | 0.010216 | 0.008321 | 0.009648 |
| scalar_mean | 0.025112 | 0.014435 | 0.019488 |

The primary averaged-scalar versus quadratic/augmented-regression comparison is unfavorable in **all three new subset means**: averaged scalar is 17.52%, 6.91% and 7.67% worse. Native scalar is also worse than that null in each subset mean and every paired optimization seed. These are three independent labeled-subset draws on one fixed synthetic function, not evidence of cross-protein generalization or 84 independent datasets. The original completed failed gates remain unchanged. Averaging's gain over plain MSE was not consistent across these new subsets; beating plain MSE alone would still not identify an advantage over the regression-equivalent null.

All seven routes, including the stronger free/dot exploratory results, are reported. No winner is promoted into biological work. The sum of recorded fit-loop times was 3,980 s; those timers include validation but exclude archive-writing and are not an end-to-end or dedicated-hardware benchmark. Per-fit/validation/inference costs and selected steps are in the notebook/metadata. No new protein model was trained. These results reinforce stopping the direct-scalar phenotype adaptation before protein evaluation; the separate field-capacity diagnostic in §25 addresses the original architecture question rather than rescuing this application.

## 27. Prospective sequence-only FLIP2 overlap audit

**Registered October 22 before row-level sequence access.** Re-fetch the previously identified public TrpB one-to-many gzip only if its SHA256 matches the historical copy `98d05f5506d28f5f7e0661ebfecc2224a5b9d8fe5192e00a50d94202180e35c9`. Parse only the `sequence` column; do not access/convert target, set or validation fields. No complete CSV or outcome column is saved. Record this additional machine payload decompression separately from numeric outcome access.

Reconstruct all 159,129 standard-amino-acid measured primary variants from the pinned VFVS reference/site map and compare exact full sequences, without silently stripping termini or aligning incompatible references. Count intersections for the full measured manifest, selected 256 training rows, reserved 64 validation rows and 2,464 test-ball vertices. Also count FLIP sequences that differ from the primary parent only at these four sites but are outside the measured primary whitelist. Such rows are not certified experimental truth by presence alone; missing status columns prevent a measured/imputed conclusion. Retain exact mismatches and missing overlaps rather than choosing a favorable normalization/source. These are provenance/geometry checks with no fitted transforms, no held-out score analysis and no claim to repair historical custody.

### §27 strict comparison and prespecified representation check

The pinned FLIP2 source has 228,298 unique sequences, all length 389; the primary FASTA is length 397 and ends with the exact eight-residue suffix `LEHHHHHH`. Strict unmodified construct-string intersections are zero for every primary group. This cannot establish assay independence: [FLIP2 describes TrpB as the same Johnston source experiment](https://flip.protein.properties/).

**Before computing a mapped intersection**, register exactly one representation check: remove the exact suffix `LEHHHHHH` from the primary reference/construct strings only, leaving all four site coordinates unchanged (all are before residue 389), then compare full remaining strings. Do not try other alignments/trimming conventions if this fails. Preserve both strict and mapped counts, the raw primary reference and the mapping explicitly. Cache the source's sequence-only column and exact extractor in a compact archive so later notebook replay requires neither network nor another payload decompression. No score/split field is cached or analyzed, and no mapped row is called independently measured merely because it matches a core sequence.

## 28. Prospective native EqM finite-support check with a field-capable backbone

**Registered October 22 before fits or new test generation.** Complement the continuous-population C2 stress test with a finite empirical source in high ambient dimension, matching the qualitative regime of the paper's assumptions. This is not a replacement/relabeling of original C2, a realistic image/protein benchmark, or a way to reopen the failed phenotype adaptation. Require independent verification of the §25 full-width capacity result before launch.

Use D=320 and three prototype locations formed from the original 2-D means (−1.5,−0.5), (1.5,−0.5), (0,1.5), rotated into a fixed random orthonormal 320×2 basis (NumPy 20261401) and multiplied by sqrt(D/2). Cast the fixed support to FP32. Use empirical multiplicities 6/3/1 (ten library entries, three distinct points), so weights remain 0.6/0.3/0.1. This source deliberately has low clean-data rank but 320-dimensional Gaussian corruption. Use the exact canonical uniform hidden gamma, Gaussian noise, c(gamma), velocity-field sign and coordinate/batch means; no truncation or brightness labels.

Use only the verified width-512 scalar/vector/dot control wiring and canonical initialization. Pair all shared tensors and complete clean-index/gamma/noise streams across methods within seeds 0/1/2. Nine native sampled-target fits, 5,000 updates, batch 256, Adam 0.001 defaults, CPU FP32/four threads. No source-oracle training target, new rate, width, auxiliary loss, selected checkpoint, rescue or restart. Log validation every 250 updates and retain fixed final states. Verify fixed-draw native versus explicit losses and all parameter gradients before fitting.

Compute the exact-law finite-library Bayes comparator with the existing `finite_library_field` helper, using ten entries for the weights. Validation: 4,096 native corrupted draws, NumPy 20261402. Require order 128→256 relative field agreement <1e-5 on the fixed first 512 validation points, and verify near-zero field at the three support points using an absolute tolerance. Use order 256 for evaluation. Report irreducible target variance separately. No high-dimensional exact conservative projection is available; raw Bayes-relative field NMSE includes structural and neural error. An NMSE≤0.05 in every seed is a descriptive engineering adequacy criterion per method, not a universal scalar optimum or a new biological gate. Lock all nine states before generating 32,768 final corrupted test draws (20261403).

Use 1,024 common N(0,I) sampler starts (20261405), 1,000 fixed Euler steps at 0.01, for each model and the exact Bayes field. Count nonfinite paths/norm>100*sqrt(D) as failures without clipping/substitution. Report valid fractions, closest-prototype coordinate RMSE, model-versus-oracle endpoint RMSE and nearest-prototype assignment agreement, all three component frequencies and the discrepancy from 0.6/0.3/0.1. Sampling the true source uses 1,024 fresh empirical-library draws (20261406); sliced W1 uses 128 fixed Gaussian directions (20261407). Mode coverage, distributional frequencies and field-risk adequacy are separate results. The oracle's own sampling discrepancy is not a neural fitting defect. Source/support memorization at three prototype locations cannot establish realistic generative generalization. Keep unfavorable outcomes with no further tuning and leave all previous gates unchanged.

### §28 numerical preflight correction

The first launch stopped before any model fit: validation inputs were FP32 while the finite-library support/dot products were FP64. Squared-norm cancellation produced 348 apparent negative conditional variances below −1e-7 (minimum −4.72e-5). An isolated same-input precision diagnostic gave minimum −4.07e-13 with FP64 oracle inputs and zero failures. The caller now casts once at the shared oracle boundary; the existing helper, source support, training FP32 values, objective, rates and nine-fit budget are unchanged. No trained state or completed test result was discarded. Subsequent model-fitting work is limited to this final registered branch; remaining campaign work is analysis, verification and provenance.

### §27 mapped result

After the exact registered terminal-suffix mapping, all 159,129 measured-primary core sequences match the pinned FLIP2 source: 256/256 selected training, 64/64 reserved validation and 2,464/2,464 test-ball vertices. Exactly 159,129 FLIP2 sequences are compatible with that four-site core/reference; none lies outside the measured-primary whitelist. The raw 397-residue construct comparisons remain zero and are preserved. This confirms a representation difference, not an independent assay. It does not compare phenotype values, resolve source-merging/scaling among sub-landscapes, or certify unseen outcomes. The sequence-only cache SHA256 is `0028d520ec01acde2f580ab349b8b0e6fb45a46dd46515690120154981b0bd96`; later notebook replay is offline and its field-poison test confirms sequence-only access.

### §25 independently verified result

All 18 final states, complete test field/energy metrics, shared training streams, model-specific row-space floors and eight complete trajectories per model were independently replayed. The width-512 scalar clears the fixed 5% field-NMSE adequacy check in all three seeds; width 128 does not. Full results, parameter counts, costs and sampler diagnostics are retained in the notebook and `backbone-rank.npz` (SHA256 `70c66c30a2937a59898edd171ec3d21e0e2b1909397b4d2bcd672f5c8a104d3d`). This supports a field-capacity explanation for the bottleneck restriction and demonstrates that the preserved scalar calculus can learn a known 320-dimensional field with an appropriate backbone. It does not attribute all gains solely to rank, establish a general scalar advantage or change the failed phenotype gates. No original protein pilot was resumed.

## 29. Interpretation of the redesigned C2 checks

The objective is to make C2 informative, rather than make its original result pass. Preserve the original continuous-mixture stress test and its negative outcomes. Use the following separate questions for the replacement methodology:

| Question | Relevant evidence | What it cannot establish |
|---|---|---|
| Does the scalar calculus execute the intended method? | Commit-pinned native declarations; identical-input field, loss and all-parameter-gradient checks | Equivalence of the protein MLP and the original image transformer |
| Can the chosen backbone approximate a known full-rank field on the declared input distribution? | Known full-rank conservative field with old and overcomplete widths (§25) | Realistic generative generalization or protein utility |
| Does native sampled-target training recover a finite-source field? | Fixed finite-support source, canonical corruption and independent Bayes comparator (§28) | Zero structural approximation cost, an exact conservative projection, or a universal dimensional threshold |
| Does field iteration recover the source distribution? | Common-start oracle/model trajectories, all component frequencies, distances and invalid coverage | An implication from field NMSE alone; the oracle sampler can itself have a distributional limitation |
| Does the phenotype adaptation add prediction value? | Matched ordinary/quadratic/potential regression and labeled-subset replication (§26) | An advantage established by beating plain MSE while losing to the quadratic null |

The width-512 known-field result supports repairing the backbone for field research. It removes the old linear rank bottleneck, not every function-class limitation: the fixed normalized scalar head remains bounded (§20), so this distribution-specific accuracy result is not exact representation of an unbounded quadratic energy on all of R^320. The rank diagnosis concerns the 320-input protein adapter; original C2 already uses two inputs and width 64, so its failure is not explained by that bottleneck. The new native finite-source control changes source law, ambient dimension and backbone together. Its success is a complementary learnability result, not a causal ablation showing which change would rescue original C2. The repeated phenotype comparison supports stopping the current direct-scalar function-prediction branch. These can both be true. New field diagnostics cannot reopen biological training without an independently justified application hypothesis and a protected-outcome audit. Existing pilot results and timings remain records of their original models; they must not be relabeled as wider-backbone results. Any future changed protein architecture needs fresh equivalence checks, cost measurements and prospectively specified fits/evaluation, after the data gate is actually satisfied.

An additional **post hoc, oracle-only** geometry diagnostic is permitted on the fixed first 512 validation points of §28: evaluate the analytic hidden-gamma posterior Jacobian, its antisymmetric Frobenius norm and posterior gamma spread. Compare quadrature 256→512, independently check the finite-library field, and check directional derivatives within and orthogonal to the span of the point and support. This changes no fit, checkpoint, final test metric or adequacy threshold. Report finite-dimensional nonconservativeness rather than claiming that a finite empirical source makes its hidden-gamma population field exactly conservative.

A fresh October 22 read-only comparison against the existing local `research-repo` Git object verified all 12 snapshot members byte-for-byte at `45b9556b779899b0472628ba0f5a522a195a4081` (project `projects/masked-EqM`), including the upstream test, transport files and license. No checkout, source update or original pilot mutation was needed. The portable adapter additionally verifies the snapshot and per-member hashes on import. An additional local-state readback found HEAD at the same `45b9556` pin and no working-tree changes in `models.py`, `train.py` or `transport/`; this is an October 22 inspection, not a claim about an unqueried remote tip.

Final documentation review also corrected the historical pilot's current toy explanation from target `+z_gamma` to `−z_gamma`: its executed code already minimizes `||F+z_gamma||²`, consistent with `F=−grad(E)` and `E=||z||²/2`. Only the current explanatory Markdown cell changed; code, saved outputs, selected models and historical metadata were preserved. This documentation correction requires no new fit or timing rerun.

The existing canonical-equivalence cell was then executed afresh without modifying its saved record or taking optimizer steps. Nonzero native/adapter energies and fields were bit-exact on identical inputs; supervised, combined and EqM-only loss/parameter-gradient checks passed (largest absolute parameter-gradient discrepancy 7.45e−9). Zero-head initial gradient flow, token-sum reduction, schedule endpoints/knot, field finite differences, `no_grad` graph lifecycle and explicit `inference_mode` rejection also passed. Original protein results, embedding cache, source archive, adapter and canonical snapshot hashes remained unchanged. The native sampler/factory source was also read directly: Gaussian `randn_like` corruption and uniform `rand` on [0,1] are the Linear/Velocity defaults, with zero endpoint epsilon. Supplied paired draws preserve those ideal laws; exact machine-RNG trajectories/support are not claimed.

For interpretation of the final finite-source results, also report exploratory field-NMSE strata at fixed gamma edges 0, 0.05, 0.2, 0.5, 0.8 and 1 using the same final test draws and frozen predictions. This post hoc diagnostic separates the low-gamma region containing sampler starts from later corruption regions; it adds no checkpoint/threshold/optimizer choice. Native-corruption-law average accuracy need not imply accuracy under the complete evolving sampler law.

### Oracle-first continuous-source sanity check

**Registered before this additional calculation; no fitting.** Separate failure to recover a source law from nonconservativeness or neural approximation. For clean X and noise epsilon independently N(0,I), pair gamma with 1−gamma in the native hidden-gamma Bayes field. Derive its radial coefficient and sign using the unchanged truncated c(gamma). Check the paired integral at fixed radii 0/0.25/1/2/4 in D=2 against the existing independent adaptive Gaussian oracle with variance=(1,1), its Jacobian and 256→512 quadrature. At the four nonzero radii, report 1,000 exact-oracle Euler steps of 0.01 with no alternate solver/step selection. Establish any global convergence statement analytically rather than extrapolating those finite trajectories. This continuous-population sanity check adds no neural case or advancement criterion and does not test the EqM paper's finite empirical-source assumptions.

**Analytic derivation and checked calculation.** With v(g)=g²+(1−g)² and p_g the N(0,v(g)I) density, pairing g with 1−g gives F*(u)=a(||u||)u, where

`a(r) = − integral_0.8^1 p_g(u)*(20g−16)*(2g−1)/v(g) dg / integral_0^1 p_g(u) dg`.

The numerator is strictly positive. Its additional factor lies between 0 and 4, and the symmetric posterior has less than half its mass above 0.8, so **−2<a(r)<0** at every finite radius in any dimension. This field is radial and conservative. At step 0.01 every nonzero radius strictly decreases; continuity and strict negativity on compact positive-radius annuli imply convergence to zero. Thus the exact autonomous oracle collapses this continuous N(0,I) source to a point, even without curl, neural error or an unstable integrator. A finite positive number of steps also changes the source's radial distribution. This is not a contradiction of a stationary-point guarantee or the paper's finite empirical-source assumptions, and it is not a theorem about finite machine-RNG support.

Independent D=2 adaptive field/Jacobian, zero-antisymmetry, directional derivative and quadrature/refined-trajectory checks pass. Radii 0.25/1/2/4 become 0.014103/0.050831/0.079013/0.097347 after the fixed 1,000 steps; the origin stays fixed. The global/infinite-time conclusion follows from the analytic bound, not these four paths. This supplies an oracle-first sanity check for the original continuous-source interpretation. A successful field fit, a conservative potential and convergence must still be distinguished from recovery of the data law; the finite-source positive control and all existing gates remain unchanged.

## 30. Post hoc frozen-field sampling diagnosis

The completed-fit sampler readout exposed a useful failure mode: low corrupted-input field NMSE and plausible nearest-component counts can coexist with endpoints far from every source point. Diagnose that observation without changing any fit, primary sampler setting or original verdict.

After the independent §28 replay passes, use all nine frozen states. At each of the three original prototype locations, compute the full field Jacobian, field residual, eigenvalue real-part range, spectral radius of the local Euler derivative `I+0.01*J`, and the Jacobian's antisymmetric norm. Verify directional derivatives on a fixed direction; scalar/dot Jacobians should be symmetric up to numerical precision. These are local query diagnostics; the prototypes need not be exact learned equilibria, and local spectra are not global convergence guarantees.

On the fixed first 64 original sampler starts, halve the step to 0.005 and double the count to 2,000, preserving elapsed flow time 10. Apply the same change to scalar/vector/dot in every seed and to the exact oracle. Preserve norm/nonfinite failure rules and report all case summaries, closest-prototype errors and paired differences from the original saved endpoints. This is a fixed step-refinement diagnostic, not a new selected solver, improved headline result or training branch. It can help distinguish a coarse integrator defect from a field/landscape limitation, but does not certify the continuous-time limit. No protein gate is reopened.

### §28 independently verified finite-support result

All nine fits completed without retries; all final states were locked before test generation. Independent replay passed the weighted three-component oracle, source/data/stream/state hashes, all full 32,768-point field metrics, trained-state native versus explicit losses and every parameter gradient, sampler summaries and eight complete trajectories per state. Archive SHA256: `c8608c4c5ffb65ba8bee44ef565114e87e05de02ca7b388741d543c65dc6e05c`.

| Method | Field NMSE, seeds 0 / 1 / 2 | Closest-prototype coordinate RMSE | Sliced W1 from independent source draws |
|---|---:|---:|---:|
| scalar | 0.01074 / 0.01151 / 0.01259 | 0.07768 / 0.06134 / 0.08095 | 0.12243 / 0.14413 / 0.14226 |
| vector | 0.01945 / 0.02082 / 0.02304 | 0.04356 / 0.05344 / 0.05516 | 0.18357 / 0.18418 / 0.14091 |
| dot | 0.02933 / 0.02216 / 0.02218 | 23.56568 / 21.88812 / 14.70619 | 18.11289 / 18.81974 / 7.61992 |

Every method clears the fixed 5% **field** adequacy check in each seed. The direct scalar reaches 1.07–1.26% field NMSE on this source and produces endpoints near the prototypes. This is a positive native-method learnability control with the field-capable backbone, not a relabeling of the original C2 or evidence for protein prediction. All nine trajectory sets remain finite under the registered norm cutoff; this does not certify satisfactory sampling. The dot models have plausible nearest-component frequencies but endpoints very far from every source point, exposing why field error, component assignments and actual sample distances must remain separate checks. Both scalar and dot constructions are conservative, so their difference cannot be attributed to conservativeness alone.

The exact oracle gives component frequencies 0.59277 / 0.30469 / 0.10254, closest-prototype coordinate RMSE 4.38e−16 and sliced W1 0.10207 against the independent finite source sample. The scalar rare-component frequencies are 0.07617 / 0.13184 / 0.16113, so its proportions are imperfect and not silently normalized to the desired 0.1. The source contains only three distinct prototypes; memorization-scale success cannot establish realistic generative generalization. There is no exact high-dimensional conservative projection or universal scalar-advantage claim. Recorded fit-loop times sum to 2,144.7 s; they include validation and shared-host contention and exclude archive writing, not a dedicated/end-to-end benchmark. The exact reference sampler took 156.8 s.

The validation-only analytic Jacobian diagnostic finds median absolute antisymmetry 3.3076 and median relative antisymmetry 0.02717, with relative 90th percentile 0.10972 and maximum 0.62597 across 512 fixed points. Independent finite-library fields, 256→512 field/Jacobian refinement and 40 directional finite differences passed. Posterior-gamma SD remains an approximate descriptive quantity: its maximum absolute 256→512 disagreement is 5.19e−5. Finite-source/high-dimensional placement therefore does not license an exact zero-curl claim at finite dimension. All prior C2/C3 and biological stop decisions remain unchanged.

### §30 frozen-state diagnosis result

All 27 full prototype Jacobians passed directional finite-difference checks; scalar/dot symmetry checks passed. The local Euler spectral radii range from 0.9001–0.9565 for scalar, 0.9081–0.9480 for vector and 0.9011–1.0210 for dot. Only one dot prototype query has positive-real-part eigenvalues. The other dot prototype Jacobians are locally contracting at the registered step despite poor global sampling. This rules out treating a local curvature check alone as a global trajectory certificate. These prototype queries are not asserted to be exact learned equilibria.

| Frozen model | Closest-prototype coordinate RMSE on the fixed first 64 starts, original / half step |
|---|---:|
| seed0/scalar | 0.130567 / 0.130567 |
| seed0/vector | 0.0451337 / 0.0451336 |
| seed0/dot | 25.8736 / 25.8835 |
| seed1/scalar | 0.0638049 / 0.0638047 |
| seed1/vector | 0.0508564 / 0.0508564 |
| seed1/dot | 23.1208 / 23.2344 |
| seed2/scalar | 0.0534454 / 0.0534452 |
| seed2/vector | 0.0513365 / 0.0513364 |
| seed2/dot | 16.3352 / 16.3562 |

Halving the step at the same elapsed flow time leaves scalar/vector endpoints unchanged to about 6e−7 coordinate RMSE and the oracle to 4.3e−16. It does **not** restore near-source sampling for any dot seed. Dot seed 1 has substantial paired endpoint sensitivity (4.45 coordinate RMSE), which is retained, while both its original and refined samples remain far from the source. Dot states show net learned-energy decreases even while moving to poor source samples; this is not a claim of monotonic energy at every step or proof of the continuous-time limit. The results support a learned-field/landscape limitation rather than a fix obtained solely by this step refinement. Both direct scalar and dot are conservative, so no generic conservativeness explanation follows.

All ten refined trajectory groups remained finite under the existing cutoff; 64-start proportions are subset diagnostics, not replacements for the full 1,024-start frequencies. Original results/weights and sampler settings remain unchanged. This completes the final registered sampling diagnosis without another model fit or biological run.

The exact finite-library sampling field also has a useful invariant: `F(u)=E[b(gamma)*(X−u)|u]` with `4≤b≤20`. At step 0.01, its Euler update is a convex combination of the current point and source points. Its norm therefore cannot exceed the maximum initial/source norm, which the original oracle run explicitly checked. A learned field with small average corrupted-input error need not preserve that invariant in low-density regions visited by its own trajectories. This explains the need for separate path/source-distance diagnostics; it does not add a retrospective pass criterion.

### Frozen dot-energy tail check

**Registered before querying tail coefficients; no fitting.** The half-step and prototype-Jacobian checks do not explain every displaced dot endpoint. For all three frozen finite-source dot models, use every original endpoint direction (all 1,024 per state, without selecting by quality). Derive the fixed-ray limit of E(Rd)/R from the actual two-layer SiLU backbone: its leading hidden state is ReLU(W2 ReLU(W1 d)), and nondegenerate LayerNorm then has a fixed limit. Apply the unchanged learned conditioning and readout. If the leading normalized state is degenerate, report the unresolved indices and stop interpretation instead of substituting another direction.

Report the signed limiting energy slope on every ray, the number strictly negative below −1e−8, and compare E(Rd)/R at fixed R=256/1024/4096/16384 with that analytic limit. Use local FP64 copies and the already established constant-timestep precision cast, preserving all saved weights. Independently check the radial field component at the largest radius against the energy-slope limit. Negative limiting slope establishes an unbounded-below energy along that ray; it does not prove that every actual trajectory escapes or that the tail alone causes each poor sample. Keep every ray/model and any unresolved/numerical disagreement. This diagnostic changes no fit, primary score, sampler or advancement criterion.

**Frozen tail result.** All 3,072 endpoint directions are nondegenerate. Every limiting slope is negative, with substantial margins:

| Frozen dot seed | Negative limiting slopes / rays | Minimum / median / maximum energy slope |
|---|---:|---:|
| 0 | 1,024 / 1,024 | −61.952 / −58.036 / −10.830 |
| 1 | 1,024 / 1,024 | −66.323 / −48.250 / −20.974 |
| 2 | 1,024 / 1,024 | −72.468 / −33.639 / −12.707 |

Native E(Rd)/R approaches the leading-layer limit over the fixed radii: RMS discrepancy drops from 6.03/7.29/7.08 at R=256 to 0.0444/0.0630/0.0566 at R=16,384. Maximum absolute discrepancies at the largest radius are 0.0760/0.1062/0.0982; independent radial-field discrepancies from the predicted outward component are at most 0.00386/0.00760/0.01070. All rays and states were retained. The same check executes from the repository and notebook directories using the established Python/PyTorch runtime.

The analytic fixed-ray limits therefore expose unbounded-below energy directions in each of these three adapted, trained dot controls. They support the learned-landscape interpretation of the displaced samples and show why net energy decrease is not a source-quality certificate. They do not establish that every trajectory diverges or isolate the cause of every bad endpoint. A convergence argument requiring a lower-bounded potential cannot be applied merely because these fields are conservative. No generic claim about every dot architecture, canonical image model or biological predictor follows. The exact finite-source oracle's convex-combination norm bound, the direct head's bounded energy, and these dot tails are distinct properties; the registered metrics and all prior results remain unchanged.

## 31. Fidelity verdict and rerun boundaries

| Requirement | Verdict | Evidence / practical consequence |
|---|---|---|
| Canonical identity | Verified | Existing local Git commit and all 12 archived source members agree exactly; the licensed snapshot is stored in the repository. |
| Field/energy sign, corruption, target scale, reductions, initialization and autograd | Verified for the adapter's retained native components | Fresh nonzero identical-input fields/energies are bit-exact; all three objective losses/parameter gradients and initial gradient flow agree. The adapter deliberately enables local autograd for field evaluation and rejects inference mode. |
| Architecture fidelity | Intentional, material adaptation | The protein one-token MLP is not the image transformer. Its old 320→128 compression imposes a real field restriction; width-512 field controls remove that compression and pass the known-field/native finite-source checks. Constant conditioning and omitted image structure remain disclosed adaptations. |
| Brightness supervision | Intentional objective change | The supervised and 0.1-weight combined losses explicitly add measured labels. The historical EqM-only arm keeps the same 0.1 field-loss coefficient after removing supervision. These are declared pilot-wrapper choices; the underlying native field loss remains unweighted. Native field learning alone does not identify brightness ranking. |
| Revised C2 | Informative controlled evidence | Keep original C2 negative. Separately verify a representable known field, a finite-source native target and sampling behavior. The scalar passes the new field adequacy controls; distributional accuracy is reported separately. |
| Matched prediction value | Advancement gate not cleared | Native and averaged direct-scalar C3 failed their registered comparisons; the three new labeled subsets reinforce the unfavorable comparison with quadratic/augmented regression. Free/dot controls are stronger on this synthetic function; that is a separate exploratory result, not a direct-scalar advantage or a promoted biological method. This is a result for the tested adaptation/budget, not a universal impossibility claim. |
| Protected biological evaluation | Not certified | Current restricted extraction tests do not repair historical outcome access. The sequence-matched FLIP source is not an independent assay. No protein training resumes. |

A caller-level readback confirms the scale boundary: the historical protein loop calls `protein_loss(..., objective)` directly, including its 0.1 coefficient for EqM-only, whereas the new finite-support loop calls unweighted `eqm_loss` directly. Loss/gradient equivalence checks compare the appropriate declared wrapper. The historical benchmark and pilot construct brightness as a one-dimensional batch vector, matching the energy output, so supervision reduces paired per-example errors rather than a broadcast batch-by-batch matrix. Do not claim identical optimization trajectories between weighted and unweighted objectives: even pure-loss rescaling can interact with Adam epsilon, and combined-loss weighting changes the objective itself. Existing pilot numbers apply to their frozen recipe; this clarification changes no code or saved result. A completion-time checksum audit also matches the saved pilot manifest to the current adapter, canonical archive, embedding file, frozen protocol table and exact analysis-code cells `pilot-12`–`pilot-15`; these records do not require a new pilot fit.

The exploratory C3 free/dot gains do not yet isolate an EqM-specific source of prediction value. If their residual H_theta depends only on context, both reduce to `F(u,z)=−kappa*u+H_theta(z)`, with equilibrium prediction `H_theta(z)/kappa`; the same normalized field-loss identity becomes ordinary MSE for that output-scaled regressor in expectation. The current quadratic null covers that point-function space, but equal numerical Adam learning rates are not invariant to head reparameterization. A future positive claim needs a prospectively matched output-scale/state-dependence and inference-cost comparison, rather than promotion of the exploratory winner. This is an interpretation limit, not authorization for another fitting branch in this campaign. The later frozen-model diagnostic (§36) demonstrates material state dependence in the fitted free/dot controls; the conditional context-only identity remains a necessary comparator rather than a description of those measured fields.

**What must be rerun:** a future changed protein backbone/objective needs fresh model equivalence/initial-gradient checks, appropriately matched controls, cost measurements and prospectively frozen fits/evaluation after the data and application gates are satisfied. The new controlled width-512 results cannot be assigned to the old pilot. Its old-width model results and timings remain historical evidence for those exact models; they need no new fitting merely because another architecture was diagnosed. Earlier pre-reconciliation timings were already superseded and preserved in notebook metadata. Source provenance, sequence reconstruction and frozen raw embeddings can remain reusable when their identities are unchanged; any new split still needs its own training-only scaling and protection audit.

The current finite-source distance calibration is postprocessing of stored endpoints and is complete; it requires neither new training nor regenerated samples. Both the registered finite-reference and additional exact-source metrics are reported. No model-dependent protein check or benchmark is silently promoted from the synthetic study. The only fresh pilot edit is the explanatory toy sign correction, which needs no optimizer or timing rerun. The original protein result/cache/source hashes, canonical implementation and all old controlled-result archives remain protected. The appropriate immediate continuation is review of these controlled findings and a new prospective application hypothesis, not another run of the failed protein adaptation.

### Fixed-work CPU/MPS check for the wider frozen field models

**Registered before measurements; no fitting or weight updates.** The historical device timings concern the old width-128 protein wrapper. Check the new width-512 native finite-source scalar/vector/dot models without extrapolating those old timings. After the current replay is terminal, compare CPU and locally available MPS on every frozen state (three seeds × three methods) and three fixed native-law batches of 256, NumPy seeds 20261501/20261502/20261503. Check nonzero identical-input fields, native losses and every trainable parameter gradient, including matching unused gradients. Predeclare FP32 tolerances: field/gradient elementwise atol=3e−5, rtol=0.005; loss atol=1e−5, rtol=0.0002. Retain every discrepancy; an unqualified device is not timed or used for a new fit.

For fixed-work timing, use only seed-0 frozen states and the first batch, preloaded on each device, four CPU intra-operation threads. Warm up twice per case. Use ten seeded random permutations (NumPy 20261504) of method/device cases, five complete native-loss/backward evaluations per timed block. Synchronize MPS before and after each block; exclude numeric-result transfers from the timer. Reset gradients but never construct an optimizer or update a weight. Report all blocks, median and quartiles, observed runtime/thread/load metadata, and exact state preservation. This measures the head's native loss-and-gradient computation under observed shared-machine conditions, not end-to-end training, encoder work, exclusive-hardware throughput or NVIDIA CUDA performance. No result changes an advancement gate or justifies biological training.

**Retained initial backend run and device-only correction.** All 37 cells executed, but only the nine scalar MPS cases passed qualification (largest global gradient relative L2 error 1.59e−6). All 18 vector/dot cases raised `Placeholder storage has not been allocated on MPS device!`. The archived auxiliary `Control.raw` constructs its constant class indices with a CPU-only `torch.zeros`; the canonical scalar adapter already constructs them on the input device. The first run and all CPU timing blocks are preserved in the final code cell's `pre_device_fix_execution` metadata. No failed case is removed.

Before the corrected measurement, change only that allocation in the benchmark's local accelerator-control method to `torch.zeros(..., device=x.device)`, with an AST assertion on the exact original call. CPU references continue using the original declaration. The archived sources, all stored parameters, corruption, loss, tolerances, batch seeds and timing recipe remain unchanged. This fixes a control-portability defect rather than a mathematical Scalar EqM difference. Recheck every field/loss/gradient case under the same qualification rule before timing MPS; no optimizer update or new fit is permitted. The first CPU-only medians (scalar/vector/dot 14.279/11.559/17.438 ms) are historical fixed-work observations, not pooled with the corrected paired-device run.

**Corrected backend outcome and precision follow-up.** The corrected full 37-cell replay completed. All 27 native-loss and parameter-gradient comparisons pass (largest global gradient relative L2 error 3.97e−6; largest absolute gradient difference 6.02e−6). The device-placement runtime errors are gone. Two vector-field cases still fail the original elementwise field tolerance: seed 0 and seed 1 on batch 20261503. Thus only 25/27 complete case qualifications pass; the device-wide rule excludes MPS from timing. CPU-only loss/backward medians in this corrected run are scalar/vector/dot 24.651/19.873/33.303 ms, with broad quartiles and observed shared-host load. These are not end-to-end training timings or evidence of a regression relative to the earlier run.

Before further field queries, restrict a post hoc precision diagnosis to the same nine states and three batches, preserving all 27 cases and the original failures. Report absolute/global-relative field errors, the number and scale of coordinates violating the unchanged criterion, and whether the same case flags reproduce. Match the recorded deterministic FP32 runtime and retain the full source/summary in notebook metadata. Do not reclassify qualification, retime MPS, fit, or alter any result based on a more favorable summary norm.

**Post hoc field-precision result.** The same case flags reproduce. Exactly two of the 2,211,840 compared field coordinates violate the unchanged criterion. The largest global relative field L2 difference across all cases is 1.60e−6 and largest absolute coordinate difference 5.58e−5. The two violating reference/candidate pairs are 0.002393546 / 0.002441297 (allowed absolute difference 4.197e−5) and −0.000664273 / −0.000709938 (allowed 3.332e−5). These quantify small, reproducible FP32 backend discrepancies near zero; the responsible individual kernel operation was not isolated. They do not requalify MPS by a different norm. All 27 losses and all parameter gradients still pass, all weights remain unchanged, and no MPS timing or optimizer update was taken. Exact diagnostic source and all case summaries are preserved in the final code cell's metadata.

**Replay entry point:** use the controlled-results notebook with its adjacent cached artifacts. All 37 code cells executed in a fresh Python 3.12 / PyTorch 2.6 / NumPy 1.26.4 Jupyter kernel from that notebook's directory, with standard inline display. The replay uses cached data, performs no downloads or fits and preserves model/data archives. Delivered legacy outputs remain intact; the final backend cell stores its actual verified output and retained preflight/precision records. CPU is the common qualified backend for this comparison. The studied heads already completed on available CPU; no CUDA/image-model or end-to-end encoder-training performance was measured.

## 32. Oracle-only scale/cardinality stress diagnostic

After the field controls and sampling diagnosis, examine one further target-law question **without training**: does finite support plus high ambient dimension alone prevent attracting equilibria away from every source point? This is a separate exact-law diagnostic, not a change to the positive three-prototype result, original C2 thresholds or biological gates.

Fix D=32/128/320 and two source-coordinate SDs, 0.1 and 1. Use the 2×D equally weighted support points `±sigma*sqrt(D)*e_i`, so the empirical covariance is exactly `sigma²*I`. No support point is the origin. Use only the native uniform gamma, Gaussian corruption and truncated schedule/multiplier. By sign/permutation symmetry the Bayes field is zero at the origin and its Jacobian is a scalar times identity. Compute that scalar both from posterior moments and an integration-by-parts identity; compare Gauss quadrature orders 256/512 and verify tiny signed values using 100-digit quadrature. At D=320, sigma=0.1, independently compare directional finite differences against the existing full-library oracle at fixed steps 1e−4, 3e−5 and 1e−5, in the first coordinate and normalized all-ones directions.

For radius r=sigma*sqrt(D), write `q(gamma)=(1−gamma)^(-D)*exp(−gamma²*r²/[2(1−gamma)²])`, `Z=integral(q)`, and `b=c/(1−gamma)`. The local sampling-field coefficient is `k=−E[b]+(r²/D)*E[b*gamma/(1−gamma)²] = [4/Z−20*P(gamma>0.8)]/D`. Negative k gives a locally attracting equilibrium of the smooth Bayes **vector field**, not a claim that the entire field is conservative or that the original paper's qualified asymptotic assumptions are refuted. Source cardinality grows with dimension, and the smaller scale is deliberately different from unit-variance protein preprocessing. Report both fixed scales and all dimensions; no source/scale search, fitted model, new solver or optimistic pass criterion is introduced.

### §32 oracle-only result

| Dimension | Source count | Coordinate SD | Origin sampling-field Jacobian coefficient | Locally attracting? |
|---|---:|---:|---:|---|
| 32 | 64 | 0.1 | -0.6249988 | True |
| 32 | 64 | 1 | 7.877891e-05 | False |
| 128 | 256 | 0.1 | -0.15625 | True |
| 128 | 256 | 1 | 3.174598e-17 | False |
| 320 | 640 | 0.1 | -0.0625 | True |
| 320 | 640 | 1 | 1.268895e-41 | False |

The lower-scale source has a genuine non-data attracting equilibrium in its smooth native Bayes vector field. The negative scalar Jacobian implies local asymptotic attraction, while every source point is a positive distance from the origin. This establishes a local target-law fact, not the measure of its basin under Gaussian sampler starts, an exactly conservative field or failure of a trained scalar model. The unit-scale controls are weakly repelling, with curvature becoming extremely small; ordinary FP64 subtraction of the posterior moments cannot reliably determine the smallest signed coefficients.

The posterior-moment and integration-by-parts expressions agree to at least 38 digits at 100-digit working precision. Gauss orders 256/512 agree, and the full 640-point library oracle at D=320, sigma=0.1 independently reproduces the negative directional derivative. Its first-coordinate relative discrepancy decreases from 0.01708 to 0.001537 to 0.0001708 over the three fixed difference steps; the all-ones-direction discrepancy reaches 1.06e−6. No parameter/seed search or fitting was used. This gives a reason to retain scale/cardinality and non-data-attractor diagnostics in a future controlled suite, rather than generalize the successful three-prototype case into a universal finite-dimensional guarantee. It does not reverse any previous gate or certify a protein application.

## 33. Bounded-range check of the neighborhood identification certificate

The §18 certificate deliberately used large synthetic perturbations and was never an estimate of actual TrpB effects. Check that its information gap is not an artifact of allowing unbounded synthetic function values. Keep the same genotype geometry and the same 288 fourth-order spike vertices. Define a synthetic base on all possible genotypes by `0.25 + 0.25*additive(g)/[19*(1+2+3+4)]`, which lies in [0.25,0.5]. In the alternative world set only the prespecified spike vertices to 1. Both worlds therefore satisfy a [0,1] range constraint and agree on every available fit/validation/center label. Recompute the same 90th-percentile neighbor-improvement endpoint; all unchanged center terms cancel in the separation. This uses no real phenotype values or fitting and does not claim realistic higher-order biology. A bound on outcome range alone is different from assumptions about the amount/order of epistasis.

### §33 bounded-range result

Both constructed worlds stay within [0,1] and preserve every given synthetic fit/validation/center label. The 32 endpoint separations are 0.53684 / 0.58586 / 0.65592 (minimum / median / maximum), with minimum two-world worst-case error bound 0.26842 in synthetic range units. The information gap therefore survives an outcome-range constraint; it does not depend on the earlier 20-SD perturbation. It remains a deliberately unrestricted high-order construction, not a measured effect size, typical-case difficulty, or a limitation specific to EqM. A protein experiment still needs an explicit generalization hypothesis and independently measured endpoint evaluation.

## 34. Post hoc exact-source-law distance calibration

The registered finite-source distance uses a common independent 1,024-point empirical source reference. Its component frequencies are 0.64746 / 0.25293 / 0.09961, while the known source law is 0.6 / 0.3 / 0.1. This fixed reference was not selected after training, but its sampling variation can affect close comparisons. Because the source has only three known points, add a direct comparison against their exact probability weights.

Use every original frozen endpoint and the same 128 recorded directions. Recompute the registered empirical-reference W1, then compute W1 against the weighted three-point source along each direction and average. The target law is exact; the generated sample and finite set of directions remain empirical. Report both metrics for the oracle and all nine models without changing a checkpoint, sampler, source draw or gate. Independently validate the weighted-atom distance using the three-point CDF formula, and verify the triangle bound using the coupling to each endpoint's nearest prototype. Retain any reversal in method ordering. This calibrates an existing metric and does not create a new fitting branch or retrospective advancement criterion.

### §34 exact-source calibration result

| Frozen model | Registered reference W1 | Exact-source-weight W1 | Assigned-atom W1 |
|---|---:|---:|---:|
| Oracle | 0.102072 | 0.012253 | 0.012253 |
| seed0/scalar | 0.122428 | 0.069231 | 0.032531 |
| seed1/scalar | 0.144126 | 0.093503 | 0.046908 |
| seed2/scalar | 0.142259 | 0.132848 | 0.090666 |
| seed0/vector | 0.183567 | 0.097345 | 0.061443 |
| seed1/vector | 0.184176 | 0.096938 | 0.054729 |
| seed2/vector | 0.140913 | 0.113522 | 0.070473 |
| seed0/dot | 18.112894 | 18.089638 | 0.032681 |
| seed1/dot | 18.819737 | 18.796118 | 0.021001 |
| seed2/dot | 7.619920 | 7.590889 | 0.013247 |

The oracle reference score drops from 0.10207 to 0.01225 against the known law, showing the substantial nuisance contribution from the independent reference sample. Apparent neural-method gaps can also narrow: scalar/vector seed 1 are 0.14413/0.18418 against the finite reference but 0.09350/0.09694 against the exact source law. Their paired ordering does not reverse here, but its apparent margin changes markedly. Scalar is lower in seeds 0/1 and vector in seed 2 under both metrics; this single source does not establish a general method ranking.

Dot remains poor under either metric despite small assigned-atom discrepancies, so plausible component counts alone still fail to detect its displaced samples. The original registered metrics, source draws and gate flags are unchanged. Future controlled finite-source tests should use known target probabilities directly when available, with an empirical-reference comparison reported as a separate sampling-noise diagnostic. The fixed-direction angular average and generated finite sample still have approximation/Monte Carlo uncertainty. All CDF and coupling checks passed.

## 35. Prospective input-count-only coverage audit of the frozen TrpB geometry

**Registered before this additional numeric access.** The previous numerical assay audit remains restricted to its 256 preselected training rows. Close a separate technical-covariate gap using only the measured summary's `InputCount_1`, `InputCount_2` and `avg_InputCount` columns: initial sequencing counts, not growth/fitness outcomes. The permitted genotype set is the already frozen union of the 2,243 training-pool genotypes, 64 validation genotypes and 2,464 test-ball vertices. Do not change that set, test centers, ball membership or the current study’s models/gates after seeing counts.

Verify the same summary-member CRC/size and both raw/compressed SHA256 values pinned in the training audit. Do not access or numerically convert fitness, growth-rate or post-selection-count values; do not access activity flags or an imputed member. Nonselected rows are discarded before any numeric conversion; selected rows expose only the three declared input-count fields and genotype identity. Record this as an additional whole-payload machine decompression with a strict covariate allowlist, not as zero payload access or as protected-outcome access.

Report missing/nonfinite/negative counts, replicate averaging, distributions by fixed role (training, validation, test centers, test neighbors) and per-ball minima. Report count tiers 1/10/30/100 descriptively without selecting a cutoff, discarding rows or replacing neighborhoods. Keep all failures. Initial counts alone cannot certify post-selection censoring, replicate fitness uncertainty or historical outcome custody. Cache only genotype IDs, roles, input counts and the exact extractor/provenance; the notebook must later replay from that outcome-free cache without another download. Independently execute the extractor against poisoned rows that reject every field outside genotype and initial counts. No protein fitting or outcome-based evaluation is authorized by this audit.

### §35 input-count coverage result

All 4,771 frozen genotypes are present; all initial-count fields are finite and positive, and published averages equal the two replicate counts exactly. No fitness/growth value was numerically converted or analyzed, and no activity flag or imputed member was accessed. The importer still parsed the full CSV as strings in memory, as declared. All 14,313 numeric conversions were initial-count covariates. The fixed geometry and every original model/result archive remain unchanged.

| Frozen role | Genotypes | Average initial count, min / median | Both initial replicates ≥30 | Both initial replicates ≥100 |
|---|---:|---:|---:|---:|
| fit_pool | 2,243 | 14 / 273 | 2,216 | 1,911 |
| validation | 64 | 18 / 171.75 | 61 | 43 |
| test_center | 32 | 15.5 / 209.5 | 30 | 23 |
| test_neighbor | 2,432 | 10 / 201 | 2,324 | 1,717 |

Of the 32 fixed 77-vertex balls, all vertices have both initial replicates at least 1 / 10 / 30 / 100 in **32 / 29 / 15 / 4** balls, respectively. Per-ball minimum replicate count ranges from 1 to 245. These are descriptive count tiers, not a newly selected quality threshold. All 32 balls are retained. Structural completeness therefore does not mean uniformly deep initial coverage, and the 256-row training noise audit cannot certify every low-depth neighborhood outcome. No held-out fitness uncertainty, post-selection censoring or historical access history was certified.

The outcome-free cache is `trpb-input-coverage.npz`, SHA256 `590aa41a143d89ae62b3e046bed9e5c237eb75041d4e08ddcf87bea44fcc95c1`. Offline notebook replay independently reconstructs roles/selection, checks source hashes and input averages, recomputes every group/ball summary, and executes the actual extraction and transport functions on forbidden-field and bounded-stream fixtures. No network is used on replay.

The first maximum-size guard rejected the range request as oversized before a CSV payload was read; the exact server/header interaction was not established. A second standard-library attempt failed certificate-chain verification before payload access. The final reader retains curl TLS verification, caps its stdout read to the requested range plus one byte and kills an oversized response; short, oversized and failed-request fixtures pass. The pinned ZIP member reader and both source hashes are retained. These transport fixes changed neither the genotype/column whitelist nor any recorded count, and discarded no completed data audit or trained model. The protein gate remains closed.

### Historical custody follow-up — October 22

A read-only review of pre-October-22 tool-call inputs found that the earlier session scanner recognized `function_call` records but omitted `custom_tool_call` records. The corrected scan found October 17 commands attempting to print the first FLIP2 TrpB row's non-sequence metadata. Before inspecting any further data, restrict this follow-up to whether those commands succeeded, the names of fields printed, whether the target was a numeric token (presence only), and the identity of that previously displayed row. Do not display or numerically convert phenotype values. If needed, read only the first cached CSV sequence and compare its identity with the pinned sequence/geometry caches and frozen roles. Do not change splits, remove a row or infer custody for other sessions from absence of a match. A successful command is evidence of historical exposure; a failed or unmatched command is not proof of an untouched holdout. No fitting or protected-outcome scoring is authorized.

**Verified historical finding.** In the October 17 literature/dataset session (`01a14b19-ec02-7f20-9cf7-6904a0e1cb8d`), the correct `one_to_many.csv.gz` command launched at 18:54:53.866 UTC and its successful poll output at 18:55:12.774 UTC reported 228,298 rows and printed the first row's `set`, `target` and `validation` fields. A syntax-only check confirms the displayed target was a numeric token; its value was neither reprinted nor numerically converted in this audit. The earlier wrong-path attempt failed gzip decoding and is not counted as an outcome display. Thus at least one historical TrpB phenotype display is established, rather than merely an unverified possibility.

The successful command omitted the sequence, the old CSV cache is no longer present, and the durable sequence-only cache is sorted. The displayed row's identity within the current frozen geometry is therefore not established. This does not prove a particular validation/test genotype was exposed or that the whole dataset is unusable; it also cannot certify that the proposed holdout was untouched. The targeted scan covers the two previously identified October 17 sessions and pre-October-22 inputs of this project session, including both tool-record formats; it is not a complete human/other-agent custody history. No phenotype value, split, genotype selection, trained model or gate was changed. No additional assay payload was downloaded for this follow-up. The restricted October 22 training/count audits retain their declared access scope.

## 36. Post hoc frozen C3 state-dependence diagnostic

The free/dot controls' stronger synthetic prediction does not by itself distinguish iterative state dependence from an output-scaled ordinary regressor (§31). Diagnose that limit on the already scored C3 replication states, with no fit, tuning or new dataset. For every saved method/seed/subset/task, use the same full test contexts and frozen checkpoint. Compare its registered prediction with the context-only proxy `F(0,z)/kappa`; for ordinary/quadratic regression this is exactly `f(z)`. For a field of the form `−kappa*u+H(z)` this proxy is its equilibrium. Reproduce the registered predictions first and retain every case.

Report the prediction/proxy discrepancy and each one's normalized test MSE, including independent-label controls. Evaluate the residual `F(u,z)+kappa*u` at the fixed probes u=−1,0,1 on the first 128 contexts and report its RMS variation relative to its u=0 value. These finite probes can demonstrate state dependence but cannot certify state independence elsewhere. They and the proxy are descriptive queries of an already trained model, not a new selected prediction method or an estimate of performance for a separately trained matched regressor. Any useful nonlinear state dependence still needs a prospective optimization/output-scale/inference-cost comparison. All existing gates, test predictions and archived weights remain unchanged; no protein training is authorized.

### §36 frozen-state result

All 84 full registered test predictions replayed successfully, including independent-label controls. Ordinary/quadratic predictors reproduce their context-only proxies exactly, and the independent affine-field fixture agrees with its analytic equilibrium. Every structured free/dot model has a worse proxy score than its registered iterative prediction (9/9 each); the same is true for native and averaged direct scalar (9/9 each), and for potential regression in 8/9 cases. No unfavorable case was removed.

| Method | Registered normalized MSE, subset 0 / 1 / 2 | Frozen context-only proxy normalized MSE, subset 0 / 1 / 2 |
|---|---:|---:|
| quadratic | 0.021368 / 0.013502 / 0.018099 | 0.021368 / 0.013502 / 0.018099 |
| scalar | 0.024784 / 0.018583 / 0.019101 | 0.037605 / 0.032016 / 0.041020 |
| scalar_mean | 0.025112 / 0.014435 / 0.019488 | 0.036474 / 0.030795 / 0.045789 |
| vector | 0.008360 / 0.007228 / 0.010013 | 0.031094 / 0.027449 / 0.046859 |
| dot | 0.010216 / 0.008321 / 0.009648 | 0.029953 / 0.028606 / 0.039853 |

Median residual probe variation divided by the u=0 residual RMS is 0.451 for vector and 0.446 for dot; their median prediction/proxy discrepancies are 0.166 and 0.165 training-label SD, respectively. The finite probes therefore demonstrate material state dependence in these fitted controls. Their measured behavior cannot simply be described as a context-only affine field. This does not compare a separately trained proxy, identify the cause of the gain, isolate conservative geometry (all phenotype fields are one dimensional), or repair optimization/output-scale matching. A fixed trained model can rely on iteration even when a different feedforward regressor could learn its final prediction. The direct-scalar-versus-quadratic negative result and biological stop remain unchanged. All methods, tasks and individual cases are retained in the notebook; this is a post hoc diagnostic, not a promoted new prediction method.

## 37. Prospective S1: objective versus landscape on 4×4 Sudoku

Frozen 2026-11-17, before the blinded tuning outcomes were opened and before any full-scale pair evaluation. Code: `experiments/sudoku/s1.py`; companion description: `experiments/sudoku/README.md`. This is a nonbiological, fully specified combinatorial test. It is not evidence about protein landscapes, and it authorizes no protein training.

**Question.** A Scalar EqM energy is trained on a per-board objective. Does the landscape it induces recover a pairwise relation that is absent from the loss: similarity of completion sets? It must do so beyond what (i) input-space edit distance and (ii) the per-board objective already explain.

**Definitions.**
- **Completion set.** 𝒢 is the set of 288 4×4 grids. S(b) = {g ∈ 𝒢 : g agrees with every clue of b}. It is computed exactly as a 288-bit set.
- **Completion complex.** The consistent boards form the down-closed complex 𝒦 (15,802,049 boards). Its cover moves are adding or erasing one clue.
- **Objective.** u(b) = log(288/|S(b)|). The supervised target is E\* = log|S|/sd_u, an increasing affine map of −u that is nonnegative for `l2`.
- **Ground truth.** d_C = 1 − Jaccard(S(b), S(b′)).
- **Edit distance.** h = |b △ b′| over assignment sets.
- **Landscape distance.** d_β is the Dijkstra shortest path in the subgraph of 𝒦 that uses only assignments from b ∪ b′. Edge cost is exp(β(Ê_u + Ê_v)/2), where Ê is standardized over all subgraph boards. The primary value is β = 1; the sensitivity values are {0.5, 2, 4}.
- **Asserted and derived properties of d_β.** d_0 = h (asserted for 50 pairs). d_β is invariant to E → aE + c (a > 0). As β → ∞, (1/β) log d_β converges to the minimax barrier. d_β is a symmetric premetric, not a metric; every endpoint is rank-based.

**Fits.** Each seed (0, 1, 2) has 14 fits, paired within the seed (identical batches, γ and noise; shared tensors cloned from one seeded reference, asserted):

| Mode | Fits |
|---|---|
| `direct` (scalar head) | supervised, combined (+0.1·EqM), eqm_only, shuffled-label |
| `l2` (½‖G‖²) | the same four |
| `dot` (−x·G) | the same four |
| `none` (base EqM, free field) | eqm_only |
| `none` (label-aware) | `y` = one of 8 quantile bins of u through the canonical `LabelEmbedder`, trained with 0.1·EqM loss |

The exact oracle energy E = −u is also evaluated.

Landscapes for `none`:
- Edge work W_e = −∫₀¹F·Δx dt, by 3-point Gauss–Legendre on the global union graph, which contains the empty board and is connected.
- φ = argmin‖Dφ − W‖ (HodgeRank).
- The label-aware arm uses F(·|most-solved bin).

Disclosed departures from canonical EqM:
- **`l2` readout:** it keeps canonical xavier init, because with a zero readout ∇_θ ½‖G‖² ≡ 0.
- **Backbone and conditioning:** an MLP single-token backbone, as in the protein adapter.

**Blinded tuning (`--tune`, seed 0).**
- **Data:** an 80/20 train/validation split of the training boards (k ∈ [6, 10]). The evaluation pairs are never constructed in this mode.
- **Grid:** steps {5k, 20k} × lr {1e-3, 3e-4} × width {128, 256}.
- **Tuned objective per mode:** `direct`, `l2` and `dot` are tuned on supervised fits by validation Spearman(−E, u). Label-aware `none` is tuned by validation Spearman(predicted bin, u), where the predicted bin is argmin_y‖F(x|y)‖ (the class under which the board is closest to equilibrium).
- **Selection:** the highest validation ρ. Ties go to fewer steps, then smaller width, then larger lr. A constant predictor ranks last.
- **Application:** the selected configuration applies to every objective and seed of that mode. Unlabeled `none` uses the label-aware `none` configuration.
- **No rescue:** there is no further tuning. A mode that fails is recorded as failed.

**Endpoints.**
- **Pairs.** 200 held-out ID anchors (k ∈ [6, 10]) and 200 shift anchors (k ∈ [3, 5]). Each anchor gets 10 partners from 1–6 random consistent edits.
- **Primary endpoint.** The h-stratified (strata ≥ 20 pairs, weighted by pair count) partial Spearman ρ(d₁, d_C | |Δu|), with a 95% anchor-cluster bootstrap CI (1,000 reps). Within a stratum, edit distance is constant and label difference is partialled out, so both baselines score ≈ 0 by construction.
- **Secondary endpoints:**
  - unpartialled stratified ρ
  - β sensitivity
  - landscape-energy Spearman with u on the anchors
  - the non-conservative fraction ‖W − Dφ‖/‖W‖ for every fit
  - sign-flipped eqm_only landscapes (registered here, so not a post hoc reversal)

**Criteria.**
- **S1-V (instrument validity).** The oracle's ID partial ρ has a CI lower bound > 0. If this fails, stop: no landscape claim is interpretable.
- **S1-G (fit gate).** For each supervised, combined and conditional fit: validation ρ ≥ 0.9, or ≥ 0.9 × the binning ceiling for the conditional arm. Fits that fail are reported but excluded from S1-D.
- **S1-N (null).** Every shuffled-label fit has a partial-ρ CI containing 0. If one does not, report it and treat S1-D as unsupported.
- **S1-D (decoupling, the thesis claim).** S1-D is supported among gated fits if either of these holds:
  - **(a)** Two mode×objective groups have seed-mean validation ρ within 0.02 of each other, but their seed-mean ID partial ρ differ by more than the sum of their seed ranges (max − min).
  - **(b)** For a gated group, the fraction of oracle partial ρ recovered falls by > 0.2 from ID to shift, while its anchor objective ρ falls by < 0.05.
  
  Otherwise, report the gated fits' fraction of oracle partial ρ as a descriptive result without a decoupling claim.
- **Secondary readings (no gate).** Two comparisons are descriptive only:
  - flipped versus unflipped eqm_only partial ρ
  - `none` non-conservative fraction versus the energy-mode quadrature floor

**Pilot disclosure.** Smoke runs on a 30-anchor pair set (one seed, 300–5,000 steps) were inspected during development. Four design choices were made after seeing them:
- the label-partialled primary endpoint
- the `l2` initialization
- Gauss–Legendre quadrature
- the nonnegative supervised target

No full-scale pair outcome has been computed. No configuration is selected on pair outcomes. No refit or retuning is authorized after the full run.

### §37 executed tuning outcome

The blinded grid completed in 1,323 s (32 fits, seed 0; `experiments/sudoku/s1-tuning.json`, `s1-tuning.log`). Quantile ties left **3 solvedness classes** for the conditional arm, with a binning ceiling of 1.000. **No mode passed S1-G:**

| Mode | Selected configuration (steps, lr, width) | Best validation ρ | Threshold |
|---|---|---:|---:|
| `direct` | 5,000, 3e-4, 256 | 0.521 | 0.90 |
| `l2` | 20,000, 1e-3, 256 | 0.552 | 0.90 |
| `dot` | 20,000, 1e-3, 256 | 0.552 | 0.90 |
| `none`, conditional | 20,000, 3e-4, 256 | 0.317 | 0.90 |

Three of the eight conditional configurations produced a constant bin predictor (ρ undefined); these ranked last as registered. Pilot training-set ρ was about 0.75 at 5,000 steps, and 20,000 steps did not raise validation ρ. So the limitation is generalization to unseen boards, not optimization. As registered, there is no rescue. The full run proceeds with the selected configurations. Every supervised, combined and conditional fit is expected to fail S1-G, which makes S1-D unevaluable in this run. S1-V, S1-N and the descriptive landscape results remain reportable. A design that passes the gate would need a new prospective section, for example more training boards (boards are free to generate) or a permutation-equivariant backbone. It must not be presented as a rescue of S1.

### §37 executed outcome

The full run completed: 42 fits, 3,939 pairs (union graph of 471,216 boards and 2,728,997 edges), about 2.2 h on CPU. Outputs are in `experiments/sudoku/`: `s1-results.npz`, `s1-run.log`, `s1-summary.csv` and `s1-figure.png`, all produced by `analyze.py` from saved evidence only.

**S1-V: PASS.** Oracle partial ρ at β = 1 is 0.550 [0.491, 0.608] on ID and 0.346 [0.285, 0.397] on shift. It is stable across β ∈ {0.5, 1, 2, 4} (ID 0.516–0.550). The label-difference baseline scores 0.000 / 0.006, as constructed. The instrument detects completion-set structure beyond edit distance and per-board solvedness.

**S1-G: FAIL for every gated fit**, as the tuning outcome predicted. Validation ρ is 0.46–0.55 for the energy modes and 0.32–0.36 for conditional `none`.

**S1-N: FAIL.** Shuffled-label fits score small positive partial ρ of +0.04 to +0.09 on ID; 7 of 9 CIs exclude 0. On shift, `l2` scores +0.07 to +0.11 (3 of 3 exclude 0), and one `direct` fit excludes 0 at the boundary. The shuffled fits' anchor solvedness ρ is ≈ 0, so the residual signal does not come from ranking the endpoints. A post hoc reading, not tested: the architecture's prior on intermediate boards has a small aligned component. Per the registered rule, S1-D is unsupported. It was already unevaluable under S1-G.

**S1-D: not evaluable.** No gated groups exist.

**Registered secondary readings (descriptive):**
- **Sign-flipped eqm_only landscapes are positive in every mode.** Seed-mean ID / shift:

  | Mode | Flipped | Unflipped |
  |---|---|---|
  | `direct` | +0.34 / +0.35 | −0.29 / −0.21 |
  | `l2` | +0.25 / +0.23 | −0.17 / −0.12 |
  | `dot` | +0.32 / +0.21 | −0.24 / −0.07 |
  | `none` | +0.33 / **+0.47** | −0.30 / −0.33 |

  The unlabeled EqM energy encodes completion structure with a density orientation, opposite to solvedness. Flipped `none` exceeds the oracle on shift.
- **Label-aware `none` keeps the unlabeled orientation.** With the field conditioned on the most-solved bin, the potential still anti-ranks the anchors (Spearman with u ≈ −0.57 on ID). Its landscape (−0.30 / −0.33) matches unlabeled `none`. The class channel did not reorient the potential.
- **Curl check:** the non-conservative fraction is 9.1–10.5% for `none` (both arms) against 0.00–2.7% for the energy modes. The latter is pure quadrature error, so `none`'s field has a material non-gradient component.

**Post hoc descriptive observation (not a registered test).** Seed means on the shift split:

| Group | Validation ρ | Anchor solvedness ρ (shift) | Partial ρ (shift) |
|---|---:|---:|---:|
| `direct` supervised | 0.525 | 0.22 | 0.07 |
| `l2` supervised | 0.542 | 0.70 | 0.34 |
| `dot` supervised | 0.549 | 0.66 | 0.32 |

At nearly equal validation ρ, `direct`'s landscape collapses on shift while `l2`'s and `dot`'s match the oracle. But `direct`'s own per-board objective on the shift anchors collapses with it. Across all groups, landscape quality tracks the energy's per-board quality on the evaluated region. This pattern is **coupling, not decoupling**, at sub-gate performance. It leaves the thesis claim untested; it does not refute it.

**Consequences.**
- S1 establishes the instrument and the two registered secondary findings, not the decoupling claim.
- A follow-up must be a new prospective section. It needs:
  - gated models (more boards, or a symmetry-respecting backbone)
  - a null that is valid under the S1-N result, for example a clue-count-matched random-energy control
  - S1-D(a)/(b) plus a mechanism test on path-intermediate boards
- S1 itself has no rescue or refit.

### §37 post hoc erratum: S1-G was unattainable for continuous (untied) predictions

A dev-only diagnostic (no S1 code, evidence or pair set touched) trained each model to overfit 1,000 S1-distribution boards on the S1 supervised target. Every model reached near-zero training MSE (0.0000–0.0040 against target variance 1.0): the plain MLP, `direct` at width 128 and 512, `dot` and `l2`. Yet training Spearman ρ was 0.752 for all of them.

**Tie assumption.** On S1's exact validation split (n = 3,996), u takes 6 distinct values and 75.7% of boards share u = log 288.
- A predictor that reproduces the label ties exactly, including one that rounds to the label grid, has ρ = 1.
- A monotone predictor with **untied** outputs, which is what continuous energies produce, has at most **ρ = 0.748** on this split. It is not a universal ceiling for the objective.

As specified, S1-G was computed on raw continuous energies, so no untied predictor could pass it. Its failure is therefore uninformative about learnability.

The diagnostic shows capacity to fit a 1,000-board sample. It does not establish that the S1 fits reached the same training accuracy, because their training MSE was not recorded. The pilot's training ρ ≈ 0.75 is consistent with a near-exact fit, but it does not demonstrate one. The selected S1 fits reach 0.70–0.74 of the untied ceiling on validation.

Not changed by this erratum:
- S1-V, S1-N and all landscape numbers.
- S1-D, which stays unevaluated. A ceiling-normalized gate would be a post hoc redefinition, and the fit states were not saved.

Successors must declare the gate on a value metric (R² or standardized MSE), or on Spearman with an explicit tie convention and its ceiling.

## 38. Prospective S1b: free landscape baseline and objective–landscape dose–response (frozen 2026-11-18, before any S1b result)

**Status: exploratory follow-up to §37.** It reuses S1's 3,939 evaluation pairs, so it is not a fresh test. Code is `experiments/sudoku/s1b.py`. It reads `s1-results.npz` and writes only `s1b-results.json`, `s1b.log` and `s1b-figure.png`. S1 code and evidence are unchanged.

**Why.** S1-N failed: label-free fits still scored partial ρ > 0. Before landscape quality can be credited to the objective, the signal an energy gets without objective information must be measured on the same pairs. That is step 1. Step 2 then replaces the unattainable single gate with a dose–response over models whose fit spans a wide range.

**Fixed instrument (as §37).**
- β = 1 only.
- The landscape score L_s(E) is the h-stratified partial Spearman ρ(d_β, d_C | label difference) on split s ∈ {ID, shift}.
- Uncertainty uses a 95% anchor-cluster bootstrap with 1,000 replicates. The replicates are shared across energies, so differences are paired.
- Reproducibility check: recomputing the oracle and an S1 shuffled fit from the stored distances must reproduce §37's values to 1e-9.

**Step 1: controls with no objective information.**
- **C-count:** E = −k, where k is the clue count (oriented like the oracle), and E = +k.
- **C-init (untrained networks):**
  - Kinds `direct`, `dot`, `l2` and the plain `mlp`, at widths 128 and 512, seeds 0–4.
  - `none` at width 128, seeds 0–2, scored by its Hodge potential.
  - Canonical init zeroes the `direct`/`dot`/`none` readouts, which gives a constant energy and a degenerate landscape. So every C-init network takes a xavier-uniform readout weight, as `l2` already did in S1. The adaLN modulation stays zero.
- **C-shuffled:** the nine stored S1 shuffled-label fits.
- **Free baseline:** FB_s = median of L_s over C-init. The null band is its 2.5–97.5 percentile range.
- **Reported:** every control's L_s with its CI, and whether C-shuffled and C-count lie inside the band.

**Step 2: dose–response.**
- **Training data:** S1's sampler over k ∈ [4, 10], the R2 range from the dev diagnostic. Every evaluation-pair board (anchor or partner) is excluded exactly. Symmetry orbits cannot be excluded, because the pair boards hit 93/97 orbits at k = 4 and 228/241 at k = 5. The overlap is disclosed.
- **Fits:**
  - Sizes 4k, 16k and 64k (nested), kinds `mlp`, `direct` and `dot`, widths 128 and 512, seed 0.
  - Supervised target as in S1, Adam lr 1e-3, batch 256, 10k steps.
  - Checkpoints at steps 1k, 3k and 10k.
  - Seed 1 is repeated for all 64k configurations (seed-variability reference).
  - Shuffled-label 64k width-512 fits are included as within-study nulls.
- **Objective score X_s:** R² of û = log 288 − E·sd_train against u on the distinct pair boards of split s. Secondary: rounded and untied Spearman.
- **Landscape score:** Y_s = L_s − FB_s.
- **D-1 (dose):** Spearman(X_s, Y_s) across the final checkpoints of the non-shuffled fits. All checkpoints are shown, but checkpoints of one run are not independent.
- **D-2 (equal objective, different landscape):** take every pair of non-shuffled trained energies with |X_s − X′_s| ≤ 0.02. The paired-bootstrap z-test on ΔY is Holm-corrected at 0.05 over all such pairs on both splits. D-2 is supported only if a corrected-significant pair also has |ΔY| greater than the largest seed-0 versus seed-1 |ΔY| among the 64k configurations.

**Interpretation, fixed in advance.**
- If C-shuffled lies inside the C-init band, the S1-N failure is the architecture's prior, not leakage of label information.
- If C-count reaches the band or above, part of L measures clue structure. A claim must then be stated relative to it.
- If D-1 is strongly positive and D-2 is unsupported, the landscape is coupled to the objective in this regime, which is the §37 post hoc reading.
- If D-2 is supported, the objective can be matched while the landscape is not.
- None of these is a final held-out result.

### §38 executed outcome (2026-11-18)

**Run.** 27 fits (81 checkpoints) and 47 controls on S1's 3,939 pairs. It took about 6 h on CPU; part of that was host contention. The reproducibility asserts passed: oracle distances, and the oracle and shuffled partial ρ, match §37 exactly. Outputs: `experiments/sudoku/s1b-results.json`, `s1b.log`, `s1b-figure.png` (via `s1b_figure.py`).

**Step 1: free baseline.**
- **Untrained networks (43):** median L is +0.018 on ID and +0.038 on shift. The null band is −0.057 to +0.131 on ID and −0.082 to +0.165 on shift.
  - Individual untrained networks reach +0.13/+0.19.
  - `dot`, `none` and `mlp` produce the widest spread.
- **S1 shuffled fits:** +0.04 to +0.09 on ID, all **inside the band**. Under the frozen reading, the S1-N failure is the architecture's random prior, not label leakage. The §37 null was too strict: a per-fit CI that excludes 0 is expected for a random energy.
- **The 64k shuffled fits** also fall inside the band.
- **Clue count:**
  - E = −k scores **+0.296 on ID and +0.486 on shift**. That is above the band on both splits, and on shift it is **above the oracle (+0.346)**.
  - E = +k is symmetric and negative.
  - Part of L therefore measures "fewer clues means higher energy" structure: the join-route mechanism is available to any energy that decreases with k. Claims must be stated relative to C-count.
  - On shift, the oracle is not the instrument's upper reference, so "landscape quality" on shift is not solvedness-specific.

**Step 2: dose–response.**
- **Range covered:** objective R² on the evaluation boards from 0.21 to 0.80 on ID and 0.40 to 0.87 on shift for the final checkpoints.
- **D-1 (registered):** Spearman(X, Y) across the 24 final checkpoints is **0.91 on ID and 0.81 on shift**. Across all 72 checkpoints it is 0.89 and 0.54.
- **ID: strong coupling.**
  - L rises from about 0.23 to 0.39, crossing the clue-count level at R² ≈ 0.6.
  - The best fits recover about 70% of the oracle (0.39 / 0.55).
- **Shift: no solvedness-specific gradient.** Every trained energy sits between the oracle (0.35) and clue count (0.49).
- **D-2 (registered rule): SUPPORTED, but confined to shift.**
  - There were 561 equal-objective pairs (|ΔX| ≤ 0.02). 35 survive Holm correction and 33 of those also exceed the seed gap (0.035). The 25 strongest are all on shift.
  - Typical effect: |ΔY| ≈ 0.07–0.085. The typical pattern is a 16k-board model versus a 64k-board or early-checkpoint model.
  - Several significant pairs also have equal objective on the intermediate subgraph boards (ΔR² ≤ 0.001) and equal rounded Spearman (|Δ| ≤ 0.015). So the difference is not the objective measured on another board set.
  - Because shift-split L is dominated by clue-count structure (previous point), the shift differences more plausibly reflect each energy's alignment with clue count than relational knowledge beyond the objective.

**Reading.**
1. The landscape signal an untrained network gets for free is about 0 on average but spreads ±0.1 per network. S1's null failure is explained.
2. On ordinary boards, landscape quality is tightly coupled to objective quality, with no evidence of decoupling. This is the §37 post hoc reading, now shown prospectively across a 0.2–0.8 R² range.
3. The registered decoupling criterion passes only on sparse boards, where the instrument is dominated by clue count. It is not evidence for the thesis claim as stated.

**Required for any successor.**
- Partial out a clue-count landscape, d_β under E = −k, alongside label difference. Alternatively, define the target as d_C residualized on that landscape.
- Re-test D-1/D-2 on a fresh, untouched pair set.
- Store distances, not only scores. S1b saved scores only, so the clue-count partial analysis cannot be done post hoc without recomputing about 2 h of geodesics.

### §38 follow-up dev check (2026-11-19; S1 pairs, not a test)

Partialling the clue-count landscape d_β(E = −k) out of the oracle's score, alongside label difference:
- **ID:** 0.550 → **0.493** [0.424, 0.555]. The instrument measures solution-set structure beyond clue count on ordinary boards.
- **Shift:** 0.346 → **−0.028** [−0.100, 0.042]. On sparse boards the S1 instrument measured clue count only. The §38 D-2 "support", which was confined to shift, is therefore uninterpretable.

## 39. Prospective S2: clue-count-invariant landscape test on fresh pairs (frozen 2026-11-19, before any S2 pair is generated)

**Design principle: remove the confound by construction, not by adjustment.** Restrict to pairs (a, b) with
- equal clue count, |a| = |b| = k, and
- a shared completion, J > 0, which means the join a ∪ b is consistent.

Because 𝒦 is down-closed, every subset of a ∪ b is then consistent. So the pair subgraph is the complete Boolean lattice 2^U with U = a ∪ b and |U| = k + h/2. Its automorphisms (permutations of U) act transitively on the pairs of subsets with given |a|, |b| and |a ∩ b|.

Hence, for any energy that depends only on clue count (E = f(|x|)), d_β(a, b) is a function of (k, h) alone. Within each (k, h) stratum it is constant and scores exactly 0. The code asserts both facts for every pair: the subgraph has 2^|U| nodes, and the E = −k distance is constant per stratum. This also removes the S1 mechanism by which any k-decreasing energy detected J > 0 (the existence of the join route), because J > 0 holds for every pair.

The ground truth that remains is how large the intersection is, given that one exists, beyond each board's own solvedness (partialled).

**Pairs (fresh).**
- New RNG streams.
- Anchors exclude every S1 pair board and every S2 training board.
- ID: 300 anchors with k ∈ [6, 10]. Sparse: 300 anchors with k ∈ [3, 5].
- Partners: up to 8 per anchor, each from r ∈ {1, 2, 3} swap moves. A swap move erases one clue and adds one consistent clue in a blank cell. A partner is accepted only if it differs from the anchor and J > 0.
- Strata are (k, h), with at least 20 pairs each.

**Endpoint (as §37, re-stratified).**
- L = pair-weighted partial Spearman ρ(d_β, d_C | label difference) within (k, h) strata, at β = 1.
- Uncertainty: a 1,000-replicate anchor-cluster bootstrap, with replicates shared across energies.
- **Distances are stored.**

**Models.**
- Training: the §38 recipe (k ∈ [4, 10], supervised, Adam lr 1e-3, batch 256, 10k steps), with every S2 pair board excluded exactly.
- Kinds `mlp`, `direct` and `dot` at width 512. Sizes 4k, 16k and 64k. **Seeds 0, 1 and 2.** Checkpoints at 1k, 3k and 10k.
- Shuffled-label 64k fits, seed 0, one per kind.
- Controls:
  - untrained networks: `direct`, `dot`, `l2` and `mlp` at width 512, seeds 0–4, plus `none` (Hodge) at width 128, seeds 0–2
  - E = ±k, which must give exactly 0

**Criteria.**
- **V (validity, ID):** the oracle's L CI lies above 0. If V fails, stop: the invariant instrument cannot see the target. Sparse V is reported.
- **N:** the free baseline FB is the median L over untrained networks, and the null band is their 2.5–97.5% range. Shuffled fits are reported against the band.
- **D-1 (coupling):** Spearman(X, L − FB) across the 27 final checkpoints, per split. X is R² on the split's pair boards.
- **D-2 (decoupling; primary split ID):**
  - Consider pairs of non-shuffled trained energies (any checkpoint) with |ΔX| ≤ 0.02 on that split **and** |ΔR²| ≤ 0.02 on the subgraph boards the paths traverse.
  - Test with a paired-bootstrap z, Holm-corrected at 0.05 over all such pairs on both splits.
  - D-2 is supported on a split only if some corrected-significant pair there also has |ΔL| greater than the largest seed range: the max over the 9 final configurations of max − min of L across the three seeds.

**Interpretation, fixed in advance.**
- V passes, D-1 is strongly positive and D-2 is unsupported on ID: the landscape is coupled to the objective. On this problem, a learned energy's relational geometry is as good as its per-board fit and no better.
- D-2 supported on ID: an objective-matched decoupling exists.
- Sparse results are secondary.

### §39 executed outcome (2026-11-19)

**Run.** 4,800 fresh pairs in 24 (k, h) strata, of which 23 have at least 20 pairs. The union graph has 1,131,409 boards. There were 27 trained fits (81 checkpoints), 3 shuffled fits and 25 controls; the run took 1.4 h. All §39 asserts passed:
- every pair subgraph is the full Boolean lattice
- E = ±k distances are constant within each stratum
- clue-count L = 0 exactly

Outputs: `experiments/sudoku/s2-results.json`, `s2-distances.npz`, `s2.log`, `s2-figure.png` (via `s2_figure.py`).

**V.**
- **ID: PASS.** Oracle L = 0.344 [0.271, 0.510]. With clue count removed by construction, the solvedness energy still recovers intersection size among compatible pairs.
- **Sparse: FAIL, with the opposite sign.** Oracle L = −0.171 [−0.237, −0.105]. On sparse compatible pairs, the solvedness landscape *anti*-tracks completion overlap. Sparse results are not a test of the claim.

**N.**
- Untrained networks: median L is +0.009 on ID and +0.003 on sparse. The null band is −0.042 to +0.029 and −0.042 to +0.047, much tighter than under the S1 instrument.
- Shuffled fits lie inside or near the band.

**D-1 (coupling).**
- **ID:** Spearman(X, L − FB) is **0.83** across the 27 final checkpoints (0.59 across all checkpoints).
  - Objective R² on the pair boards ranges from −0.51 to 0.53. The landscape rises from about the null level to **0.12–0.13** at the best fits, with all nine 64k fits' CIs in [0.07, 0.16] and outside the band. That is **34–39% of the oracle**.
  - All three kinds and all three seeds lie on one curve.
- **Sparse:** −0.76. Better fits move toward the oracle's negative value, so landscapes still track the objective's implied geometry, even where that geometry is wrong for the relation.

**D-2 (decoupling): NOT SUPPORTED on either split.**
- 206 doubly matched pairs: equal objective on the pair boards **and** on the traversed boards.
- None survives Holm correction. The smallest p is 0.0011.
- The seed range is 0.033 (ID) and 0.031 (sparse).

**Conclusion (pre-registered reading).**
- On ordinary boards, a learned energy's landscape is coupled to its per-board fit. With the clue-count confound removed by construction, trained energies recover a real but partial share of the relational structure the objective implies, in proportion to fit.
- No objective-matched model shows a different landscape.
- The objective's own geometry is the ceiling, and on sparse boards that geometry points the wrong way.
- Within this regime, the thesis claim (a landscape that captures relations beyond objective prediction) is not supported.
- The open question, not tested here: do models with a stronger rule-learning inductive bias lie **above** this fit–landscape curve? Only that would show relational structure beyond the objective.
