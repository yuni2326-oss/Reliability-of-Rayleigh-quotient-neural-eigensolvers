# Paper A, MLST [omitted]: specification of the computations — P1-RF, RF in fp32, basis invariance, P4-RAW, P4-ADF

English translation, prepared in December 2026, of the Korean original `2026-10-14-mlst-prespecification.md` (commit `c8db9fa`, 2026-10-14 17:10:49 +0900). The content has not been changed. References to material outside this archive are replaced by "[omitted]". If the two versions differ, the Korean original prevails.

Written 2026-10-14 | **committed before any neural data were generated** | configuration and decision code `051648b` (`eigen_benchmark/drivers/run_paperA_mlst.py`, solver arguments `sequential.solve_sequential(storage=, stored_arrays=)`, `p4_neural.solve_p4_neural(storage=, return_params=, per_seed_span=)`)

Basis: [omitted: internal planning documents]. The scope was decided by the author on 2026-10-14: P4 is extended by a grid with raw storage, the RF branch in fp32 and the outcome level of the basis-invariance test are included, and the pass criterion of P4-ADF is the uncertainty of the reference.

Common settings: seeds 0–49, 4,000 iterations, networks 64 × 4 tanh (P1 φ = x²N, P4 u = φ_Ω N), Adam 2e-3, StepLR(⌊iterations/3⌋, 0.4), fp64 (only the fp32 branch differs). Classification follows the committed prespecified rules (MAC ≥ 0.9, e_λ ≤ 0.05, four classes) and is not changed. Statistics use the seed-cluster paired bootstrap (B = 20,000, random seed 12345, `run_paperA_mlst.paired_bootstrap`). Rule 1: the interval excludes 0 and is positive. Rule 2: the interval contains 0. Rule 3: the interval excludes 0 and is negative. **An interval that contains 0 is not evidence of equivalence**; the wording in that case goes no further than "no detectable difference within the tested sample".

---

## 1. P1-RF — Rowan-style storage-orthogonalization control (frozen prefix pair)

**Why.** [Omitted.] Arm (a′) is a stress test that deliberately breaks the invariant. A control that applies storage-time orthogonalization (Rowan-style) to the same stored pair is needed.

**Design.** `run_paperA_mlst.p1_rf`.
- Prefix: for each seed, modes 1–2 are solved once along the committed (a′) path (network storage, diagonal rule). Sharing them is justified because mode 1 has no projection and, with a single stored mode, the three rules are the same algorithm at mode 2.
- From mode 3 on, three branches see **the same raw pair**: `a_prime_frozen`, raw pair + diagonal rule; `rf_frozen`, the same pair orthogonalized by classical Gram–Schmidt at storage time (û₁ = u₁, û₂ = u₂ − (⟨u₂, u₁⟩_W/⟨u₁, u₁⟩_W)u₁, with the same coefficients applied to φ″) + diagonal rule; `b_frozen`, raw pair + exact projection. The initialization of mode 3 is that of the committed runs (seed·1000 + 2). Later stages are stored as arrays on the fixed Gauss nodes (the same deflation as re-evaluating the network; a test confirms this at rtol 1e-12). RF keeps storing the projected state at every later stage.
- Each branch continues on its own path through mode 10 (secondary endpoint).
- **Unit tests** (already passed): for a fixed raw Φ, Φ(ΦᵀWΦ)⁻¹ΦᵀW = QQᵀW (1e-8), and orthogonalized storage + diagonal rule = exact projection.
- **Reproduction gate**: the 100 records of modes 1–2 in the prefix must equal the committed (a′) records (I0, gauss) bit for bit in e_λ, MAC, and class. Any mismatch is recorded and reported as it is (the comparison of the three branches remains valid because they share one prefix).

**Decision.** Primary: the paired difference of the mode-3 success indicator, *D*_RF,a′ = acc₃(RF) − acc₃(a′). Secondary: *D*_RF,b = acc₃(RF) − acc₃(b).
- *D*_RF,a′ rule 1 → "the failure lies in the combination of raw storage and the diagonal rule, and storage-time orthogonalization restores recovery."
- *D*_RF,b rule 2 → "no detectable difference within the tested sample". Under rule 1 or 3, the result is reported as it is and no cause is assigned.

**Prediction.** *D*_RF,a′ rule 1 (RF at least 48/50, a′_frozen 0/50). *D*_RF,b rule 2. **This result is almost fixed by arithmetic**: at fixed nodes, orthogonalized storage + diagonal rule is the same projector as exact projection, so the experiment is a control [omitted] and not a discovery. The median mode-3 leakage of a′_frozen is of the size of the committed value (1.41); for RF and b it is below 1e-12. Modes 4–10 are only described (the numbers of correct runs of RF and b are expected to differ by at most 5 per mode).

## 2. RF in fp32 — another numerical realization of the same projector

**Why.** At mode 6 in fp32, (b) exact projection (Gram solve) gave 8/50 and (b′) MGS gave 44/50 (`p1_fp32_stress.csv`). RF, which orthogonalizes once at storage time, keeps the stored set itself well conditioned; it is a third realization of the same projector.

**Design.** `run_paperA_mlst.p1_rf_fp32`. The prefix is also computed in fp32 (network storage, diagonal rule, modes 1–2); modes 3–10 use storage-time orthogonalization + diagonal rule in fp32. The initial fp32 weights equal those of the committed fp32 branches for the same seeds (the prefixes are not bitwise equal, because the projection arithmetic of mode 2 differs).

**Decision.** The paired differences in correct mode 6: RF − (b) and RF − (b′) (committed fp32 records, same seeds).

**Prediction.** RF − (b) rule 1. No direction is predicted for RF − (b′) (the interval is expected to contain 0).

## 3. Basis-invariance (metamorphic) test — the same subspace, a different basis

**Why.** Exact projection depends only on the stored span, whereas the diagonal rule depends on the individual basis vectors. Fixing the subspace and changing only the basis separates the dependence on the representation from changes of the eigenspace. The mixing is artificial and is not used as a reproduction of a natural occurrence.

**Design.** `run_paperA_mlst.p1_basis`. The prefix pair of P1-RF (`p1_mlst_prefix.npz`) is turned into a mass-orthonormal basis (q₁, q₂), and then v₁ = q₁, v₂ = (q₂ + αq₁)/√(1 + α²) (the same combination for φ″). The off-diagonal entry of the normalized Gram matrix is r = α/√(1 + α²), and ‖P_G − A_D‖_W = |r|.
- **Operator level** (no training): α ∈ {0, 0.01, 0.05, 0.25, 1, 4, 7.4}; the candidates are the initial networks of the mode-3 stage (seed 2). Quantities: r, ‖P_G − A_D‖_W, the leakage after the diagonal rule, and the relative difference between diagonal and exact projection.
- **Outcome level**: mode 3 only, trained with the diagonal rule at α ∈ {0.01, 0.05, 0.25, 1} (r = 0.010, 0.050, 0.243, 0.707), 50 seeds, the same initialization. The end points r = 0 and r ≈ 0.991 are `rf_frozen` and `a_prime_frozen`. The spacing is logarithmic for this reason: the Adam step is almost independent of the size of the gradient, so the attraction toward lower modes can grow even at small r, and the transition may lie at small r.

**Decision.** Primary: the paired difference of correct mode 3, α = 0.01 − α = 1. Secondary (descriptive): the numbers of correct runs and basins as functions of α, and monotonicity.

**Prediction.** Primary decision rule 1. At α = 1 (r = 0.707) at most 5/50 are correct; at α = 0.01 at least 25/50. The number of correct runs does not increase with α. At the operator level, ‖P_G − A_D‖_W = |r| as in the unit test, and the leakage grows with α.

## 4. P4-RAW — an independent two-dimensional test of the P1 mechanism (including P4-SPAN)

**Why.** The committed P4 stores the **projected** state of each trained stage (`p4_neural.py`: "P4 stores the projected state in prevs"). The stored set was therefore orthogonal by construction and the three rules were the same projection; [omitted] was a consequence of the storage convention and not a property of the problem. The P1 mechanism can be tested in two dimensions only if the raw state is stored, as on P1.

**Design.** `run_paperA_mlst.p4_raw`. Three rules (diagonal, exact, QR) × 50 seeds × modes 1–3, `storage="raw"`. 20² Gauss points per block (1,200 points), the same reference (graded Q2 FEM, n = 8, β = 3, Richardson-extrapolated values) and the same scoring (`run_p4_neural._score`). For each seed, the diagnostics of the raw pair just before mode 3 are kept (‖I − C‖₂, κ₂(G), off-diagonal, effective rank, actual leakage of the applied projection) (P4-SPAN), and the networks are kept in `p4_params_raw.npz` (outside the repository). The diagonal regularization of 1e-14 (absolute) in (b) stays as committed and is disclosed.
- **Reproduction gate**: Λ of modes 1–2 must equal the committed records of the same rule bit for bit (100 per rule), because the computation of modes 1 and 2 is identical under the two conventions (confirmed by a test).

**Decision.** Primary: the mode-3 success indicator of the diagonal rule, raw storage − projected storage (the committed diagonal arm, same seeds). Secondary: the same contrast for the exact and QR rules (no difference is expected because the span is the same), and the distribution of the raw-pair diagnostics.
- Primary rule 3 → the P1 mechanism carries over to two dimensions: raw storage + diagonal rule lowers the recovery of mode 3 (the composition is reported as basin, non-converged, and spurious). Rule 2 → no difference in success is detected in this problem even though the raw pair is nonorthogonal (nonorthogonality alone is not a sufficient condition for the wall). Rule 1 → reported as it is.

**Prediction.** The raw pair is strongly nonorthogonal (median ‖I − C‖₂ at least 0.5: the projected loss does not depend on the u₁ component of the raw output, so that component drifts during training, as on P1). Primary decision rule 3, with at least 10/50 lower-mode basins at mode 3 for the diagonal rule. The contrasts of the exact and QR rules follow rule 2.

## 5. P4-ADF — sensitivity to the re-entrant corner

**Design.** `run_paperA_mlst.p4_adf`.
- ADF profile: φ_Ω and |∇φ_Ω| at 13 angles on circles of radius 1e-1–1e-6 around the corner (1, 1). The ADF is an R-equivalence (m = 2) combination and is not smooth at the vertices. The plane-stress energy uses first derivatives only, so bounded first derivatives are the necessary condition (second derivatives are not bounded and are not used).
- Graded quadrature: the two axes of the three blocks are cut toward the corner at L·0.5^j (j = 1..layers), with 20² Gauss points per cell. 0 layers (= the training quadrature), 4 layers, 8 layers.
- The Rayleigh quotients of the reference FEM modes 1–3 (graded Q2, n = 8, β = 3) are measured on the three quadratures (displacements and gradients evaluated at the quadrature points). The FEM eigenvalues themselves are also listed.
- Λ of the correct neural cells (three rules of P4-RAW, modes 1–3) is measured on the three quadratures (projected again on each quadrature with the same raw-storage convention).

**Decision** (author's decision of 2026-10-14). For each mode m, |Λ(8 layers) − Λ(4 layers)| / Λ(8 layers) ≤ u_m, with u = (9.85e-5, 1.54e-4, 3.33e-4) (the extrapolation uncertainty in `p4_reference.csv`), for the reference modes and for the correct neural cells separately. The neural cells are reported as passed/correct. The change from the training quadrature (0 layers) to 8 layers is also listed (no decision).

**Prediction.** |∇φ_Ω| of the ADF is bounded up to the corner (maximum below 10). At least 95 % of the correct neural cells pass. Reference modes 1–3 pass.

## 6. Limits disclosed before the data

- The result of P1-RF is a control expected from arithmetic at fixed nodes; it is not a new solver and not a claim of superiority.
- The fp32 prefix is not bitwise equal to the committed fp32 branches (same initial weights, different projection arithmetic at mode 2).
- The basis of the basis-invariance test is an artificial mixture. The P4 results hold for the same network, budget, and quadrature.
- P4-RAW also runs the exact and QR rules with raw storage, but both project onto the same span, so only the diagonal rule is under test.
- The reference FEM field in P4-ADF is piecewise polynomial (C⁰); if an element boundary lies inside a quadrature cell, the kink is integrated.
- No multiplicity correction is applied. One primary decision was fixed in advance for each experiment.

## 7. Reproducibility [omitted] and outputs

Four levels of reproducibility: (1) deterministic rerun in the same environment (the two reproduction gates), (2) reproduction of the seed-wise classes, (3) numerical agreement within a tolerance (the test of the array-storage path), (4) traceability of software, hardware, and commit (the `launch` entry of the manifests: SHA of the pinned code, `git_dirty`). The time of the first stage of each run serves as the timing pilot (if it exceeds twice the committed stage time, the run is stopped and this is reported).

Outputs (`docs/_generated/data/paper2/`): `p1_rf*`, `p1_mlst_prefix.npz`, `p1_rf_fp32*`, `p1_basis_invariance*`, `p1_basis_operator.csv`, `p4_raw*`, `p4_adf_*`, `manifest_*`, decisions `paperA_mlst_stats.json`. The network parameters `p4_params_raw.npz` are outside the repository.

**Cost** (from committed stage times): P1-RF about 0.8 GPU hours, RF in fp32 0.2, basis invariance 0.1, P4-RAW 1.5, P4-ADF 0.2; about 2.8 GPU hours in total. The runs are executed in sequence on dgx02 [omitted: scheduling relative to unrelated jobs].
