# Specification of the original P1 benchmark (31 July 2026) — English excerpt, with the changes made afterwards

Prepared in December 2026. Part A translates the parts of the Korean design document `2026-07-31-benchmark-recompute-design.md` (commit `33dcd9f`, 2026-07-31 22:22:09 +0900) that fix the neural P1 benchmark: the formulations, the initialization levels, the run grid, and the decision rules. The other sections cover the reference solutions of the four problems, the basis study, the software layout, and planning; they are not reproduced. "[Omitted]" marks a phrase that refers to material outside this archive. The text of Part A has not been changed. If the two versions differ, the Korean original prevails.

Part B lists the changes and additions made after 31 July, when they were made, and what was already known at that time. It was compiled in December 2026 from the commit history.

There was no third-party registration. The only evidence for the order of events is the commit history.

---

# Part A. Excerpt

## 6.2 Seven formulations

| Arm | Definition |
|---|---|
| (a) pure penalty | loss = R[φ] + w_p Σ_k ⟨φ,φ_k⟩_M²/(‖φ‖²_M‖φ_k‖²_M), φ_k = converged lower modes (fixed), **sweep over w_p ∈ {10⁻¹, 1, 10, 10², 10³}** |
| (a′) [omitted] | sequential projection with diagonal coefficients (c_k = ⟨φ,φ_k⟩/⟨φ_k,φ_k⟩, removed structurally) + w_clean·Σc_k². [Omitted.] Both Gauss and MC quadrature |
| (b) exact M-orthogonal projection | φ̃ = (I − Φ(ΦᵀMΦ)⁻¹ΦᵀM)φ at every step. [Omitted.] |
| (c) curriculum | [omitted] two stages: stage 1 minimizes (R−λ\*)² (λ\* is an assembled Ritz estimate, not an oracle), stage 2 minimizes R under orthogonality |
| (d) neural-basis Galerkin | M networks (at least n_modes + 3) are trained from different initial values → reduced K and M are assembled in the neural basis → dense generalized eigenproblem. **No oracle pretraining** (I0–I3 bases) |
| (e) simultaneous multi-output subspace | K outputs of one network, tr((ΦᵀMΦ)⁻¹ΦᵀKΦ) is minimized and then diagonalized → no sequential accumulation of errors |
| (f) Eig-PIELM | random features (fixed weights) + hard boundary condition x̃² → K and M assembled by quadrature → direct solution of the generalized eigenproblem. No backpropagation, numpy. [Omitted.] |

## 6.3 Initialization levels I0–I5 [omitted]

| Level | Prior information provided | Implementation |
|---|---|---|
| I0 | random | default initialization |
| I1 | generic polynomial satisfying the boundary conditions | pre-fit to a random low-order polynomial that satisfies the boundary conditions |
| I2 | only the interval of the target eigenvalue | a window barrier that keeps R in [λ_lo, λ_hi]. **No shape information** |
| I3 | assembled FEM/Ritz mode (4–6 terms) | pre-fit to that mode shape (computable, non-oracle prior information) |
| I4 | curriculum with a fixed-λ stage | arm (c) |
| I5 | H² pretraining on the analytic eigenfunction | **oracle upper bound**. Port of the logic of `_warm_start_mode` |

The statement "the initialization presupposes the answer" applies **only to I5**. The center of gravity of the benchmark is I2–I4.

## 6.4 Run grid (P1, based on mode 3, 50 seeds)

| Arm | Levels | Number of cells |
|---|---|---|
| (a) | I0, I1, I2, I3, I5 | 5 |
| (a′) | I0, I5 [omitted] | 2 |
| (b) | I0, I1, I2, I3, I5 | 5 |
| (c) | I4 | 1 |
| (d) | I0, I3 | 2 |
| (e) | I0, I3 | 2 |
| (f) | not applicable (direct solution) | 1 |

18 cells × 50 seeds in total. The sequential arms need the three stages of modes 1→3. In addition: a sweep over five penalty weights for (a)-I0; long runs of 20,000 iterations for three headline cells (a-I0, b-I0, e-I0); and **reliability curves for modes 1–10** for the two arms with the highest P(correct) at I0 (selection rule: the top two in descending P(correct) at mode 3, I0, 4,000 iterations; for ties, the arm with the smaller E[T_success]). **Estimated total: 4–5 GPU hours**, run in the background.

## 7. Prespecified decision rules (frozen before execution)

They define the confusion matrix and are therefore fixed before the computation starts and are not changed after the data are seen.

The converged φ is compared with analytic modes 1–14 (the reference set of Section 4.1) by the M-weighted MAC, j\* = argmax MAC.

| Outcome | Condition |
|---|---|
| **correct** | j\* = target mode ∧ MAC ≥ 0.9 ∧ e_λ ≤ 5 % |
| **lower-mode basin** | j\* < target mode ∧ MAC ≥ 0.9 (the mode is recorded) |
| **spurious** | max MAC < 0.9, or j\* = target mode but e_λ > 5 % |
| **non-converged** | relative change of R over the last 10 % of the iterations > 10⁻³, or NaN/Inf |

- **50 seeds** [omitted]
- The success probability is reported with its **95 % Wilson interval**. Mean ± SD is not used for multimodal distributions; median/IQR and full scatter are used
- Iteration budgets: 4,000 [omitted], and long runs of 20,000 for the headline cells, to separate an insufficient budget from capture in a basin

---

# Part B. What changed after 31 July

The decision rules of Section 7, the 50 seeds, and the two budgets did not change.

| When (KST) | Commit | Change | What was known at that time |
|---|---|---|---|
| 2 August, 11:21 | `c15ace2` | **The run grid was revised.** The main axis became the mode number (1–10) for arms (a′) and (b) at I0, instead of the initialization level at mode 3. The initialization levels were kept only where projection starts to fail. The contrast between (a′) and (b) became a primary experiment | Exploratory runs with 50 seeds and 4,000 iterations at mode 3, I0: arm (b) 50/50 with Gauss and with Monte Carlo quadrature, penalty with w = 10, 0/50. No run of arm (a′) in the benchmark configuration is recorded |
| 2 August, 13:23 | `c5b4a66` | Arm (a′) was implemented without the term w_clean·Σc_k² | As above |
| 3 August, 07:27 | `c9f1946` | The first run stopped after 1 h 37 min because the Cholesky factorization of arm (d) failed. Rank truncation was added to arm (d) | The stopped run |
| 3 August, 14:56 | `90f1af1` | Three reporting defects were corrected after the first complete run: times are recorded per stage; p_accurate is reported next to p_correct; for arms (d) and (e), the convergence rule is applied to each Ritz value instead of the trace. No threshold was changed. The whole grid was then rerun | The first complete run (3,000 records, not committed) |
| 3 August, 20:40 | `ff8d851` | **First committed benchmark data (the rerun)**: arms (a′) and (b) for modes 1–10; (a) for modes 1–3 with five weights; (c) for modes 1–3; (d) and (e) for modes 1–6; (f) for modes 1–3 with four sizes; (b) with Monte Carlo quadrature for modes 1–3; (a′) at mode 3 from I0, I1, I3, and I5 | — |
| 3 August, 22:05–22:09 | `d077809`, `1d6a3b7` | **The cells of the long runs (20,000 iterations) were selected by a rule based on the 4,000-iteration success rates**, instead of the three headline cells: (a′) mode 3, (b) modes 9 and 10, (e) modes 1 and 3 | The benchmark data of 3 August |
| 4 August, 08:13 | `f56c87e` | (d) modes 4 and 5 were added to the long runs, and (e) was rerun with six outputs | As above |
| 4 August, 19:46 | `fa3a329` | Arm (d) was also trained with a penalty on the correlations between its networks, to test the cause of its loss of rank | The data of 3 and 4 August |
| 5 August, 21:39 | `9160524` | A space-time network, arm (g), was added as a negative result; the paper does not report it | As above |
| 5–6 August | `98f9fcf`, `ab0d099` | Diagnostics added after the data: rank at several tolerances, normalized collinearity; arm (a′) with Monte Carlo quadrature; the comparison of initialization levels for arm (b) at short budgets | As above |
| 7 August, 18:05 | `411c27b` | Arm (e) was also trained with the sum of the logarithms of its Ritz values as the objective, instead of their sum | As above |
| 9 August | `d77e509` | Neural runs for P4 (projected storage) were added; the specification of 31 July had excluded them | As above |
| 11 August | `650237a` | Penalty weights 10⁴ and 10⁵ were added | The sweep up to 10³ |
| 26–28 August | `83920f3`, committed on 7 September | Arm (b′), reduced precision, P4 with the diagonal and QR rules, modes 11–16, and a run of arm (b) at mode 14 with 20,000 iterations were added. A prediction for bfloat16 is dated 26 August (separate document) | All primary data |
| 6–8 September | `83920f3`, `0b80cfd`, `16c4ac4` | Arms (b) and (b′) on P1 and the three rules on P4 were trained again with the same settings, and each trained field was also evaluated on a denser quadrature rule that training had not used | All earlier data |
| from 14 October | — | Follow-up experiments with their own specifications (separate documents in this archive) | All earlier data |

**Consequence for the evidence tiers.** The scoring rules, the seeds, and the budgets of the P1 benchmark were fixed before any benchmark data. The grid of the primary P1 runs was fixed after exploratory runs at mode 3 and before the benchmark runs. For arms (d) and (e), the quantity to which the convergence rule is applied was changed after the first complete run. The cells of the long runs were chosen after the 4,000-iteration data and are exploratory.
