# Prespecification of the first-revision computations (MLST) — E-R1 small correlations and budget, E-R2 common float32 prefix, E-R3 P4, E-R4 CPU times

> Archive copy. Original: commit `9151950` (2026-12-15 17:54:26 +0900), SHA-256 `17cd87265a079fbcea379ceb9126e8da38bbd4cb40673585272bed0252683837`. Only references to confidential correspondence and to material outside this archive were replaced by "[omitted]".

Written 2026-12-15 | **Committed before any new neural data exist** | Configuration and decision code `24a6bee` (`eigen_benchmark/drivers/run_paperA_r1.py`) | English version of `2026-12-15-mlst-r1-prespecification.md`, committed together; the Korean version prevails if the two differ

No third-party registration was made. The only evidence of timing is that this document was committed before the data.

| Group | [omitted] | Question |
|---|---|---|
| E-R1 | [omitted] | Below a stored correlation of 0.01, where does mode 3 fail, and does that point move with the training budget? |
| E-R2 | [omitted] | What happens at mode 6 when the float32 realizations start from the same verified five modes? Does restoring only the orthogonality of the stored set restore success? |
| E-R3 | [omitted] | Do the P4 losses follow the P1 mechanism? Where were the non-converged runs heading? |
| E-R4 | [omitted] | How large is the cost gap when both sides are timed on the same CPU, and how long do the acceptance checks take? |

## 1. Common settings

- All settings are those already committed: seeds 0–49; 64 × 4 tanh networks; Adam at 2×10⁻³; StepLR(⌊iterations/3⌋, 0.4); fixed Gauss quadrature; initial network seed·1000 + (mode − 1). When the budget changes, the learning-rate schedule is stretched in proportion.
- Scoring is unchanged: MAC ≥ 0.9; e_λ ≤ 0.05; relative change of R over the final 10% of iterations ≤ 10⁻³; four outcome classes. A lower-mode basin follows the definition in the code (MAC only).
- Intervals are 95% percentile intervals of the paired seed bootstrap (B = 20,000, generator seed 12345). Rule 1: the interval excludes zero and is positive. Rule 2: it includes zero. Rule 3: it excludes zero and is negative. Rule 2 is reported only as "no detectable difference within the tested sample".
- p-values come from the exact two-sided sign-flip test of the paired seed differences, which equals the exact McNemar test when the differences are 0 or ±1.

**The six tests below are primary and form one family of size six with Holm adjustment at 0.05.** A prediction is reported as supported only if the interval lies in the predicted direction and the adjusted p is at most 0.05. Everything else is secondary and is reported as unadjusted.

| Primary test | Quantity | Prediction |
|---|---|---|
| R1_budget_shift | Number of correct correlations per seed (seven nonzero levels), 20,000 − 4,000 iterations | Rule 3 |
| R2_cgs_minus_gram | Mode-6 success from the common prefix, one-pass storage orthogonalization − Gram | Rule 1 |
| R2_mgs_minus_cgs | Same, weighted MGS − one-pass storage orthogonalization | Rule 1 |
| R2_cgs2_minus_cgs | Same, two-pass − one-pass storage orthogonalization | Rule 1 |
| R3_assigned_r | P4 mode-3 success, α = 0.03 − α = 0.1 | Rule 1 |
| R3_storage_20k | P4 mode-3 success (20,000 iterations, diagonal rule), raw − projected storage | Rule 3 |

**Measured quantities.** With P the projector onto the stored span, A = ‖Pφ‖/‖φ − Pφ‖ is the amplification of the raw output and f = ‖Pφ̃‖²/‖φ̃‖² is the stored-span fraction of the deflated field. For two normalized stored modes with correlation r, the diagonal rule only scales the stored-span component by r, so f = (rA)²/(1 + (rA)²), and f ≥ 1/2 is the same statement as A ≥ 1/r. This is an identity, confirmed by a unit test. What is tested is whether training amplifies the raw output to 1/r.

## 2. E-R1 — small correlations and budget (P1, float64)

**Design.** `p1_small_r`. The span of the archived prefix (`p1_mlst_prefix.npz`) is fixed, only the correlation is changed through v₁ = q₁, v₂ = (q₂ + αq₁)/√(1 + α²), and mode 3 is trained with the diagonal rule.
- α ∈ {0, 10⁻⁵, 3×10⁻⁵, 10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻²} at 1,000, 4,000, and 20,000 iterations, 50 seeds.
- One additional cell, α = 0.05 at 1,000 iterations, locates the transition if it lies above the grid. It does not enter the primary sum.
- Gate: the cell at 4,000 iterations and α = 0.01 must match the committed records (`p1_basis_invariance_records.jsonl`) bit for bit in all 50 seeds.

**Secondary.** The transition r₅₀ (the correlation at which the success rate crosses one half, interpolated in log r after monotone smoothing, with a seed bootstrap interval); the same quantity counted from seeds with f < 1/2; the contrast 4,000 − 1,000 iterations; medians and histories of A.

**Predictions.**
- r = 0: 50/50 at 4,000 and 20,000 iterations; at least 45/50 at 1,000.
- r₅₀ at 4,000 iterations lies in 3×10⁻⁴–5×10⁻³. At 20,000 iterations it is smaller by a factor of 1.5–5, and at 1,000 iterations larger by a factor of 1.5–5. Reason: the gradient toward the lower modes scales with r². Exponential growth gives r₅₀ proportional to the budget to the power −1/2; if Adam removes the gradient magnitude entirely, the power is −1.

## 3. E-R2 — common verified prefix in float32 (P1)

**Design A, common prefix.** `fp32_prefix`. The committed float32 weighted-MGS arm is rerun through mode 6. Its modes 1–5 are correct in 250/250 committed records, and it is the only one of the three float32 arms with all five modes correct in every seed. These five raw output pairs are given to four realizations, and mode 6 is trained in float32.
- gram: raw set with the normal equations. cgs: one pass of classical Gram–Schmidt at storage time with the diagonal rule (RF in the paper). mgs: raw set with weighted MGS.
- cgs2: two passes at storage time with the diagonal rule. It differs from cgs only in the orthogonality of the stored set. It is a control that separates causes, not a proposed solver.
- Prefix verification: the same arrays are also projected again in float64 (singular-value least squares) and scored, and the number of correct outcomes is reported.

**Design B, RF on its own history.** `fp32_rf`. The committed float32 RF run (modes 1–10) is rerun to record ‖I − C‖₂, κ₂(G)ε, and the auxiliary MGS defect per seed at every stage. From the same prefix, RF2 adds a second orthogonalization pass immediately before storage and is continued through mode 10. Both report the single-pass field.

**Gates.** Bitwise agreement for weighted MGS modes 1–6 (300/300), RF modes 1–10 (500/500), and Gram modes 1–6 (300/300, `fp32_gram_history`).

**Secondary.** (i) How well each of the three indicators before mode 6 separates failed from successful seeds (AUC with a seed bootstrap). (ii) RF2 − RF at each mode. (iii) MGS versus Gram and RF2 versus MGS.

**Predictions.**
- Mode 6 from the common prefix, out of 50: gram at most 15, cgs 20–42, mgs at least 40, cgs2 at least 44.
- Median ‖I − C‖₂ of the stored set: 10⁻³–10⁻² for cgs, below 10⁻⁶ for cgs2.
- For RF at mode 6, the AUC of ‖I − C‖₂ is at least 0.75 and the largest of the three.
- RF2 succeeds in at least 30/50 at mode 7 (RF 4/50, weighted MGS 24/50), and its median stored defect stays below 10⁻⁶ up to the stage before mode 10.

## 4. E-R3 — P4 (float64)

Modes 1 and 2 are the states of the archived networks (`p4_params_raw.npz`); only mode 3 is trained.

**A. Assigned correlation.** At a fixed span, only the correlation is assigned: α ∈ {0.01, 0.03, 0.1, 0.3}, diagonal rule, 4,000 iterations. The diagonal rule does not depend on the scale or sign of a stored mode, so the natural raw pair is the same basis with a seed-specific α. The test therefore replaces the observed correlation by an assigned one.

**B. Continuation.** Raw storage with the diagonal rule follows the committed schedule for 4,000 iterations and then continues to 20,000 from the same optimizer state at a fixed learning rate of 3.2×10⁻⁴, the rate of the last third of the original schedule. The state at 4,000 iterations is that of the committed run.

**C. Fivefold budget.** Raw + diagonal, projected + diagonal, and raw + Gram are trained from the start with the 20,000-iteration schedule.

**Gates.** At 4,000 iterations, Λ and the outcome of raw + diagonal (the intermediate state of B), projected + diagonal, and raw + Gram match the committed records bit for bit, 50/50 each.

**Secondary.** (i) Among the seeds that are correct under projected storage, how well r separates those lost under raw storage from those kept (AUC, exact rank-sum p). The data at 4,000 iterations have already been seen (Section 8); those at 20,000 are new. (ii) Changes of outcome class in B for the lost seeds. (iii) Success counts of the new cells rescored on the eight-layer corner-graded quadrature (`p4_relevel`, eigenvalue criterion only).

**Predictions.**
- A: 31–35 successes at α = 0.01, at least 30 at 0.03, at most 3 at 0.1, and 0 at 0.3.
- B: at least six of the nine losses that were non-converged at 4,000 iterations end as lower-mode basins. At most 12 of the 19 retained successes are still correct at 20,000 iterations.
- C: at least 33 successes with projected storage and at most 10 with raw storage. Raw + Gram differs from projected + diagonal by at most two successes. The AUC of r for lost versus kept seeds is at least 0.95, and the boundary lies below the 0.057–0.059 found at 4,000 iterations.

## 5. E-R4 — times on the same CPU

**Design.** `cpu_times`. Pinned to one performance core with one thread: modes 1–3 of P1 and P4 (one seed, 4,000 iterations, exact projection, three repetitions); the classical solves of the cost table (P1 monomials with 8 degrees of freedom, P4 graded Q2 with 322 and 1,410); and the P1 acceptance checks (field evaluation and deflation, stored-set defect, eigenvalue and MAC scoring, re-evaluation on a 512-point rule). It runs while no GPU job is active. No decision is attached.

**Prediction.** On the same CPU, the ratio per attempt is still at least four orders for P1 and three orders for P4. The acceptance checks take less than 0.1 s per mode.

## 6. Sensitivity to the convergence criterion

The committed cells of the primary contrasts are rerun, all with bitwise gates, and the tail change is recorded per seed: the three frozen-prefix arms of P1 (`p1_history`), the three float32 arms at mode 6, and P4 with raw and projected storage. The contrasts are recounted for 15 settings, tolerances {10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻²} × tail windows {5, 10, 20%}, and with the convergence gate removed.

**Criterion.** A contrast is called robust to the convergence criterion if its sign is the same and p ≤ 0.05 in all 16 settings; otherwise the exceptions are listed. **Prediction.** P1 and P4 are robust. The float32 contrasts are robust at tolerances of 3×10⁻⁴ or larger; 10⁻⁴ overlaps the noise of R in single precision and may reduce the successes of every arm.

## 7. Wording tied to outcomes

- E-R1 under Rule 3: "the correlation that mode 3 tolerates decreases as the training budget increases." Under Rule 2, no shift is claimed.
- E-R2, cgs − gram and mgs − cgs both as predicted: "the fp32 ordering persists when all realizations start from the same verified five-mode prefix." Otherwise the ordering is reported only for runs on their own histories.
- cgs2 − cgs as predicted: "restoring mass orthogonality of the stored set, at unchanged precision, restores mode 6." Under Rule 2, the float32 loss is described as associated with the stored-set defect, not attributed to it.
- P4, part A as predicted: "P4 responds to the stored correlation at a fixed span, as P1 does." Under Rule 2, the P4 claim is reduced to storage-policy sensitivity.
- P4, part B with fewer than six: the non-converged runs are described only by stored-span occupation.
- Predictions that fail are reported as failed in the paper or the Supplement.

## 8. Data already seen

Committed data used to choose levels and predictions:
- P4 at 4,000 iterations: of the 33 seeds that are correct under projected storage, the 14 lost under raw storage all have r ≥ 0.0591 and the 19 kept all have r ≤ 0.0574 (found post hoc on 2026-12-15). The levels 0.03 and 0.1 of E-R3 A lie on either side of this boundary.
- Storage-time orthogonalization applied to the archived raw sets of the float32 Gram run: median defect 3.4×10⁻³ after one pass and 4×10⁻⁸ after two, before mode 6.
- Regression check of the new code: the cell at 4,000 iterations and α = 0.01 was rerun and matched 50/50 bit for bit; its median A of 1.2×10⁵ was seen. No other new cell has been run (wiring tests used 2–4 seeds and at most 20 iterations).

## 9. Execution and outputs

- Container `nvcr.io/nvidia/vllm:26.04-py3`; code from `git archive` of the commit that contains this document; provenance passed through `EIGEN_BENCHMARK_GIT_SHA` and `EIGEN_BENCHMARK_GIT_DIRTY=0`.
- Node 1: E-R1, `p1_history`, E-R2, and the P4 cells `proj_diag_4k`, `raw_exact_4k`, `raw_exact_20k`. Node 2: the four P4 cells `basis_*`, `raw_diag_cont`, `raw_diag_20k`, `proj_diag_20k`. `p4_relevel` and E-R4 run on a node whose GPU jobs have finished.
- Expected cost: about 6.3 GPU-hours (about 3.5 h on two nodes) and 30 min of CPU time.
- If a gate fails, the failure is recorded and the rerun does not replace the committed cell.
- Outputs (`docs/_generated/data/paper2/`): `p1_r1_*`, `p4_r1_*`, `r1_cpu_times.csv`, `manifest_*`, and the decision file `paperA_r1_stats.json`. The network parameters `p4_params_r1_*.npz` are kept outside the repository.

## 10. What does not change

The scoring rules, the committed cells and their decisions, and the three prespecifications and decision files of October. How storage-time orthogonalization behaves under resampled quadrature is [omitted] neither tested nor claimed here.
