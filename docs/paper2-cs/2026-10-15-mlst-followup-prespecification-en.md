# Paper A, MLST: computations following [omitted] — addendum to the specification (before neural data)

English translation, prepared in December 2026, of the Korean original `2026-10-15-mlst-followup-prespecification.md` (commit `064260c`, 2026-10-15 14:45:48 +0900). The content has not been changed. References to internal working documents are replaced by "[omitted]". If the two versions differ, the Korean original prevails.

Written 2026-10-15 | code `4142a77` (`run_paperA_mlst.fixed_span_routes`, `p1_fp32_fixed_span`, `p1_basis_exact`, `followup_stats_from`) | basis: [omitted: internal review documents] | author's decision (15 October): run both experiments

This document fixes the decision quantities, rules, and predictions below before any neural data are generated. The decisions of the original specification (`2026-10-14-mlst-prespecification.md`) are not changed.

The statistics are those of the original specification. The seed bootstrap uses B = 20,000, random seed 12345, and 95 % percentile intervals. The decision rules are:
- Rule 1: the interval excludes 0 and is positive
- Rule 2: the interval contains 0; the wording goes no further than "no detectable difference within the tested sample", and equivalence is not claimed
- Rule 3: the interval excludes 0 and is negative

## 1. Direct test at a fixed span in fp32

**Purpose.** The numbers of correct runs at mode 6 in fp32, 8/50 (Gram), 33/50 (storage-time orthogonalization), and 44/50 (weighted MGS), may reflect the arithmetic of the three realizations or the training histories of the three runs (the stored sets differ from mode 4 on). The three realizations are applied to the same input to measure the difference due to arithmetic alone.

**Design.**
1. Arm (b) is rerun in fp32 with the committed configuration: network storage, 50 seeds, modes 1–10, 4,000 iterations, 256 Gauss points, I0. The raw output arrays (φ, φ″) of every stage are kept.
2. At stages m = 2–10 and for each seed, three routes are applied in fp32 to the stored set Φ (raw outputs of modes 1…m−1) and the candidate φ (raw output of mode m).
   - gram: normal equations (arm (b))
   - cgs: classical Gram–Schmidt in the mass inner product at storage time, then the diagonal rule (the storage convention of RF)
   - mgs: weighted MGS, with directions below √ε_mach discarded (arm (b′))
3. The reference is the least-squares projection by SVD of the same fp32 arrays promoted to fp64.
4. The error is err = ‖φ̃ − φ̃_ref‖_W/‖φ̃_ref‖_W.

**Decision quantities (primary).** At stage 6 (the stored set handed to mode 6, k = 5), two quantities are computed per seed.
- Δ_GC = log₁₀ err_gram − log₁₀ err_cgs
- Δ_CM = log₁₀ err_cgs − log₁₀ err_mgs

Each is decided by the bootstrap interval of the median over 50 seeds. Non-finite errors are set to +∞ (the median is defined).

**Prediction.** Δ_GC rule 1 (Gram error > CGS error), Δ_CM rule 1 (CGS error > MGS error).
- Basis: for the raw set at stage 6, κ₂(G)·ε_mach ≈ 1.85 (committed fp32 diagnostics). The stored set of the RF run itself had ‖I − C‖₂ = 2.9×10⁻³, and the orthonormality defect of (b′) was 3.3×10⁻⁵.

**Secondary (descriptive, no decision).** The same quantities at stages 5 and 7, the median leakage (projection norm), the RQ error, ‖I − C‖₂ of the CGS set, the MGS defect and the number of discarded directions, and κ₂(G)·ε_mach per stage.

**Wording (fixed).**
- If both decisions follow rule 1: "On identical inputs, the arithmetic of the three realizations alone orders their errors as normal equations > storage-time classical Gram–Schmidt > weighted modified Gram–Schmidt at the mode-6 stage, the same order as the observed outcomes; differences in training history are not required to explain the ordering, although they are not excluded."
- Otherwise the result is reported as it is, together with the statement that the observed order of outcomes is not reproduced by the arithmetic on identical inputs alone. In that case a contribution of the training history is not excluded.

**Outcomes of the rerun.** They are recorded only and are not used in the reliability tables. Bitwise agreement with the committed fp32 (b) cell is not required (GPU nondeterminism). The numbers of correct runs are compared descriptively.

## 2. Basis invariance of exact projection at the outcome level

**Purpose.** To confirm at the level of training outcomes that only the diagonal rule depends on the stored basis [omitted].

**Design.**
1. The raw pair in `p1_mlst_prefix.npz` is made mass-orthonormal (q₁, q₂).
2. It is mixed as v₁ = q₁, v₂ = (q₂ + αq₁)/√(1 + α²), with α ∈ {0.01, 0.25}; the curvatures use the same combination.
3. Mode 3 is trained with exact projection (arm (b)): 50 seeds, 4,000 iterations. The initial network is seed·1000 + 2, as for b_frozen.

**Decision quantity (primary).** For each α, the seed-paired contrast of the mode-3 success indicator, (mixed basis, exact) − b_frozen (raw pair, exact), decided by the seed-cluster bootstrap.

**Prediction.** Rule 2 for both α, with 50/50 correct.

**Secondary (descriptive).** The maximum of |e_λ(α) − e_λ(b_frozen)| over seeds, the relative difference of the fields at the operator level (≤ 10⁻¹⁰ expected), and the discordance table (`discordance` of the audit module).

**Wording (fixed).**
- If rule 2 holds and 50/50 are correct: "the exact projection showed no detectable change in outcome under the same basis changes that removed every success of the diagonal rule."
- Under rule 1 or 3, the result is reported as it is and no cause is assigned.

## 3. Execution

- dgx02, nvcr.io/nvidia/vllm:26.04-py3. The pinned code is the git archive of the commit that contains this document; provenance is passed by the environment variables `EIGEN_BENCHMARK_GIT_SHA` and `EIGEN_BENCHMARK_GIT_DIRTY=0`.
- Order: `p1_basis_exact` → `p1_fp32_fixed_span`. Expected duration 15–20 minutes.
- Outputs (`docs/_generated/data/paper2/`):
  - `p1_basis_exact{.csv,_records.jsonl}`, `manifest_p1_basis_exact.json`
  - `p1_fp32_raw_sets.npz`, `p1_fp32_fixed_span.csv`, `p1_fp32_rerun{.csv,_records.jsonl}`, `manifest_p1_fp32_fixed_span.json`
- Decisions: `followup_stats_from` → `paperA_mlst_followup_stats.json`

## 4. What does not change

The scoring rules, the decisions of the original specification, and the committed fp32 cells do not change. The outcomes of the rerun are not used in the reliability tables.
