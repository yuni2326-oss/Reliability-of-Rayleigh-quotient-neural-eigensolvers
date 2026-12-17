# Paper A, MLST: addendum 2 to the specification — rerun of P4 with projected storage (before neural data)

English translation, prepared in December 2026, of the Korean original `2026-10-16-mlst-p4-projected-prespecification.md` (commit `94b7f24`, 2026-10-16 10:20:31 +0900). The content has not been changed. References to internal working documents are replaced by "[omitted]". If the two versions differ, the Korean original prevails.

Written 2026-10-16 | code `4557293` (`run_paperA_mlst.p4_projected_rerun`, `p4_adf_projected`, `p4_policy_fields`, `projected_stats_from`) | basis: [omitted: internal review notes on the draft] | author's decision (16 October): rerun the projected-storage runs so that the network parameters are stored

This document fixes the decision quantities, rules, and predictions below before any neural data are generated. The decisions of the original specification (`2026-10-14-mlst-prespecification.md`) and of addendum 1 (`2026-10-15-mlst-followup-prespecification.md`) are not changed.

The statistics are those of the original specification. The seed bootstrap uses B = 20,000, random seed 12345, and 95 % percentile intervals. The decision rules are:
- Rule 1: the interval excludes 0 and is positive
- Rule 2: the interval contains 0; the wording goes no further than "no detectable difference within the tested sample", and equivalence is not claimed
- Rule 3: the interval excludes 0 and is negative

## 1. Why the runs are repeated

- The committed P4 runs with projected storage (`p4_neural_records.jsonl`, `p4_neural_arms_records.jsonl`) did not keep their networks. The rescoring on the eight-layer corner-graded quadrature (audit `56cced6`, 300 → 293) therefore exists only for the raw-storage cells, and the mode-3 contrast between raw and projected storage (diagonal rule, 19 versus 33) has not been verified on the same refined quadrature (limitation 3 of the main text; [omitted]).
- [Omitted] asks that the inputs of the two storage policies be shown to be equal at the level of states (checkpoint hashes or tolerance checks). So far this rests on the construction (the same initial networks, seed·1000 + k) and on the bitwise agreement of Λ for modes 1–2 (300/300).
- P4 is deterministic. P4-RAW reproduced Λ of modes 1–2 bit for bit against the committed records on dgx02 (300/300). The code of the projected-storage path (`prevs.append(St)`) has not changed. If a rerun gives bitwise identical Λ for modes 1–3, the networks that it keeps are therefore the networks of the committed cells.

## 2. Design

1. **Rerun.** `solve_p4_neural(storage="projected", return_params=True, per_seed_span=True)` is run with the committed configuration: three rules (diagonal, exact, QR) × 50 seeds × modes 1–3, 4,000 iterations, 20² points per block, width 64, depth 4, reference n = 8, β = 3. The networks are kept in `p4_params_projected.npz` (outside the repository; `p4_params_*.npz` in `.gitignore`).
2. **Reproduction gate.** Is Λ of all modes 1–3 (150 per rule, 450 in total) bitwise equal to the committed records of the same rule?
3. **Symmetric rescoring.** The kept networks are measured on the graded quadratures of P4-ADF (0, 4, and 8 layers, 20² points per cell, ratio 0.5). Each mode is projected again onto the lower modes projected on that quadrature (projected-storage convention, `p4_adf_neural_projected.csv`). Only the e_λ threshold is reapplied with the eight-layer Λ; convergence and mode identity (MAC, matched mode) are those of the training quadrature (the same rule as `rescore` in the audit). On the raw-storage side, the same rule is applied to the eight-layer Λ of the committed `p4_adf_neural.csv`.
   - After the re-projection loop had been separated by a storage argument, the raw convention reproduced the committed `p4_adf_neural.csv` bit for bit in 1,350/1,350 rows (GPU of dgx01, a regression check before the neural data).
4. **Comparison of fields [omitted].** On the training quadrature, for each rule and seed:
   - (a) bitwise identity (SHA-256) of the mode-1 and mode-2 network parameters between the two runs, and the difference of the states
   - (b) the distance between the spans that the two policies hand to mode 3, [φ₁, φ₂] (raw) and [φ₁, φ̃₂] (projected): the largest principal-angle sine in the mass inner product
   - (c) `op_rel_diff`, the relative difference of the results when the rule is applied with the two stored sets to the same input (the initial mode-3 network, seed 2)
   - (d) the relative difference between the two runs of the trained mode-3 states (each after its own projection)
5. **Span diagnostics of the full projected-storage ensemble [omitted].** ‖I − C‖₂ of the stored set just before mode 3 and the leakage of the applied projection are measured for the 150 combinations of rule and seed. The only committed value is 2.2×10⁻¹⁶ from an eight-seed diagnostic (diagonal rule).

## 3. Decision quantities and predictions

### 3.1 Reproduction gate (premise)

**Prediction.** 450/450 bitwise equal.

**Branches.**
- If the gate passes, the kept networks are those of the committed cells, and the rescoring and the field comparison are written as results for the committed cells.
- If it fails, the rerun is a new realization. The rescoring and the field comparison are reported only for the rerun, and the sentence about the committed cells (limitation 3) is not changed. The numbers of correct runs are compared descriptively with the committed cells.

### 3.2 Primary decision: the storage contrast on the same quadrature

For each rule, the raw − projected contrast of the mode-3 success indicator (eight-layer rescoring) is decided by the seed-paired bootstrap.

**Prediction.** Rule 3 for the diagonal rule; rule 2 for the exact and QR rules.

**Basis.**
- On the training quadrature, the diagonal rule had 19 correct runs with raw storage and 33 with projected storage (14 : 0 discordant).
- On eight layers, the raw cells changed from 19 to 19 for the diagonal rule (no reversals) and from 33 to 32 for the exact and QR rules (seed 30).
- With projected storage the stored set is orthogonal by construction, so the three rules are the same projection. They project onto the same span as the exact and QR cells with raw storage, so mode 3 with projected storage is also expected to lose only seed 30 (33 → 32 per rule). The eight-layer contrast of the diagonal rule is then 19 versus 32.

### 3.3 Secondary (descriptive, predictions recorded)

- **Rescoring of modes 1 and 2.** The two policies share the networks, so the rescored results must be equal seed by seed. The values with raw storage are 38 → 38 for mode 1 under all three rules, and for mode 2 34 → 32 under the diagonal and exact rules and 33 → 32 under QR (seeds 18 and 30).
- **Field comparison.**
  - (a) All 300 networks (modes 1 and 2 × three rules × 50 seeds) are bitwise identical, and the difference of the states is 0.
  - (b) The maximum span sine is at most 10⁻¹⁰. κ₂(G) of the raw pair is at most 273, so the rounding level is about 6×10⁻¹⁴.
  - (c) `op_rel_diff` is at most 10⁻⁹ for the exact and QR rules. Because of the absolute jitter of 1e-14 in the exact path, the leakage with raw storage was at most 4.7×10⁻¹¹. It is greater than 0 for the diagonal rule. Its size is expected to depend on the raw-pair correlation r (minimum 0.002, median 0.06, maximum 0.98); no number is predicted.
  - (d) No prediction.
- **Diagnostics of the full projected-storage ensemble.** Maximum ‖I − C‖₂ just before mode 3 at most 10⁻¹², maximum leakage at most 10⁻¹⁰.

### 3.4 Wording (fixed)

**If the gate passes, the diagonal rule follows rule 3, and the exact and QR rules follow rule 2** (brackets stand for the resulting values):

> "Re-running the projected-storage arm with its networks retained reproduced every committed eigenvalue bit for bit (450/450 cells). Scored on the same eight-layer graded quadrature, raw storage with the diagonal rule gave [x]/50 correct mode-3 results against [y]/50 for projected storage (seed-paired difference [d], 95 % CI [lo, hi]); for the exact and QR rules the two storage policies showed no detectable difference within the tested sample. The storage contrast is therefore not an artefact of scoring only one policy on the refined quadrature."

**Sentence for [omitted]** (regardless of the gate, from the field comparison):

> "The two storage policies share the mode-1 and mode-2 networks bit for bit ([n]/300 identical SHA-256 digests) and the mode-3 initial network. The two-dimensional span handed to mode 3 is the same to within a largest principal-angle sine of [s]; only the stored basis of that span differs. On the same input this changes the action of the diagonal rule by a median relative [op_med] and that of the exact and QR rules by at most [op_max]."

**For other results.**
- If the contrast of the diagonal rule changes to rule 2, it is reported as it is. The wording is "the storage contrast measured on the training quadrature is not resolved when both policies are scored on the refined quadrature", and limitation 3 is replaced by this sentence.
- Under rule 1, the result is reported as it is and no cause is assigned.
- If the exact or QR rule does not follow rule 2, this is reported as it is. For a basis-invariant projection, the difference between the stored bases is at the rounding level, so it is stated that the difference cannot be distinguished from chaotic amplification along the training path.

## 4. Execution

- **Environment.** dgx02, nvcr.io/nvidia/vllm:26.04-py3. The pinned code is the git archive of the commit that contains this document; provenance is passed by the environment variables `EIGEN_BENCHMARK_GIT_SHA` and `EIGEN_BENCHMARK_GIT_DIRTY=0`.
- **Order.** `p4_projected_rerun` (about 86 minutes, measured for P4-RAW) → `p4_adf_projected` (a few minutes) → `p4_policy_fields` (a few minutes). The queue is `docs/_out/p4proj_queue.sh` and its log is `p4proj_queue.log`.
- **Inputs needed on dgx02.** `p4_neural_records.jsonl`, `p4_neural_arms_records.jsonl`, `p4_reference.csv`, `p4_raw_records.jsonl`, `p4_params_raw.npz`. Checked on 2026-10-16: the SHA-256 digests agree on the two nodes.
- **Outputs** (`docs/_generated/data/paper2/`).
  - `p4_projected_rerun{.csv,_records.jsonl,_span_per_seed.csv}`, `manifest_p4_projected_rerun.json`, `p4_params_projected.npz` (outside the repository)
  - `p4_adf_neural_projected.csv`, `manifest_p4_adf_projected.json`
  - `p4_policy_fields.csv`, `manifest_p4_policy_fields.json`
- **Decisions.** On dgx01, `projected_stats` → `paperA_mlst_projected_stats.json`.

## 5. What does not change

The following do not change.
- The scoring rules
- The committed cells and their decisions on the training quadrature (P4-RAW, diagonal rule 33 → 19, rule 3)
- The decision files of the original and follow-up specifications

The records of the rerun are not used in the reliability tables. If the gate passes, they equal the committed records and there is nothing to change.
