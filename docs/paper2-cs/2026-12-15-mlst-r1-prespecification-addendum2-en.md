# Specification of the first-revision computations, addendum 2 — P4 with a denser training quadrature

> Archive copy. Original: commit `0a24555` (2026-12-15 22:42:31 +0900), SHA-256 `92ed5679bc4326c2c350bd89d2f29a8e3c020ca833c4a7082d3f40d64e91133c`. Only references to confidential correspondence and to material outside this archive were replaced by "[omitted]".

Written 2026-12-15 | code `1422bd5` | main specification `2026-12-15-mlst-r1-prespecification.md` (`9151950`), addendum 1 (`005e10a`), results [omitted] (`5909b66`) | approved by the author on 2026-12-15 | Korean original `2026-12-15-mlst-r1-prespecification-addendum2.md` (same commit; the Korean version prevails)

**The six earlier primary tests and their decisions do not change.** This addendum uses a separate family of three tests.

## 1. Purpose

In the base P4 cell (projected storage, 1,200 training points), 17 of 50 seeds fail, and all 17 are under-integrated: the Rayleigh quotient R on a refined quadrature is at least 2.4 times its value on the training rule. This classification was made after the data were inspected. Here only the number of training points is increased fourfold and P4 is solved again from the start, to ask two questions.

1. Do the seeds lost to under-integration recover?
2. Does the effect of the storage policy recur with newly trained modes 1 and 2?

## 2. Results already seen when this was written

- All results of the main specification and of addendum 1.
- The fields of the 17 failed seeds (archived networks). Half of their strain energy lies in 0.2%–1.1% of the area, compared with about 25% in three successful seeds that were inspected. The energy is concentrated between quadrature points, mostly near the middle of a block. The largest gap between points is 0.077 with 1,200 points and 0.039 with 4,800 points; the full width at half maximum of the energy bands is 0.008–0.018 in the 17 seeds.
- Training on the new rules was only timed (200 iterations, no scoring).

## 3. Design

Only the training quadrature changes: 40² Gauss points per block (4,800 points) instead of 20² (1,200 points, committed). Projected storage is also run with 30² points (2,700 points). The network, initialization, seeds 0–49, Adam, learning-rate schedule, 4,000 iterations, double precision, and scoring rules are unchanged.

| Cell | Training points | Rule and storage for mode 3 |
|---|---|---|
| `n40_proj_diag` | 4,800 | diagonal, projected storage |
| `n40_raw_diag` | 4,800 | diagonal, raw storage |
| `n40_raw_exact` | 4,800 | Gram (regularized by 10⁻¹⁴), raw storage |
| `n40_basis_0.1` | 4,800 | diagonal, same span with the correlation set by α = 0.1 |
| `n30_proj_diag` | 2,700 | diagonal, projected storage |

- Modes 1 and 2 are trained anew on each rule (`p4_dense_prefix`, diagonal rule, raw storage). The four cells with 4,800 points share the same modes 1 and 2.
- The reference is the committed projected-storage cell (1,200 points, 33/50), taken from its bitwise-identical rerun `proj_diag_4k`.
- With an equal number of training points, the new code path reproduces modes 1 and 2 of the October run bit for bit (tested).

**Under-integration.** A run counts as under-integrated if R on **either** of two rules not used in training (eight-layer corner-graded, 97,200 points; uniform 80² per block, 19,200 points) exceeds the training-rule value by more than 5%. The number of seeds on which the two rules disagree is reported.

## 4. Primary tests (Holm, family of three, 0.05)

95% bootstrap intervals of the seed-paired differences and exact sign-flip tests. Rules 1, 2, and 3 are defined in the main specification.

| Primary test | Quantity (correct mode 3) | Prediction |
|---|---|---|
| R5_quadrature | projected storage + diagonal, 4,800 minus 1,200 points | rule 1 |
| R5_storage | diagonal rule with 4,800 points, raw minus projected storage | rule 3 |
| R5_assigned_r | 4,800 points, assigned correlation 0.1 minus projected storage | rule 3 |

## 5. Predictions

- Correct runs with projected storage: 34–46 with 2,700 points and at least 40 with 4,800. Because the bands are narrower than the gaps of the 4,800-point rule, under-integration may not disappear; at most 10 under-integrated runs are expected with 4,800 points.
- Modes 1 and 2 with 4,800 points: at least 42 correct each (38 and 34 with 1,200 points).
- The seeds lost under raw storage have larger r than the seeds that are kept: AUC at least 0.95, boundary between 0.04 and 0.08.
- Raw storage with the Gram rule differs from projected storage with the diagonal rule by at most 3 correct runs.
- With the assigned correlation 0.1, at most 3 runs are correct, and at least 90% of the seeds solved with projected storage end in the stored span (f ≥ 1/2).

## 6. Wording by outcome

- If R5_quadrature follows rule 1: "increasing the fixed training rule from 1,200 to 4,800 points raises the success of projected storage from 33 to X of 50." If rule 2: only the diagnosis of under-integration is stated, not that more points remove it. If rule 3: the number of training points is not named as the cause.
- If R5_storage follows rule 3: "the storage-policy loss recurs with independently trained lower modes and a denser training rule." If rule 2: the loss with natural pairs is stated for the original rule only.
- If R5_assigned_r follows rule 3: "the response to the assigned correlation recurs with the denser rule." If rule 2: it is stated that the response did not recur with 4,800 points.
- The 4,800-point results do not replace the original P4 table; both are reported.
- Predictions that fail are reported as failed.

## 7. Secondary analyses

Counts without the convergence gate and the sensitivity over 16 convergence settings; the three kinds of failure (under-integration, occupation of the stored span, other); the distribution and boundary of r; eigenvalues and MAC on the two refined rules; the smallest area that carries half of the strain energy (`p4_energy_spread`). These are reported as unadjusted.

## 8. Execution

- Pinned code (`git archive` of the commit that contains this document), the same container, two nodes.
- dgx01: modes 1 and 2 with 4,800 points → `n40_raw_diag` → `n40_proj_diag`. dgx02: modes 1 and 2 with 2,700 points → `n30_proj_diag` → (after receiving the 4,800-point modes 1 and 2 from dgx01) `n40_raw_exact` → `n40_basis_0.1`. Then `p4_dense_fine` and `p4_energy_spread` on dgx01.
- Expected duration about 2.5 hours (about 4.7 GPU hours in total). No seed is excluded or rerun. If a step is interrupted, it is repeated from the start with the same pinned code, and this is recorded.
- Outputs: `p4_r1_n40_*`, `p4_r1_n30_*`, `p4_r1_dense_fine.csv`, `p4_r1_energy_spread.csv`, and the decisions `paperA_r1_dense_stats.json`. The networks `p4_params_r1_n*.npz` stay outside the repository.

## 9. Out of scope

Resampled quadrature is [omitted] neither tested nor claimed here.
