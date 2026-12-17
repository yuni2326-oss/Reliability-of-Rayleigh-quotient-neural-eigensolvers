# Addendum 1 to the first-revision prespecification — exact-rule control, float64 prefix, MAC on the refined quadrature

> Archive copy. Original: commit `005e10a` (2026-12-15 18:23:15 +0900), SHA-256 `4a02655c29f3b99e497148c47bf48057baec2c6e5674cbda0c8170911a592c99`. The text is unchanged.

Written 2026-12-15 | Code `ff8434c` | Main prespecification `2026-12-15-mlst-r1-prespecification-en.md` (commit `9151950`) | Basis: a revision plan supplied by the author on 2026-12-15 | English version of `2026-12-15-mlst-r1-prespecification-addendum.md`; the Korean version prevails if the two differ

**The six primary tests and their family in the main prespecification are unchanged. Everything added here is secondary.**

**Results already seen at the time of writing.** All E-R1 cells at 1,000 iterations; the E-R1 cells at 4,000 iterations with α ≤ 10⁻³ (50, 50, 50, 50, 49, and 41 of 50 correct); P4 at α = 0.03 (33/50). No result of E-R2 (common prefix or RF) and no other P4 cell had been seen.

## 1. Exact-rule control (`p1_small_r_exact`)

On the same mixed bases as E-R1, mode 3 is trained with exact projection at α ∈ {10⁻³, 10⁻²} for 4,000 and 20,000 iterations, 50 seeds. Gate: the cell at 4,000 iterations and α = 0.01 matches the committed `p1_basis_exact` records bit for bit in all 50 seeds.

**Prediction.** 50/50 in all four cells. Otherwise the losses of the diagonal rule are not attributed to the stored basis alone.

**Conditional cells.** Only if α = 10⁻⁵ at 20,000 iterations has at least two fewer correct seeds than r = 0 are α = 10⁻⁶ and 10⁻⁷ run at 20,000 iterations (`p1_small_r_tiny`). Otherwise smaller correlations are treated as indistinguishable from r = 0 and are not run.

## 2. Float32 mode 6 from a float64 prefix (`fp32_prefix64`)

The common prefix of E-R2 is the output of one of the compared realizations, the float32 weighted-MGS run. The comparison is repeated from a prefix that belongs to none of them.

- **Prefix.** Raw outputs of modes 3–5 trained in float64 with exact projection from the archived raw pair (modes 1–2). Gate: modes 3–5 match the committed `b_frozen` records bit for bit (150/150). In those records, mode 5 of seed 40 meets the accuracy criteria (MAC 0.993, e_λ 1.7%) but not the convergence criterion. Results are therefore reported for all 50 seeds and for the seeds in which all five modes also converged.
- **A.** The raw set is cast to float32 and given to the Gram route, one-pass and two-pass storage orthogonalization, and weighted MGS.
- **B (negative control).** The same span is mass-orthonormalized in float64, cast to float32, and given to the Gram, diagonal, and weighted-MGS rules. With a well-conditioned stored set, the three should agree.
- With the terminal raw output of each A arm as the candidate, the arithmetic errors on identical inputs are measured relative to both the remainder norm and the candidate norm.

**Predictions.** A falls in the ranges of E-R2: Gram at most 15, one pass 20–42, weighted MGS at least 40, two passes at least 44. In B, all three rules reach at least 44 and differ by at most three.

**Wording.** If the ordering in A equals that of E-R2: "the ordering does not depend on the precision in which the prefix was computed." If differences are absent only in B: "the differences arise from the conditioning of the raw stored set." If B also shows differences, they are not explained by the conditioning of the stored set alone.

## 3. Eigenvalue and MAC on the refined quadrature (`p4_refined_mac`)

The October rescoring replaced only the eigenvalue by its value on the eight-layer graded quadrature. Here the archived networks of both storage policies (three rules, modes 1–3) and the new P4 cells are evaluated on that quadrature for both the eigenvalue and the MAC. No training is involved.

**Prediction.** For cells that are correct on the training quadrature, the MAC changes by less than 0.01, and the diagonal-rule success counts at mode 3 equal those of the eigenvalue-only rescoring (raw 19, projected 32).

## 4. Reanalysis of existing arrays (post hoc)

- `fixed_input_audit`: the errors of the committed float32 identical-input test are also divided by the candidate norm (modes 2–10). The three routes share one denominator per seed, so the paired log differences are unchanged by construction.
- `gate_grid_from`: the primary contrasts are recounted for e_λ {1, 2, 5, 10%} × MAC {0.80, 0.85, 0.90, 0.95, 0.99}, with and without the convergence gate. The scoring criteria themselves do not change.

## 5. CPU times

The P1 row of the cost table uses the curriculum arm. That arm is timed under the same CPU conditions (`cpu_times_curriculum`).

## 6. Handling rules for all runs

No seed is excluded or rerun. Non-finite values are non-converged, as in the code. If a run is interrupted, it is restarted from the beginning with the same pinned code, and this is recorded.

## 7. Execution

After the main queue, on node 1: `p1_small_r_exact`, `fp32_prefix64`, `p1_small_r_tiny` if triggered, `p4_relevel`, `p4_refined_mac`, `cpu_times_curriculum`. About 45 GPU-minutes.
