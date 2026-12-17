# Third precision point: prediction recorded before the run (2026-08-26)

> Archive copy; the text is unchanged. The date in the title is the one written in the note. The note was first committed on 7 September 2026 (commit `2277727`, 11:47:21 +0900), together with
> the data of 26–28 August, so the commit history does not show that it preceded the runs. SHA-256 `19b17af5017f14d52b2c6267ceff50c225d100c8c31a7b6a37d6d934cee1ec31`.

This file is written **before** the bfloat16 runs are executed. It records what the criterion
predicts, so that the outcome can be read as a test rather than as a description.

## 1. What is not possible, and why

**float16 is excluded by range, not by the criterion.** The reported eigenvalue of P1 mode 8
is Λ = 3.08e5 and of mode 10 is 7.93e5, both above the float16 maximum of 65504. The Rayleigh
quotient itself is unrepresentable at those modes, so a float16 run would fail for a reason
unrelated to deflation. Modes 1–5 (Λ ≤ 3.99e4) are representable, but see below.

**The Gram route cannot be run at either reduced precision on this machine.** PyTorch 2.12
provides no factorization at float16 or bfloat16, on CPU or on CUDA:

| operation | float16 | bfloat16 |
|---|---|---|
| `torch.linalg.solve` (CUDA) | `lu_factor_cusolver` not implemented | not implemented |
| `torch.linalg.solve` (CPU) | `lu_cpu` not implemented | not implemented |
| `torch.linalg.cholesky` (CPU) | not implemented | not implemented |
| `torch.linalg.eigvalsh` (CPU/CUDA) | not implemented | not implemented |
| `matmul` | available | available |

Arm (b) is defined by a normal-equation solve, so it has no implementation at these
precisions. Arm (b′) uses inner products and scaling only, so it does. A two-arm comparison
at a third precision is therefore not available without replacing the linear solver with a
hand-written one, which would break the like-for-like basis of the fp64/fp32 comparison. The
asymmetry is itself a result and is reported as one.

## 2. What is run

Arm (b′) alone, bfloat16, P1 modes 1–10, 50 seeds, 4000 iterations, I0, fixed Gauss — the
same configuration as the fp64 and fp32 grids. Arm (b) is attempted at bfloat16 as well, so
that its failure is recorded as data rather than asserted in prose.

Spectral diagnostics are computed on a float64 copy of the stored span, because the library
provides no symmetric eigensolver at bfloat16. The orthonormalization itself runs at the
working precision; only the measurement is upcast. The fp32 and fp64 diagnostics keep their
existing convention (measured in the working precision), and the convention actually used is
recorded per row in a `measure_dtype` column.

## 3. The prediction

The orthonormalized route's accuracy is governed by the orthonormality defect of the basis it
uses, which scales as ε·κ₂(Φ) = ε·√κ₂(G). The measured fp32 defects give the problem-specific
constant c(k) = defect/ε directly:

| stored set k | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| defect at fp32 | 6.0e-8 | 6.3e-7 | 3.0e-6 | 7.4e-6 | 3.7e-5 | 1.05e-4 | 3.0e-4 |
| c(k) = defect/ε_fp32 | 0.5 | 5.3 | 25 | 62 | 308 | 882 | 2500 |

With ε_bf16 = 7.81e-3 as reported by `torch.finfo`, the predicted defect is ε_bf16·c(k):

| stored set k | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| predicted defect at bf16 | 0.004 | 0.04 | 0.20 | 0.48 | 2.4 | 6.9 |

**Prediction.** The defect reaches order unity at k ≈ 4–5. Arm (b′) at bfloat16 should
therefore hold through approximately mode 4–5 and fail from mode 5–6 onward, that is, about
one to two modes shallower than at float32, where it held through mode 5 and failed from
mode 6. Arm (b) should not run at all.

**What would falsify it.** Arm (b′) holding to mode 8 or beyond at bfloat16, or failing at
mode 2–3, would put the observed breakdown outside the range the defect scaling predicts. A
uniform failure at mode 1 would mean the optimizer, not the deflation algebra, is the binding
constraint at this precision, and the run would carry no information about the criterion;
that outcome is reported as such rather than as a confirmation.

## 4. Status of the criterion after this run

Even if the prediction holds, the criterion κ₂(G)·u will have been tested at two precisions
for the Gram route (fp64, fp32) and the defect scaling ε·κ₂(Φ) at three for the
orthonormalized route (fp64, fp32, bf16). The precision axis therefore has two points for one
route and three for the other, and the claim is worded to say exactly that.
