# Cost and scoring of the acceptance checks: measurement specification (16 December 2026)

> Archive copy. Original: commit `ebfe358` (2026-12-16 18:39:58 +0900), extended in commit `e9c5627` (2026-12-16 19:32:40 +0900), SHA-256 `3f00677baf2315a5b86d822f0f5c35743577fe6107ea8ce989aa7205d1b72fff`. Only references to confidential correspondence and to material outside this archive were replaced by "[omitted]".

English version of `2026-12-16-mlst-r1-acceptance-costs.md`.

**Reason.** [Omitted.] The draft table included the lower-mode training only and reported the checks separately. In addition, the random-feature arm (f) and the classical baselines had been scored by the eigenvalue only, without the MAC.

**Measurements.** No training is involved.

1. `times`: the acceptance checks of P1 modes 1–3, namely the evaluation of the field and its curvature (256 points), the defect of the stored set (sequential arms only), the scoring of the eigenvalue error and the MAC (including the evaluation of 14 reference modes), and a second evaluation on a 512-point rule. Every family of the cost table is timed on the same single core with one thread; the median of 21 repetitions is reported.
2. `rescore`: the 600 solves of arm (f) (four feature counts, 50 seeds, three modes) and the raw-monomial solves of the cost table (8 and 10 degrees of freedom) are repeated and scored by the rule that includes the MAC.

**Use.** An attempt at mode k consists of the solves and the checks of modes 1 to k. It succeeds when every lower mode meets the benchmark criteria and mode k also meets ε; successes are counted from the joint outcomes of each seed. The attempt time is measured on a representative run, so the expected time is a plug-in estimate. The 512-point evaluation is timed but is not a success criterion. The basis for this is the re-evaluation on 1024 points of September 2026 (`p1_fp64_qcheck_*`), which changed the Rayleigh quotients of arms (b) and (b′) at modes 1–3 by at most 1.7×10⁻¹⁴ in relative terms.

**Decision.** None; the results are descriptive. If `rescore` changes any class, Tables 5, S3, 15, and S29 are corrected.

**Seen before.** One trial run on the host had been made (sequential arms 0.019, 0.024, and 0.028 s; other families 0.013–0.074 s per mode; smallest MAC 0.99997; no class changed). The values used are those of the committed code in the container, pinned to one core. A GPU job of another project was running during the measurement; the manifest records the load.

**Addition (same day).** An independent check pointed out that the classical P4 baselines had also been scored by the eigenvalue alone. `p4_baselines` scores the three baselines of Table 14 (modes 1 and 3: β = 3, 1410 degrees of freedom; mode 2: β = 1, 322 degrees of freedom) by the full rule including the MAC. The 1410-degree-of-freedom mesh supplies the reference shapes used in scoring, so the comparison uses modes 1–6 of a finer mesh (β = 3, n = 16, 5890 degrees of freedom). There is no decision; Table 14 is changed if a class changes. While the test was written, all three were seen to be correct, and the MAC values of the 1410-degree-of-freedom mesh were already part of the certification table (`reference_certification.csv`).
