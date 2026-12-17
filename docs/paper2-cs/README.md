# Dated specifications

These documents fixed the decision quantities, rules and predictions of the experiments. Each was
committed to the development repository at the time shown, before the data it describes were
generated. The one exception is the note of 26 August, which was written as a prediction but
committed only on 7 September, together with the data. There was no third-party registration: the
order of events rests on that commit history alone.

The originals were written in Korean, except the note of August, which is in English. The files here
(`-en.md`) are English versions; the SHA-256 digests at the end identify the Korean files. Code and
manifests cite the Korean file names: the English file has the same name with `-en` added.

| Document | Committed (KST) | What it fixed | Data already seen |
|---|---|---|---|
| `2026-07-31-p1-benchmark-specification-excerpt` | 2026-07-31 22:22 (`33dcd9f`) | P1 benchmark: formulations, initialization levels, run grid, scoring rules, seeds and budgets. Excerpt; Part B of the English version lists the later changes and additions | A four-seed pilot (Section S1 of the paper's Supplement); no benchmark data |
| `2026-08-26-precision-third-point-prediction` | 2026-09-07 11:47 (`2277727`) | Prediction of the mode at which weighted MGS fails in bfloat16. The runs did not support it | The float64 and float32 runs |
| `2026-10-14-mlst-prespecification` | 2026-10-14 17:10 (`c8db9fa`) | Frozen prefix with storage-time orthogonalization, its float32 version, changed bases of one span, P4 with raw storage, corner-graded quadrature | All data of July to September |
| `2026-10-15-mlst-followup-prespecification` | 2026-10-15 14:45 (`064260c`) | Float32 arithmetic of three realizations on identical inputs; exact projection on changed bases | Results of the experiments specified on 14 October |
| `2026-10-16-mlst-p4-projected-prespecification` | 2026-10-16 10:20 (`94b7f24`) | P4 with projected storage, rerun with its networks kept | The above |
| `2026-12-15-mlst-r1-prespecification` | 2026-12-15 17:54 (`9151950`) | Small stored correlations at three budgets, common float32 prefix, P4 with assigned correlations and a longer budget, CPU times. Six primary tests | The above; Section 8 lists what was used to choose levels |
| `2026-12-15-mlst-r1-prespecification-addendum` | 2026-12-15 18:23 (`005e10a`) | Exact rule at small correlations, float64 prefix, MAC on the refined quadrature. Secondary only | Part of the small-correlation data and one P4 cell |
| `2026-12-15-mlst-r1-prespecification-addendum2` | 2026-12-15 22:42 (`0a24555`) | P4 with denser training quadrature. Three primary tests | All results of the two documents above |
| `2026-12-16-mlst-r1-acceptance-costs` | 2026-12-16 18:39 (`ebfe358`); extended 2026-12-16 19:32 (`e9c5627`) | Times of the acceptance checks; scoring of arm (f) and of the classical baselines with the MAC. Measurement, no test | Trial runs |

References to confidential correspondence and to material outside this archive are replaced by
"[omitted]" in the files here; nothing else was changed. The English versions of the July and
October documents were prepared in December 2026; those of December were committed together with the
Korean texts.

Experiments without a document here were added after the primary data had been seen and are post hoc.
This includes the other additions of 26–28 August 2026: arm (b′), the float32 runs, modes 11–16,
and two further rules on P4.

## Korean originals

Not included here. Digest of each file as committed:

- `2026-07-31-benchmark-recompute-design.md`: `043cf113b99a1b650dde01812749bf78c9e85b2f65504a1e911f3b14fe08691b`
- `2026-10-14-mlst-prespecification.md`: `c2d51dbe1f8a4264cd52567101858fea22aa09791f3f3bb3f16bf4e9de36337a`
- `2026-10-15-mlst-followup-prespecification.md`: `68f1a35276b337cfd7b74bc09982a005124c5a93cd015203023258f8ce0bf596`
- `2026-10-16-mlst-p4-projected-prespecification.md`: `613af69396a2eba011130576aaf924711eeb230302f65bffca0350ebfd7b5c25`
- `2026-12-15-mlst-r1-prespecification.md`: `88e0ee428cd08e8112255cec2af4771a839e7aa9f1f4ca622ea8a03aca62d701`
- `2026-12-15-mlst-r1-prespecification-addendum.md`: `0cebd436db542b9116de7fb65587bb0f037fe540769ce9396a20a82c4f09ace3`
- `2026-12-15-mlst-r1-prespecification-addendum2.md`: `e111084f137ea86fca0aff62da92e9892d544bb9094b06db3c5cdcd361791a2c`
- `2026-12-16-mlst-r1-acceptance-costs.md`: `99f40e4f244074e11367e4361f206f35f1f0df135e1e47f332a13c9dfe50ed96`
