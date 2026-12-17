# Reliability of Rayleigh-quotient neural eigensolvers: stored-mode orthogonality, numerical precision, and verification

Code and data for the benchmark study. This repository is the computational artifact: the
solver package, the results it produced, the dated specifications of the experiments, and the
regression suite that checks code and results against each other.

## What is in here

```
eigen_benchmark/
  problems/    P1 cantilever beam, P2 annular plate, P3 rotational-spring interface,
               P4 L-shaped elasticity — each defines one weak form and nothing else
  bases/       classical trial spaces (B-spline, Legendre, Chebyshev, monomial, Hermite FEM)
  neural/      Rayleigh-quotient solvers, the sequential deflation arms, storage policies,
               span diagnostics
  drivers/     one entry point per experiment; each writes a CSV and a JSON manifest
  render/      turns the committed results into tables and figures
  tests/       the regression suite

docs/paper2-cs/                 dated specifications of the experiments (English versions) and
                                their index

docs/_generated/data/paper2/    result tables (CSV), per-seed records (JSONL), stored mode
                                shapes and arrays (NPZ), decision files and manifests (JSON)
docs/_generated/fig/paper2/     the figures, regenerated from the same files
```

Each run writes a `manifest_*.json` carrying the git SHA, timestamp, library versions and
platform; a driver that writes several tables has one manifest for all of them. A few tables only
re-aggregate committed files and have no manifest of their own. The git SHAs are those of the
development repository, not of this one. Where a run stores per-seed mode
shapes (`*_shapes.npz`), its cells can be re-scored without re-solving.

## Storage-policy and verification controls

`eigen_benchmark/drivers/run_paperA_mlst.py` holds the controls added after the primary grid.
Each one had its decision quantities and predictions fixed in a dated document before its own
data were generated (`docs/paper2-cs/2026-10-*`).

| entry point | what it runs |
|---|---|
| `p1_rf`, `p1_basis`, `p1_basis_exact` | P1 mode 3 on a frozen mode-1/2 prefix: raw storage with diagonal subtraction, storage-time orthogonalization, exact projection, and basis changes of the same stored span |
| `p1_rf_fp32`, `p1_fp32_fixed_span` | storage-time orthogonalization in float32, and three float32 realizations of one projector applied to identical inputs |
| `p4_raw`, `p4_projected_rerun` | P4 modes 1–3 under raw and projected storage for the diagonal, Gram and weighted-MGS rules |
| `p4_adf`, `p4_adf_projected` | corner-graded quadrature (0, 4 and 8 layers) for the reference modes and for both storage policies |
| `p4_policy_fields` | field-level comparison of what the two storage policies hand to mode 3 |
| `stats`, `followup_stats`, `projected_stats` | the pre-specified decisions (seed-paired bootstrap), written to `paperA_mlst_*stats.json` |

Audits added after those data were seen (`drivers/paperA_mlst_audit.py`,
`drivers/paperA_mlst_v3_checks.py`, `p4_policy_posthoc` and `projected_posthoc`) re-read or
re-evaluate committed results. Their outputs are written to separate files and do not overwrite
a pre-specified decision.

`p4_params_raw.npz` and `p4_params_projected.npz` (about 44 MB each) hold the trained P4
networks of the two storage policies: float64 parameters for the three rules, modes 1–3 and 50
seeds, keyed `<rule>_m<mode>_<parameter>`. `p4_adf`, `p4_adf_projected`, `p4_policy_fields` and
`p4_policy_posthoc` re-evaluate them; `p4_policy_fields.csv` records the SHA-256 digest of every
mode-1 and mode-2 network. `p4_raw` and `p4_projected_rerun` regenerate them (GPU, about 1.5
hours each). P4 training is deterministic: in the recorded environment the projected-storage
rerun reproduced every committed eigenvalue bit for bit.

## Experiments of December 2026

`eigen_benchmark/drivers/run_paperA_r1.py` holds the second set of controls. Nine primary tests,
in two families with Holm adjustment, were fixed in `docs/paper2-cs/2026-12-15-*` before their
own data were generated; everything else in this section is secondary or descriptive.

| entry point | what it runs |
|---|---|
| `p1_small_r`, `p1_small_r_exact` | P1 mode 3 on a fixed stored span whose two basis vectors have an assigned correlation: the diagonal rule from 0 to 10⁻² at 1,000, 4,000 and 20,000 iterations (and 0.05 at 1,000), the exact rule at 10⁻³ and 10⁻² as a control |
| `fp32_prefix`, `fp32_prefix64` | mode 6 in float32 from one common set of five stored modes, computed in float32 or in float64, under four realizations of the projection |
| `fp32_rf` | storage-time orthogonalization in float32 with one pass and with two, through mode 10 |
| `p1_history`, `fp32_gram_history` | reruns of committed cells that keep the tail of the training history, for the sensitivity to the convergence rule |
| `p4_cells`, `p4_dense_prefix` | P4 mode 3 with assigned correlations, with a fivefold budget, and with 2,700 or 4,800 instead of 1,200 training points |
| `p4_relevel`, `p4_refined_mac`, `p4_dense_fine`, `p4_energy_spread` | re-evaluation of trained P4 networks on refined quadratures; no training |
| `cpu_times`, `cpu_times_curriculum` | training, classical solves and acceptance checks on one CPU core |
| `stats`, `dense_stats` | the primary tests, written to `paperA_r1_stats.json` and `paperA_r1_dense_stats.json` |
| `posthoc` | analyses written after the data were seen, in `paperA_r1_posthoc.json` |

Three further drivers belong to this set:

- `paperA_r1_acceptance` times the checks that accept a run, for the trained, random-feature and
  classical solvers alike, and combines them with the seed-wise successes into expected times
  (`paperA_r1_costs.json`). It also scores the random-feature arm and the classical baselines by
  the full rule including the MAC; they had been scored by the eigenvalue alone, and no class
  changed.
- `paperA_r1_reruns` trains every arm that had been run only once a second time and compares the
  records bit by bit.
- `paperA_r1_reanalysis` re-aggregates committed results after the fact. It trains nothing.

The 17 files `p4_params_r1_*.npz` hold the trained networks of the December P4 cells (float64, 50
seeds): mode 3 in 15 of them, modes 1 and 2 in the two `*_prefix` files. A manifest that calls a
network file "not in the repository" refers to the development repository; here the files are
included.

## Running it

```bash
pip install numpy scipy mpmath matplotlib pytest    # classical results, tables, figures
pip install torch                                   # neural arms only

PYTHONPATH=. python -m pytest eigen_benchmark/tests -q
```

The suite runs against the committed data and needs no GPU. Checks that need a GPU, PyTorch or the
manuscript (not included here) are skipped when these are missing, and each skip says why. With a
GPU, the suite also trains several networks and takes correspondingly longer.

Regenerating results, rather than checking them:

```bash
PYTHONPATH=. python -m eigen_benchmark.drivers.run_p1     # classical, seconds
PYTHONPATH=. python -m eigen_benchmark.drivers.run_p3     # mpmath root-finding, ~20 min
PYTHONPATH=. python -m eigen_benchmark.drivers.run_p1_neural   # GPU, hours
PYTHONPATH=. python -c "from eigen_benchmark.drivers import run_paperA_mlst as ml; ml.p4_raw()"   # GPU, ~1.5 h
PYTHONPATH=. python -c "from eigen_benchmark.drivers import run_paperA_mlst as ml; ml.stats(); ml.followup_stats(); ml.projected_stats()"   # decisions, seconds
PYTHONPATH=. python -c "from eigen_benchmark.drivers import run_paperA_r1 as r1; r1.stats(); r1.posthoc(); r1.dense_stats()"   # December decisions, seconds
PYTHONPATH=. python -m eigen_benchmark.drivers.paperA_r1_acceptance costs    # expected times from committed records, seconds
```

Tables and figures:

```bash
PYTHONPATH=. python -m eigen_benchmark.drivers.render_paper      # figures fig2–fig7 of the original benchmark
PYTHONPATH=. python -c "from eigen_benchmark.render import inject; print('\n\n'.join(inject.render_all().values()))"   # its tables (redraws the figures, too)
PYTHONPATH=. python -m eigen_benchmark.render.tables_r1          # tables of the December experiments and of the costs
PYTHONPATH=. python -m eigen_benchmark.render.figures_r1         # the data figures of the paper at 600 dpi (r1_fig2–r1_fig7)
```

`tables_r1` prints each table under its number in the paper ("S" for the supplement). Several
tables check the data behind them and stop on a mismatch. The figure files keep the numbers of a
draft:

| file | figure in the paper |
|---|---|
| `fig1_benchmark_problems` | Figure 1 |
| `r1_fig3_mode_reliability` | Figure 2 |
| `r1_fig4_small_r` | Figure 3 |
| `r1_fig5_conditioning`, `r1_fig7_accuracy_cost`, `r1_fig6_rank`, `r1_fig2_error_vs_dof` | Figures S1, S2, S3 and S4 |

## Precision

Classical solves and references run at float64, with mpmath at dps = 50 where a root-finding
step needs it. The reduced-precision study deliberately runs the projection arms at float32
and bfloat16. The name of a file (`fp32`, `bf16`) and, where present, the `dtype` entry of its
manifest give the working precision of a run; the general `precision` entry of a manifest only
states the default of the package.

## Environment the committed artifacts came from

| | |
|---|---|
| CPU | 10× Cortex-X925 + 10× Cortex-A725, aarch64 |
| GPU | NVIDIA GB10 (neural arms only) |
| Python | 3.12.3 |
| NumPy / SciPy / mpmath | 2.1.0 or 2.5.0 / 1.17.1 or 1.18.0 / 1.3.0 |
| PyTorch | 2.12.0a0+0291f960b6.nv26.04.48445190, CUDA 13.2 |
| Container | `nvcr.io/nvidia/vllm:26.04-py3`, digest `sha256:98494fdaea68ad892c107180b0be41c99caa3c77683175becc4e202b2cb75b27` |

The container is that of the GPU runs of October and December 2026. The earlier neural runs recorded
the same PyTorch, CUDA, NumPy and SciPy builds (`environment_gpu.json`) but not the image.

Two NumPy/SciPy combinations appear because two environments were used side by side: the
classical and reference runs used a host Python environment (NumPy 2.5.0 / SciPy 1.18.0), and the
neural runs and most later analyses used the GPU container (NumPy 2.1.0 / SciPy 1.17.1). One
verification rerun used the host environment with NumPy 2.5.1. Each manifest records which
combination produced its artifact, and the suite runs against the committed data under either of
the first two.

Regenerating a result under the other combination is not bitwise. Rows built on
well-conditioned bases (B-spline, Legendre, Chebyshev, Hermite elements) agree to about 1e-8
relative. Rows at the fp64 conditioning limit (the monomial bases, the orthonormalized bases
and the split-domain enrichment at N = 12) can change in their condition numbers, eigenvalue
digits, Cholesky outcome and whether e_λ ≤ 0.05. With the raw monomials at N = 12, for instance,
the factorization of the P1 mass matrix in `p1_conditioning.csv` fails under NumPy 2.5.0 / SciPy
1.18.0 and succeeds under NumPy 2.1.0 / SciPy 1.17.1, whereas the P3 eigensolve in
`p3_basis_study.csv` does the opposite.

## What has been reproduced

On the recorded platform, every arm of the main comparison (4,000 iterations, fixed quadrature)
was trained at least twice with identical settings.

- Every arm except (e) gave the recorded class in every seed and the recorded eigenvalue error bit
  for bit, apart from differences below 4e-15 in 600 float64 results of the sequential arms, where
  the last digit of the reference eigenvalue differed.
- The shared-trunk arm (e) reproduces its records only when the order of computations in the
  process is the same. Two runs that differ in this order agree in 198 of 300 classes.
- The runs with 20,000 iterations, with short budgets or with Monte Carlo quadrature, and the new
  cells of December 2026, were trained once. So were some other cells with 4,000 iterations and
  fixed quadrature: storage-time orthogonalization in float64 at modes 4–10, the changed bases at
  α = 0.05, 0.25 and 1 (0.25 for the exact rule), P4 with raw storage and weighted MGS at mode 3, the
  initialization levels I1, I2, I3 and I5 of arms (a′) and (b) (except arm (a′) at mode 3 from I1, I3
  and I5), and the ablations of arms (d) and (e). No agreement after retraining is claimed for any of
  these.

Bitwise agreement on other hardware or library versions is not expected; see above.

## License

See `LICENSE`.
