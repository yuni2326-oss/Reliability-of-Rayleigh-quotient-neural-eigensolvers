"""승인 검사의 비용과 채점 — 실행 하나를 받아들이는 데 필요한 검사의 시간을 재고, 고유값만으로 채점했던 갈래를 다시 채점한다. 학습은 없다.

2026-12-16에 두 가지를 바로잡았다. 사슬 비용에는 승인 검사 시간이 들어 있지 않았고, 고정 무작위 특징 (f)와 고전
기준선은 MAC 없이 고유값만으로 채점돼 있었다.

- `times`   P1의 검사(장 평가, 저장 집합 결손, 고유값·MAC 채점, 512점 재평가)를 비용표의 계열마다 같은 코어·같은 연산으로 잰다
            → `r1_acceptance_times.csv`. 저장 집합이 있는 계열은 순차 갈래뿐이므로 결손 검사는 거기서만 잰다.
- `rescore` (f)의 600건과 비용표의 단항식 기저를 같은 시드·같은 설정으로 다시 풀어 MAC까지 보는 규칙으로 채점한다
            → `r1_acceptance_rescore.json`. 커밋된 기록은 바꾸지 않는다.
- `p4_baselines` 비용 비교에 쓴 P4 고전 기준선 셋을 더 조밀한 격자의 모드 모양과 견줘 같은 규칙으로 채점한다 → `r1_p4_baseline_shapes.json`.
- `costs`   위 시간표와 커밋된 시도 시간, 시드별 결합 성공 수를 합친 비용표의 값 → `paperA_r1_costs.json`.

    python -m eigen_benchmark.drivers.paperA_r1_acceptance times      # torch가 있는 환경, 코어 하나에 고정
    python -m eigen_benchmark.drivers.paperA_r1_acceptance rescore costs    # (f)의 원래 환경(호스트 numpy)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from .. import metrics as mt
from ..bases.monomial import MonomialBasis
from ..neural.pielm import _features, solve_pielm
from ..problems import p1_beam as p1
from ..quadrature import gauss_legendre
from . import manifest
from . import run_paperA_mlst as ml

MODES, FEATS, DOFS, N_REF, SCALE = (1, 2, 3), (20, 40, 80, 160), (8, 10), 14, 3.0
PRESPEC = "2026-12-16-mlst-r1-acceptance-costs.md"


def _score(phi, lam: float, target: int, x, w) -> dict:
    """기준 모드 14개의 평가까지 포함한 채점 — 순차 갈래의 `sequential.classify_stage`와 같은 연산이다."""
    ref = np.stack([p1.analytic_mode(x, n) for n in range(1, N_REF + 1)], axis=1)
    return mt.classify(phi, lam, ref, p1.beta_roots(N_REF) ** 4, target=target, converged=True, M=np.diag(w))


def _coefficients(dof: int):
    b = MonomialBasis(dof)
    out = p1.solve(b, n_q=16, n_modes=6)
    return (lambda x: (b.eval(x), b.d2(x))), out["vec"], out["Lam"]


def _random_features(nf: int, seed: int):
    out = solve_pielm(nf, n_modes=3, seed=seed)
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-SCALE, SCALE, nf), rng.uniform(-SCALE, SCALE, nf)                 # `solve_pielm`이 뽑은 것과 같다
    return (lambda x: _features(x, a, b)[::2]), out["vec"], out["Lam"]


def rescore(outdir=None, seeds=range(ml.N_SEEDS)) -> dict:
    """MAC까지 보는 규칙의 분류가 기록과 같은가."""
    d = manifest.ensure_outdir(outdir)
    x, w = gauss_legendre(256, 0.0, 1.0)
    old = {(r["arm"], int(r["mode"]), int(r["seed"])): r for r in ml._load(d if os.path.exists(os.path.join(d, "p1_neural_pielm_records.jsonl")) else
                                                                        manifest.DEFAULT_OUTDIR, "p1_neural_pielm_records.jsonl")}
    ref = p1.beta_roots(3) ** 4
    n = same = bits = 0
    low, gap = 1.0, 0.0
    for nf in FEATS:
        for s in seeds:
            fields, vec, lam = _random_features(nf, int(s))
            P = fields(x)[0]
            for m in MODES:
                c, r = _score(vec[:, m - 1] @ P, float(lam[m - 1]), m, x, w), old[(f"f_eig_pielm(nf={nf})", m, int(s))]
                e = abs(float(lam[m - 1]) - ref[m - 1]) / ref[m - 1]
                n, same, bits = n + 1, same + int(c["outcome"] == r["outcome"]), bits + int(e == float(r["e_lam"]))
                low, gap = min(low, float(c["mac"])), max(gap, abs(e - float(r["e_lam"])))
    mono = {}
    for dof in DOFS:
        fields, vec, lam = _coefficients(dof)
        P = fields(x)[0]
        cc = [_score(vec[:, m - 1] @ P, float(lam[m - 1]), m, x, w) for m in MODES]
        mono[str(dof)] = {"outcomes": [c["outcome"] for c in cc], "min_mac": min(float(c["mac"]) for c in cc)}
    return {"random_features": {"n": n, "same_class": same, "bit_identical_e_lam": bits, "min_mac": low, "max_relative_difference_in_lambda": gap},
            "monomial": mono}


P4_BASELINES, P4_FINE = ((1, 3.0, 8), (2, 1.0, 4), (3, 3.0, 8)), (3.0, 16)                  # 표 14의 (모드, 등급, n)과 견줄 격자


def p4_baselines(outdir=None) -> dict:
    """비용 비교에 쓴 P4의 고전 기준선을 MAC까지 보는 규칙으로 채점한다 — 기준 모양은 자기 격자보다 조밀한 n = 16의 모드 1–6이다."""
    from ..problems import p4_lshape as p4
    from .run_reference_certification import _p4_points
    d = manifest.ensure_outdir(outdir)
    lam = {int(r["mode"]): float(r["lambda_extrapolated"]) for r in manifest.read_csv(os.path.join(d, "p4_reference.csv"))}
    pts, w = _p4_points()
    W = np.diag(np.concatenate([w, w]))
    shape = lambda res, m: np.asarray(p4.mode_at(res, m, pts)).T.ravel()                  # noqa: E731
    fine = p4.solve(P4_FINE[1], beta=P4_FINE[0], n_modes=6)
    ref = np.stack([shape(fine, m) for m in range(1, 7)], axis=1)
    rows = []
    for mode, beta, n in P4_BASELINES:
        res = p4.solve(n, beta=beta, n_modes=6)
        c = mt.classify(shape(res, mode), float(np.sort(res["Lam"])[mode - 1]), ref, np.array([lam[m] for m in range(1, 7)]), target=mode, converged=True, M=W)
        rows.append({"mode": mode, "beta": beta, "n_dof": len(res["free_dofs"]), "outcome": c["outcome"], "mac": float(c["mac"]), "e_lam": float(c["e_lam"])})
    return {"rows": rows, "reference_n_dof": len(fine["free_dofs"]), "min_mac": min(r["mac"] for r in rows)}


def times(outdir=None, reps: int = 21, threads: int = 1, quick: bool = False) -> dict:
    """승인 검사의 시간. 망과 계수의 값은 시간에 영향을 주지 않으므로 순차 갈래와 (d)는 초기 망으로 잰다."""
    import torch
    from ..neural import core, deflation as df
    from ..neural import sequential as sq
    from ..neural.net import EnsembleMLP
    d, launch = manifest.ensure_outdir(outdir), manifest.launch_provenance()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(threads))
    reps = 2 if quick else reps
    rows = []

    def add(family, mode, item, fn):
        ts = []
        for _ in range(reps + 1):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        ts = sorted(ts[1:])                                                              # 첫 호출은 준비 시간이 섞여 뺀다
        rows.append({"family": family, "mode": mode, "item": item, "reps": reps, "threads": int(threads), "seconds_median": float(np.median(ts)),
                     "seconds_min": ts[0], "seconds_max": ts[-1]})

    # 저장 집합이 있는 순차 갈래 — `run_paperA_r1.cpu_times`의 검사와 같다
    nets = [EnsembleMLP(1, seed=k, device="cpu") for k in range(9)]
    (x1, w1), (x2, w2) = core.gauss_nodes(256, "cpu"), core.gauss_nodes(512, "cpu")
    x1n, w1n, x2n, w2n = (a.numpy() for a in (x1, w1, x2, w2))
    exact = df.ProjectionExact()
    with torch.no_grad():
        state = lambda e, x: tuple(t[0] for t in core.eval_phi(e, x))                    # noqa: E731
        kept = [state(e, x1) for e in nets[:3]]
        for k in MODES:
            P, PD = (torch.stack([s[i] for s in kept[:k]]) for i in (0, 1))

            def field():
                f, f2 = state(nets[k - 1], x1)
                return exact.apply(f, f2, P[:k - 1], PD[:k - 1], w1)[:2] if k > 1 else (f, f2)

            def second():
                A = [state(e, x2) for e in nets[:k]]
                f, f2 = A[-1]
                if k > 1:
                    f, f2, _ = exact.apply(f, f2, torch.stack([a for a, _ in A[:-1]]), torch.stack([b for _, b in A[:-1]]), w2)
                return float(core.rayleigh(f, f2, w2))

            f, f2 = field()
            lam = np.array([float(core.rayleigh(f, f2, w1)) ** 0.25])
            add("sequential", k, "check_field", field)
            add("sequential", k, "check_defect", lambda: sq.diagonal_operator_gap(P, w1))
            add("sequential", k, "check_score", lambda: sq.classify_stage(f.numpy()[None], lam, target=k, xs=x1n, wq=w1n))
            add("sequential", k, "check_second_rule", second)

        # 망 아홉 개의 선형 결합인 (d)
        c9 = torch.linspace(0.1, 1.0, 9)

        def combine(x):
            S = [state(e, x) for e in nets]
            return tuple(torch.einsum("i,in->n", c9, torch.stack([s[i] for s in S])) for i in (0, 1))

        for k in MODES:
            f, f2 = combine(x1)
            lam = float(core.rayleigh(f, f2, w1))
            add("separate_nets", k, "check_field", lambda: combine(x1))
            add("separate_nets", k, "check_score", lambda: _score(f.numpy(), lam, k, x1n, w1n))
            add("separate_nets", k, "check_second_rule", lambda: float(core.rayleigh(*combine(x2), w2)))

    # 한 번의 풀이가 모든 모드를 주는 두 계열
    for family, (fields, vec, lam) in {**{f"monomial_{n}": _coefficients(n) for n in DOFS}, **{f"random_features_{n}": _random_features(n, 0) for n in FEATS}}.items():
        for k in MODES:
            v = vec[:, k - 1]

            def field(x=x1n):
                a, b = fields(x)
                return v @ a, v @ b

            def second():
                f, f2 = field(x2n)
                return float((w2n * f2 ** 2).sum() / (w2n * f ** 2).sum())

            phi = field()[0]
            add(family, k, "check_field", field)
            add(family, k, "check_score", lambda: _score(phi, float(lam[k - 1]), k, x1n, w1n))
            add(family, k, "check_second_rule", second)
    manifest.write_csv(os.path.join(d, "r1_acceptance_times.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_r1_acceptance_times.json"), manifest.build({
        "driver": "paperA_r1_acceptance.times", "launch": launch, "quick": bool(quick), "reps": reps, "threads": int(threads),
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "load_average": list(os.getloadavg()), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "checks": "check_field = evaluate the field and its curvature at 256 nodes (and deflate); check_defect = ||I - C||_2 of the stored set; check_score = "
                  "eigenvalue error and MAC against 14 reference modes, including their evaluation; check_second_rule = re-evaluate on 512 nodes and recompute the "
                  "quotient", "specification": PRESPEC}))
    return {"rows": rows, "outdir": d}


def second_rule_change(outdir=None) -> dict:
    """(b)·(b′)의 fp64 장을 1,024점 규칙에서 다시 평가했을 때 레일리 몫의 상대 변화 — 9월의 기록(`p1_fp64_qcheck_*`)."""
    d = manifest.ensure_outdir(outdir)
    v = [(int(r["mode"]), abs(float(r["quad_drift"]))) for k in ("b", "qr") for r in ml._load(d, f"p1_fp64_qcheck_{k}_records.jsonl")]
    return {f"modes 1-{top}": {"n": sum(m <= top for m, _ in v), "max_relative_change": max(x for m, x in v if m <= top)} for top in (3, 10)}


def costs(outdir=None, write_to=None) -> dict:
    from . import paperA_r1_reanalysis as ra
    d, launch = manifest.ensure_outdir(outdir), manifest.launch_provenance()
    out = {"status": "plug-in estimates from representative attempt times, joint seed-wise success counts, and the acceptance checks of modes 1 to k",
           "verified": ra.verified_costs(d), "mode1_ratios": ra.mode1_ratios(d), "second_rule": second_rule_change(d)}
    to = write_to or d
    manifest.write_json(os.path.join(to, "paperA_r1_costs.json"), out)
    manifest.write_json(os.path.join(to, "manifest_paperA_r1_costs.json"), manifest.build({
        "driver": "paperA_r1_acceptance.costs", "launch": launch, "training": False, "outputs": ["paperA_r1_costs.json"], "specification": PRESPEC}))
    return out


def main(what: str, outdir=None) -> dict:
    if what in ("times", "costs"):
        return {"times": times, "costs": costs}[what](outdir)
    d, launch = manifest.ensure_outdir(outdir), manifest.launch_provenance()
    if what == "p4_baselines":
        out = p4_baselines(outdir)
        manifest.write_json(os.path.join(d, "r1_p4_baseline_shapes.json"), {"status": "post hoc: the full benchmark rule applied to baselines that had been scored by the eigenvalue only", **out})
        manifest.write_json(os.path.join(d, "manifest_r1_p4_baseline_shapes.json"), manifest.build({
            "driver": "paperA_r1_acceptance.p4_baselines", "launch": launch, "training": False, "outputs": ["r1_p4_baseline_shapes.json"], "specification": PRESPEC}))
        return out
    out = rescore(outdir)
    manifest.write_json(os.path.join(d, "r1_acceptance_rescore.json"), {"status": "post hoc: the full benchmark rule applied to solves that had been scored by the eigenvalue only", **out})
    manifest.write_json(os.path.join(d, "manifest_r1_acceptance_rescore.json"), manifest.build({
        "driver": "paperA_r1_acceptance.rescore", "launch": launch, "training": False, "outputs": ["r1_acceptance_rescore.json"], "specification": PRESPEC}))
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        r = main(a)
        print(a, "끝", {k: v for k, v in r.items() if k not in ("rows", "verified")}, flush=True)
