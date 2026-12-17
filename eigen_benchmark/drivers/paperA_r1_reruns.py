"""재현 확인 — 한 번만 학습했던 P1 갈래를 같은 설정으로 다시 학습해 커밋된 기록과 견준다.

새 결과가 아니라 확인이다. 재는 것은 셋뿐이다: e_λ의 비트 일치, 분류의 일치, 가장 큰 차이. 결과가 어떻든 그대로 적고, 커밋된 표와
기록은 바꾸지 않는다. 호출은 원래 드라이버(`run_p1_neural`, `run_p1_qr`, `run_p1_pielm`)와 같다.

    python -m eigen_benchmark.drivers.paperA_r1_reruns a c d        # 갈래 이름을 준다

공유 줄기 (e)는 한 프로세스에서 두 번 돌린다. 축소 질량 행렬이 거의 특이해 반올림에 민감하고, 프로세스의 첫 GPU 계산은 그다음 계산과
마지막 자리가 달랐다. 8월의 두 기록은 하나가 첫 계산, 하나가 다른 갈래 뒤의 계산이다.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile

from . import manifest
from . import run_paperA_mlst as ml

PENALTY = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5)
PIELM = (20, 40, 80, 160)
ARMS = {          # 갈래: (커밋된 기록 파일들, 고르는 조건)
    "a": (("p1_neural_records.jsonl", "p1_neural_penalty_ext_records.jsonl"), lambda r: r["arm"].startswith("a_penalty")),
    "c": (("p1_neural_records.jsonl",), lambda r: r["arm"].startswith("c_curriculum")),
    "d": (("p1_neural_records.jsonl",), lambda r: r["arm"].startswith("d_neural_basis")),
    "e": (("p1_neural_records.jsonl",), lambda r: r["arm"] == "e_simultaneous_subspace"),
    "f": (("p1_neural_pielm_records.jsonl",), lambda r: True),
    "bf16_qr": (("p1_bf16_records.jsonl",), lambda r: True),
    "bf16_chol": (("p1_bf16_chol_records.jsonl",), lambda r: True),
}
ABLATION = ("p1_e_objective_records.jsonl", lambda r: r.get("objective") == "trace")


def recorded(d: str, key: str) -> list:
    files, keep = ARMS[key]
    return [r for f in files for r in ml._load(d, f) if keep(r)]


def compare(new, old) -> dict:
    """같은 (모드, 시드, 갈래)끼리 — e_λ의 비트 일치, 분류 일치, 가장 큰 차이, 모드별 정답 수. 둘 다 실패한 풀이(NaN)는 같은 것으로 센다."""
    name = lambda r: "e" if r["arm"].startswith("e_simultaneous") else r["arm"]                          # noqa: E731
    ix = lambda rr: {(name(r), int(r["mode"]), int(r["seed"])): r for r in rr}                           # noqa: E731
    a, b = ix(new), ix(old)
    if set(a) != set(b):
        raise ValueError(f"견줄 기록이 다르다: 새 것만 {sorted(set(a) - set(b))[:3]}, 옛 것만 {sorted(set(b) - set(a))[:3]}")
    f = lambda r: float("nan") if r["e_lam"] is None else float(r["e_lam"])                              # noqa: E731
    gap = [abs(f(a[k]) - f(b[k])) for k in a]
    same = [f(a[k]) == f(b[k]) or (math.isnan(f(a[k])) and math.isnan(f(b[k]))) for k in a]
    count = lambda x: {str(m): sum(r["outcome"] == "correct" for q, r in x.items() if q[1] == m) for m in sorted({q[1] for q in x})}      # noqa: E731
    return {"n": len(a), "bit_identical": sum(same), "same_class": sum(a[k]["outcome"] == b[k]["outcome"] for k in a),
            "max_difference": max((g for g in gap if not math.isnan(g)), default=0.0), "correct_recorded": count(b), "correct_rerun": count(a)}


def train(key: str, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS, device=None) -> list:
    """원래 드라이버와 같은 호출로 다시 학습한 기록 — 실행마다 목록 하나. (e)만 두 번 돌린다. (f)는 torch 없이 돈다."""
    if key == "f":
        from .run_p1_pielm import run_pielm_seeds
        with tempfile.TemporaryDirectory() as t:                             # 원래 드라이버가 이 표를 읽어 고쳐 쓴다 — 사본에서만 하게 한다
            shutil.copy(os.path.join(manifest.DEFAULT_OUTDIR, "p1_neural_mode_sweep.csv"), t)
            run_pielm_seeds(outdir=t)
            return [ml._load(t, "p1_neural_pielm_records.jsonl")]
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from ..neural import subspace as sub
    from .run_p1_neural import _cell
    cells = lambda out, arm, n, ladder: [r for m in range(1, n + 1) for r in _cell(out, m, arm or out["arm"], ladder, "gauss")[0]]        # noqa: E731
    kw = {"n_seeds": n_seeds, "iters": iters, "device": device}
    if key == "a":
        return [[r for w in PENALTY for r in cells(sq.solve_sequential(3, df.Penalty(w), **kw), f"a_penalty(w={w:g})", 3, "I0")]]
    if key == "c":
        from ..neural.curriculum import solve_curriculum
        return [cells(solve_curriculum(3, df.ProjectionExact(), **kw), None, 3, "I4")]
    if key == "d":
        return [cells(sub.solve_neural_basis_galerkin(6, **kw), None, 6, "I0")]
    if key == "e":
        return [cells(sub.solve_simultaneous(6, **kw), None, 6, "I0") for _ in range(2)]
    import torch
    from . import run_p1_qr as qr
    arm, tag, solver = {"bf16_qr": (qr.ARM_QR, "bf16", "library"), "bf16_chol": (qr.ARM_EXACT, "bf16_chol", "cholesky")}[key]
    with tempfile.TemporaryDirectory() as t:
        qr.run_precision_stress(outdir=t, dtype=torch.bfloat16, tag=tag, n_seeds=n_seeds, iters=iters, exact_solver=solver, arms=(arm,), device=device)
        return [ml._load(t, f"p1_{tag}_records.jsonl")]


def main(arms=tuple(ARMS), outdir=None, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS, device=None) -> dict:
    """갈래마다 `p1_r1_reruns_{이름}_records.jsonl`과 매니페스트(견준 결과 포함)를 쓴다."""
    out = {}
    d = manifest.ensure_outdir(outdir)
    for key in arms:
        launch, old = manifest.launch_provenance(), recorded(d if outdir is None else manifest.DEFAULT_OUTDIR, key)
        runs = train(key, n_seeds, iters, device)
        res = {"runs": [compare(r, old) for r in runs]}
        if key == "e":
            other = [r for r in ml._load(manifest.DEFAULT_OUTDIR, ABLATION[0]) if ABLATION[1](r)]
            res["against_the_august_7_run"] = [compare(r, other) for r in runs]
        manifest.write_jsonl(os.path.join(d, f"p1_r1_reruns_{key}_records.jsonl"), [{**r, "run": i + 1} for i, rr in enumerate(runs) for r in rr])
        manifest.write_json(os.path.join(d, f"manifest_p1_r1_reruns_{key}.json"), manifest.build({
            "driver": "paperA_r1_reruns.main", "launch": launch, "arm": key, "n_seeds": n_seeds, "iters": iters, "recorded_in": list(ARMS[key][0]),
            "purpose": "reproduction check; the committed records and tables are unchanged", **res}))
        out[key] = res
        print(key, [{k: r[k] for k in ("n", "bit_identical", "same_class", "max_difference")} for r in res["runs"]], flush=True)
    return out


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or tuple(ARMS))
