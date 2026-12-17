"""2026년 12월 실험 — 사전규정 `docs/paper2-cs/2026-12-15-mlst-r1-prespecification.md`.

네 묶음의 실험과 그 판정이다.

- **E-R1** `p1_small_r`: 같은 부분공간에서 저장 상관 r만 바꿔(0, 1e-5 … 1e-2) 세 학습 예산으로 모드 3을 푼다.
- **E-R2** `fp32_prefix`·`fp32_rf`: 같은 다섯 모드 접두부에서 fp32 모드 6을 네 실현으로 풀고(그람, 저장 시 1회·2회
  직교화, 가중 MGS), 저장 시 직교화 실행을 다시 돌려 시드별 저장 집합 진단을 남긴다.
- **E-R3** `p4_cells`: P4에서 r를 정해 주는 시험, 5배 예산, 수렴하지 않은 실행의 이어 돌리기.
- **E-R4** `cpu_times`: 같은 CPU 한 코어에서 잰 학습·고전 풀이·승인 검사 시간.

`p1_history`·`fp32_gram_history`는 커밋된 주 대비 셀을 다시 돌려 이력의 꼬리 변화를 남긴다(수렴 허용오차 민감도).

보완 2(`2026-12-15-mlst-r1-prespecification-addendum2.md`)는 P4의 훈련점만 늘려 다시 푼다(`p4_dense_prefix`,
`p4_cells`의 `P4_DENSE_CELLS`, `p4_dense_fine`, 판정 `dense_stats`).

보완 1(`2026-12-15-mlst-r1-prespecification-addendum.md`)은 대조와 확인을 더한다: 같은 섞은 기저에서 정확 규칙
(`p1_small_r_exact`), fp64로 푼 접두부와 정규직교 접두부(`fp32_prefix64`), 정밀 구적의 MAC(`p4_refined_mac`), 커리큘럼
갈래의 CPU 시간, 보관된 배열의 두 정규화(`fixed_input_audit`), 문턱 격자(`gate_grid_from`).

재실행은 모두 커밋된 기록과 비트 단위로 대조한다(`gate`). P1·P4 솔버의 커밋된 경로는 바꾸지 않는다.
"""
from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction

import numpy as np

from .. import metrics as mt
from . import manifest
from . import run_paperA_mlst as ml

PRESPEC = "2026-12-15-mlst-r1-prespecification.md"
ADDENDUM = "2026-12-15-mlst-r1-prespecification-addendum.md"
ADDENDUM2 = "2026-12-15-mlst-r1-prespecification-addendum2.md"
ALPHAS_SMALL = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
BUDGETS = (1000, 4000, 20000)
GUARD = ((1000, 0.05),)          # 가장 짧은 예산의 전이가 격자 위로 벗어날 때를 위한 칸(S 합계에는 넣지 않는다)
FP32_TARGET = 6
TOLS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
TAILS = (0.05, 0.1, 0.2)
GRID_ELAM, GRID_MAC = (0.01, 0.02, 0.05, 0.10), (0.80, 0.85, 0.90, 0.95, 0.99)
CONTINUE_LR = 3.2e-4             # 원래 일정의 마지막 3분의 1에서 쓴 학습률(2e-3 × 0.4²)
P4_CELLS = {
    "raw_diag_cont": dict(rule="diagonal", storage="raw", iters=4000, continue_to=20000),
    "basis_0.03": dict(rule="diagonal", storage="basis", alpha=0.03, iters=4000),
    "basis_0.1": dict(rule="diagonal", storage="basis", alpha=0.1, iters=4000),
    "basis_0.01": dict(rule="diagonal", storage="basis", alpha=0.01, iters=4000),
    "basis_0.3": dict(rule="diagonal", storage="basis", alpha=0.3, iters=4000),
    "proj_diag_4k": dict(rule="diagonal", storage="projected", iters=4000),
    "raw_exact_4k": dict(rule="exact", storage="raw", iters=4000),
    "raw_diag_20k": dict(rule="diagonal", storage="raw", iters=20000),
    "proj_diag_20k": dict(rule="diagonal", storage="projected", iters=20000),
    "raw_exact_20k": dict(rule="exact", storage="raw", iters=20000),
}
P4_DENSE_CELLS = {                # 보완 2 — 블록마다 훈련점을 40²(4,800점) 또는 30²(2,700점)로 늘린 셀. 모드 1·2는 같은 구적에서 새로 푼다
    "n40_raw_diag": dict(rule="diagonal", storage="raw", iters=4000, n_per_block=40),
    "n40_proj_diag": dict(rule="diagonal", storage="projected", iters=4000, n_per_block=40),
    "n40_raw_exact": dict(rule="exact", storage="raw", iters=4000, n_per_block=40),
    "n40_basis_0.1": dict(rule="diagonal", storage="basis", alpha=0.1, iters=4000, n_per_block=40),
    "n30_proj_diag": dict(rule="diagonal", storage="projected", iters=4000, n_per_block=30),
}
PRIMARY_DENSE = ("R5_quadrature", "R5_storage", "R5_assigned_r")
PRIMARY = ("R1_budget_shift", "R2_cgs_minus_gram", "R2_mgs_minus_cgs", "R2_cgs2_minus_cgs",
           "R3_assigned_r", "R3_storage_20k")


# ── 판정 산술 ─────────────────────────────────────────────────────────────────────────

def signflip_p(d) -> float:
    """짝지은 정수 차이의 정확 양측 부호 뒤집기 검정 — P(|Σ ±|dᵢ|| ≥ |Σ dᵢ|). 차이가 0·±1이면 정확 McNemar다."""
    v = [float(x) for x in d]
    if any(x != int(x) for x in v):
        raise ValueError("정수 차이만 정확하게 셀 수 있다")
    mags, t = [abs(int(x)) for x in v if x != 0], abs(int(sum(v)))
    dist = {0: 1}
    for m in mags:
        new = {}
        for s, c in dist.items():
            new[s + m] = new.get(s + m, 0) + c
            new[s - m] = new.get(s - m, 0) + c
        dist = new
    return float(Fraction(sum(c for s, c in dist.items() if abs(s) >= t), 2 ** len(mags)))


def holm(ps: dict, m: int | None = None) -> dict:
    """Holm 보정 p. `m`을 주면 그 크기의 검정족으로 본다(아직 안 돌린 검정이 있을 때 보수적으로)."""
    m = len(ps) if m is None else int(m)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (m - i) * float(p)))
        out[k] = run
    return out


def _decreasing(y) -> list:
    """증가하지 않는 단조 평활(PAVA, 같은 가중)."""
    blocks = []
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
    return [v for v, n in blocks for _ in range(n)]


def transition(r, p, level: float = 0.5) -> float:
    """성공률이 `level`을 지나는 r — 단조 평활 뒤 log r에서 선형 보간. 격자 위면 ∞, 격자 아래면 0."""
    q = _decreasing(p)
    if q[0] < level:
        return 0.0
    if q[-1] > level:
        return math.inf
    for i in range(len(q)):
        if q[i] == level:
            return float(r[i])
        if q[i] > level > q[i + 1]:
            a, b = math.log10(r[i]), math.log10(r[i + 1])
            return 10.0 ** (a + (q[i] - level) / (q[i] - q[i + 1]) * (b - a))
    return math.inf


def auc(hi, lo) -> float:
    """P(hi > lo) + ½ P(같음)."""
    a, b = np.asarray(hi, float), np.asarray(lo, float)
    if not a.size or not b.size:
        return float("nan")
    return float(((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])).mean())


def tail_change(R, tail: float = 0.1) -> np.ndarray:
    """사전규정 수렴 판정의 양 — 마지막 `tail` 구간의 R 상대 변화. 이 값 ≤ tol이 `sequential._converged`다."""
    R = np.asarray(R, float)
    if R.shape[0] < 3:
        return np.full(R.shape[1], np.inf)
    a, b = R[-max(int(R.shape[0] * tail), 2)], R[-1]
    rel = np.abs(b - a) / np.maximum(np.abs(b), 1e-300)
    return np.where(np.isfinite(b) & np.isfinite(rel), rel, np.inf)


def reclassify(r, converged: bool, mac_min: float = mt.MAC_MIN, elam_max: float = mt.ELAM_MAX) -> str:
    """기록의 MAC·대응 모드·e_λ는 그대로 두고 수렴 판정과 문턱만 바꿔 다시 분류한다(`metrics.classify`와 같은 순서)."""
    mac, e = r.get("mac"), r.get("e_lam")
    if not converged or mac is None or e is None or not (math.isfinite(mac) and math.isfinite(e)):
        return "non_converged"
    if mac < mac_min:
        return "spurious"
    j, m = int(r["matched_mode"]), int(r["mode"])
    if j == m:
        return "correct" if e <= elam_max else "spurious"
    return "lower_mode_basin" if j < m else "spurious"


def gate(new, old, key=("mode", "seed"), fields=("e_lam", "outcome")) -> dict:
    """재현 게이트 — 커밋된 기록 `old`의 모든 칸이 `new`와 `fields`에서 비트 단위로 같은가."""
    if not old:
        return {"checked": False, "why": "대조할 커밋된 기록이 없다"}
    k = lambda r: tuple(r[x] for x in key)                                # noqa: E731
    o = {k(r): r for r in old}
    same = sum(1 for r in new if k(r) in o and all(o[k(r)][f] == r[f] for f in fields))
    return {"checked": True, "n": len(old), "bit_identical": same, "pass": same == len(old) == len(new)}


def _old(d: str, name: str, keep) -> list:
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return []
    return [r for r in map(json.loads, open(p, encoding="utf-8")) if keep(r)]


def _tails(hist) -> list:
    """이력 → 시드마다 {tail_0.05, tail_0.1, tail_0.2}. 전체 이력을 남기지 않아도 허용오차 민감도를 잴 수 있다."""
    R = np.stack([np.asarray(h[2], float) for h in hist])
    t = {f"tail_{q:g}": tail_change(R, q) for q in TAILS}
    return [{k: float(v[s]) for k, v in t.items()} for s in range(R.shape[1])]


# ── 저장 스팬의 기하 — 좌표는 √w를 곱한 값이라 유클리드 내적이 질량 내적이다 ──────────────────────────

def span_basis(V):
    """저장 집합 (k, 시드, N) → 시드마다 정규직교 기저 (시드, N, k), fp64."""
    import torch
    return torch.linalg.qr(V.double().permute(1, 2, 0))[0]


def occupancy(Q, v):
    """장 v (시드, N)의 (증폭 A = ‖Pv‖/‖v − Pv‖, 저장 스팬 점유율 f = ‖Pv‖²/‖v‖²).

    정규화한 저장 모드 둘의 상관이 r이면 대각 규칙은 저장 스팬 성분을 정확히 r배로 줄일 뿐이다. 그래서 사영된
    장의 f는 원시 출력의 A와 (rA)²/(1 + (rA)²)로 묶인다 — f ≥ 1/2는 A ≥ 1/r와 같은 말이다."""
    import torch
    v = v.double()
    c = torch.einsum("snk,sn->sk", Q, v)
    inside = torch.linalg.vector_norm(c, dim=1)
    outside = torch.linalg.vector_norm(v - torch.einsum("snk,sk->sn", Q, c), dim=1)
    return inside / torch.clamp(outside, min=1e-300), inside ** 2 / torch.clamp(inside ** 2 + outside ** 2, min=1e-300)


def set_diagnostics(P, w) -> dict:
    """저장 집합 (k, n) 하나의 진단 — 값은 저장된 정밀도, 측정은 fp64. `mgs_defect`만 MGS를 그 정밀도로 돌린다."""
    import torch
    from ..neural import deflation as df
    A, W = P.double(), w.double()
    G = (A * W) @ A.T
    s = torch.sqrt(torch.diagonal(G))
    C = G / (s[:, None] * s[None, :])
    k = C.shape[0]
    eye = torch.eye(k, dtype=torch.float64)
    ev = torch.linalg.eigvalsh(0.5 * (G + G.T))
    Q, _, kept = df.w_orthonormalize(P, P, w)
    B = Q.double()[kept.bool()]
    eps = float(torch.finfo(P.dtype).eps)
    kap = float(ev[-1] / ev[0]) if float(ev[0]) > 0 else float("inf")
    return {"k": k, "dev_identity": float(torch.linalg.matrix_norm(C - eye, ord=2)),
            "max_offdiag": float((C - eye).abs().max()), "kappa_gram": kap, "kappa_gram_times_eps": kap * eps,
            "mgs_defect": float(torch.linalg.matrix_norm((B * W) @ B.T - torch.eye(B.shape[0], dtype=torch.float64),
                                                         ord=2)), "mgs_dropped": int(k - int(kept.sum()))}


class _Recorder:
    """솔버의 기록용 훅 — `every` 반복마다, 그리고 `ends`에 든 반복에서는 항상 A와 f를 시드마다 잰다. 학습은
    건드리지 않는다."""

    def __init__(self, Q, fields, ends, every: int):
        self.Q, self.fields, self.ends, self.every = Q, fields, {int(e) for e in ends}, int(every)
        self.it, self.amp, self.frac = [], [], []

    def __call__(self, k, it, ens):
        import torch
        if it % self.every and it not in self.ends:
            return
        with torch.no_grad():
            raw, deflated = self.fields(it, ens)
            self.amp.append(occupancy(self.Q, raw)[0].cpu().numpy())
            self.frac.append(occupancy(self.Q, deflated)[1].cpu().numpy())
        self.it.append(int(it))

    def arrays(self, hist, tag: str = "") -> dict:
        R = {int(h[0]): np.asarray(h[2], float) for h in hist}
        sfx = f"_{tag}" if tag else ""
        return {f"it{sfx}": np.array(self.it), f"R{sfx}": np.stack([R[i] for i in self.it]),
                f"amp{sfx}": np.stack(self.amp).astype(np.float32), f"frac{sfx}": np.stack(self.frac).astype(np.float32)}


def _dev(device):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


# ── E-R1: 작은 상관 × 예산(P1, fp64, 대각 규칙, 모드 3) ──────────────────────────────────────────

def _prefix_pair(d: str, n_seeds: int):
    """커밋된 접두부(`p1_mlst_prefix.npz`)의 원시 쌍, 가중, 절점."""
    import torch
    z = np.load(os.path.join(d, "p1_mlst_prefix.npz"))
    pair = [(torch.as_tensor(z[f"raw_phi{k}"]), torch.as_tensor(z[f"raw_d2_{k}"])) for k in (1, 2)]
    if int(pair[0][0].shape[0]) != n_seeds:
        raise ValueError(f"접두부의 시드 수 {pair[0][0].shape[0]} ≠ {n_seeds}")
    return pair, torch.as_tensor(z["wq"]), torch.as_tensor(z["xs"])


def _p1_recorder(V, wq, xs, dev, last: int, every: int, rule: str = "diagonal") -> _Recorder:
    """V (k, 시드, n_q)에 대각 규칙(또는 정확 규칙)을 쓰는 P1 단계의 기록기."""
    import torch
    from torch.func import vmap
    from ..neural import core
    V, w, x = V.to(dev), wq.to(dev), xs.to(dev)
    sw, G = torch.sqrt(w), torch.einsum("ksi,i,lsi->skl", V, w, V)
    den = torch.diagonal(G, dim1=1, dim2=2)

    def fields(_it, ens):
        phi = vmap(lambda p: vmap(lambda t: core._phi_scalar(p, ens.base, t))(x))(ens.params)
        b = torch.einsum("ksi,i,si->sk", V, w, phi)
        c = b / den if rule == "diagonal" else torch.linalg.solve(G, b[..., None])[..., 0]
        return phi * sw, (phi - torch.einsum("sk,ksi->si", c, V)) * sw

    return _Recorder(span_basis(V * sw), fields, (last,), every)


def p1_small_r(outdir=None, alphas=ALPHAS_SMALL, budgets=BUDGETS, guard=GUARD, n_seeds: int = ml.N_SEEDS,
               device=None, quick: bool = False, rule: str = "diagonal", stem: str = "p1_r1_small_r") -> dict:
    """저장 스팬은 고정하고 상관 r = α/√(1+α²)만 바꿔 대각 규칙으로 모드 3을 예산마다 학습한다. `rule="exact"`는 같은
    섞은 기저를 정확 사영으로 푸는 대조다(보완 1)."""
    import torch
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from .run_p1_neural import _cell
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        n_seeds, budgets = 2, (8, 12)
        if rule == "diagonal":
            alphas, guard = (0.0, 0.01), ((8, 0.05),)
    defl = df.ProjectionDiagonal() if rule == "diagonal" else df.ProjectionExact()
    old = "p1_basis_invariance_records.jsonl" if rule == "diagonal" else "p1_basis_exact_records.jsonl"
    pair, wq, xs = _prefix_pair(d, n_seeds)
    Q = ml._orthonormal_pair(pair, wq)
    Qp, Qd = torch.stack([Q[0][0], Q[1][0]]), torch.stack([Q[0][1], Q[1][1]])
    sw, dev = torch.sqrt(wq), _dev(device)
    rows, recs, traj = [], [], {}
    g = {"checked": False, "why": "예산 4000·α = 0.01 칸이 없다"}
    for B, a in [(B, a) for B in budgets for a in alphas] + list(guard):
        Vp, Vd = sq.mix_basis(Qp, a), sq.mix_basis(Qd, a)
        rec = _p1_recorder(Vp, wq, xs, dev, last=B, every=100 if B > 4000 else 25, rule=rule)
        out = sq.solve_sequential(3, defl, n_seeds=n_seeds, iters=B, device=device,
                                  stored_arrays=[(Vp[0], Vd[0]), (Vp[1], Vd[1])], on_snapshot=rec)
        r, agg = _cell(out, 3, f"small_r_{'' if rule == 'diagonal' else 'exact_'}alpha={a:g}", "I0", "gauss")
        basis = span_basis(Vp * sw)
        amp = occupancy(basis, torch.as_tensor(out["raw_shapes"][2]) * sw)[0]
        frac = occupancy(basis, torch.as_tensor(out["shapes"][2]) * sw)[1]
        tails, rr = _tails(out["history"][2]), a / math.sqrt(1.0 + a * a)
        for i, x in enumerate(r):
            x.update({"alpha": a, "r": rr, "budget": B, "amp_raw": float(amp[i]), "frac_span": float(frac[i]),
                      **tails[i]})
        agg.update({"alpha": a, "r": rr, "budget": B, "in_span": int((frac >= 0.5).sum()),
                    "amp_median": float(amp.median())})
        recs += r
        rows.append(agg)
        traj.update(rec.arrays(out["history"][2], f"B{B}_a{a:g}"))
        if B == 4000 and a == 0.01:
            g = gate(r, _old(d, old, lambda o: float(o["alpha"]) == 0.01))
        manifest.write_csv(os.path.join(d, f"{stem}.csv"), rows)                  # 칸이 끝날 때마다 남긴다
        manifest.write_jsonl(os.path.join(d, f"{stem}_records.jsonl"), recs)
        np.savez_compressed(os.path.join(d, f"{stem}_traj.npz"), **traj)
        print(f"  [E-R1 {rule} B={B} α={a:g}] 정답 {agg['correct']}/{n_seeds} 하위 {agg['lower_mode_basin']} "
              f"비수렴 {agg['non_converged']} f≥½ {agg['in_span']} A중앙 {agg['amp_median']:.3g} "
              f"{agg['seconds']:.0f}s", flush=True)
    manifest.write_json(os.path.join(d, f"manifest_{stem}.json"), manifest.build({
        "driver": "run_paperA_r1.p1_small_r", "launch": launch, "quick": bool(quick), "n_seeds": n_seeds, "rule": rule,
        "alphas": list(alphas), "budgets": list(budgets), "guard": [list(x) for x in guard],
        "basis": "v1 = q1, v2 = (q2 + alpha q1)/sqrt(1 + alpha^2) from the archived frozen prefix pair, as p1_basis",
        "schedule": "StepLR(floor(iters/3), 0.4) scales with the budget, as in every committed budget variant",
        "amp_raw": "||P phi||/||phi - P phi|| of the raw mode-3 output in the mass norm (P = stored span)",
        "frac_span": "||P phi~||^2/||phi~||^2 of the deflated field",
        "reproduction_gate": g, "prespecification": PRESPEC if stem == "p1_r1_small_r" else ADDENDUM}))
    print(f"[E-R1 {rule}] 게이트 {g}", flush=True)
    return {"rows": rows, "gate": g, "outdir": d}


def p1_small_r_exact(outdir=None, device=None, quick: bool = False) -> dict:
    """보완 1 — 전이 구간(α = 1e-3)과 0.01에서 같은 섞은 기저를 정확 사영으로 두 예산까지 푼다(대각 규칙의 대조)."""
    return p1_small_r(outdir, alphas=(1e-3, 1e-2), budgets=(4000, 20000), guard=(), device=device, quick=quick,
                      rule="exact", stem="p1_r1_small_r_exact")


def p1_small_r_tiny(outdir=None, device=None) -> dict:
    """보완 1의 조건부 칸 — 20,000회에서 α = 1e-5가 r = 0보다 2시드 이상 낮을 때만 돌린다."""
    return p1_small_r(outdir, alphas=(1e-7, 1e-6), budgets=(20000,), guard=(), device=device, stem="p1_r1_small_r_tiny")


def p1_history(outdir=None, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS, device=None, quick: bool = False) -> dict:
    """P1 주 대비(모드 3, 고정 접두부 세 갈래)를 그대로 다시 돌려 이력을 남긴다 — 수렴 허용오차 민감도의 입력."""
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from .run_p1_neural import _cell
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        n_seeds, iters = 2, 12
    raw, wq, _ = _prefix_pair(d, n_seeds)
    rf = sq.orthogonalize_pair(raw, wq)
    recs, hist = [], {}
    for name, defl, pair, storage in ((ml.FROZEN["a_prime"], df.ProjectionDiagonal(), raw, "raw"),
                                      (ml.FROZEN["rf"], df.ProjectionDiagonal(), rf, "orthogonalized"),
                                      (ml.FROZEN["b"], df.ProjectionExact(), raw, "raw")):
        out = sq.solve_sequential(3, defl, n_seeds=n_seeds, iters=iters, device=device, stored_arrays=pair,
                                  storage=storage)
        r, _ = _cell(out, 3, name, "I0", "gauss")
        for x, t in zip(r, _tails(out["history"][2])):
            x.update(t)
        recs += r
        hist[f"it_{name}"] = np.array([h[0] for h in out["history"][2]])
        hist[f"R_{name}"] = np.stack([h[2] for h in out["history"][2]])
        print(f"  [P1 이력 {name}] 정답 {sum(x['outcome'] == 'correct' for x in r)}/{n_seeds}", flush=True)
    g = gate(recs, _old(d, "p1_rf_records.jsonl", lambda o: int(o["mode"]) == 3), key=("arm", "mode", "seed"))
    manifest.write_jsonl(os.path.join(d, "p1_r1_history_records.jsonl"), recs)
    np.savez_compressed(os.path.join(d, "p1_r1_history_mode3.npz"), **hist)
    manifest.write_json(os.path.join(d, "manifest_p1_r1_history.json"), manifest.build({
        "driver": "run_paperA_r1.p1_history", "launch": launch, "quick": bool(quick), "n_seeds": n_seeds,
        "iters": iters, "purpose": "Rayleigh-quotient histories of the committed P1 storage contrast (mode 3), kept "
                                   "for the sensitivity to the convergence tolerance and tail window",
        "reproduction_gate": g, "prespecification": PRESPEC}))
    print(f"[P1 이력] 게이트 {g}", flush=True)
    return {"records": recs, "gate": g, "outdir": d}


# ── E-R2: fp32 — 같은 검증 접두부, 저장 시 1회·2회 직교화 ────────────────────────────────────────────

def _f32(a):
    import torch
    return torch.as_tensor(np.asarray(a)).to(torch.float32)


def _fp64_check(raw_phi, raw_d2, xs, wq) -> list:
    """원시 접두부를 fp64에서 다시 사영해(SVD 최소제곱) 채점한다 — 접두부가 fp32 산술과 무관하게 맞는 모드인가."""
    from ..neural import sequential as sq
    P, D, w = (np.asarray(x, float) for x in (raw_phi, raw_d2, wq))
    sw, rows = np.sqrt(w), []
    for m in range(1, P.shape[0] + 1):
        F, lam = P[m - 1].copy(), np.empty(P.shape[1])
        for s in range(P.shape[1]):
            f2 = D[m - 1, s]
            if m > 1:
                A = (P[:m - 1, s] * sw).T
                c = np.linalg.lstsq(A, sw * F[s], rcond=None)[0]
                F[s] = F[s] - c @ P[:m - 1, s]
                f2 = f2 - c @ D[:m - 1, s]
            lam[s] = ((w * f2 ** 2).sum() / (w * F[s] ** 2).sum()) ** 0.25
        for s, r in enumerate(sq.classify_stage(F, lam, target=m, xs=np.asarray(xs, float), wq=w, n_ref=14)):
            rows.append({"mode": m, "seed": s, "outcome_fp64": r["outcome"], "mac_fp64": r["mac"],
                         "e_lam_fp64": r["e_lam"]})
    return rows


def fp32_prefix(outdir=None, target: int = FP32_TARGET, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS,
                device=None, quick: bool = False) -> dict:
    """가중 MGS fp32의 모드 1…target − 1 원시 출력을 공통 접두부로 삼아 모드 `target`을 네 실현으로 푼다.

    gram = 원시 집합 + 정규방정식, cgs = 같은 집합을 저장 시 한 번 직교화 + 대각 규칙(RF), cgs2 = 두 번 직교화 + 대각
    규칙, mgs = 원시 집합 + 가중 MGS. 네 실현은 초기 망(seed·1000 + target − 1)·예산·구적이 같다."""
    import torch
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from .run_p1_neural import _cell
    from .run_p1_qr import ARM_QR
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        target, n_seeds, iters = 3, 2, 12
    k = target - 1
    out = sq.solve_sequential(target, df.ProjectionQR(), n_seeds=n_seeds, iters=iters, dtype=torch.float32,
                              device=device)
    recs, rows, diag, hist = [], [], [], {}

    def score(o, m, arm, **extra):
        r, agg = _cell(o, m, arm, "I0", "gauss", n_ref=14)
        for x, t in zip(r, _tails(o["history"][m - 1])):
            x.update({"dtype": "float32", **t})
        agg.update({"dtype": "float32", **extra})
        recs.extend(r)
        rows.append(agg)
        return agg

    for m in range(1, target + 1):
        score(out, m, "prefix_mgs")
    hist["R_prefix_mgs"] = np.stack([h[2] for h in out["history"][target - 1]])
    g = gate([r for r in recs], _old(d, "p1_fp32_records.jsonl",
                                     lambda o: o["arm"] == ARM_QR and int(o["mode"]) <= target))
    phi, d2 = np.asarray(out["raw_shapes"][:k]), np.asarray(out["raw_d2"][:k])
    np.savez_compressed(os.path.join(d, "p1_r1_fp32_prefix.npz"), raw_phi=phi.astype(np.float32),
                        raw_d2=d2.astype(np.float32), xs=out["xs"], wq=out["wq"])
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix_fp64_check.csv"), _fp64_check(phi, d2, out["xs"], out["wq"]))
    raw, w = [(_f32(phi[j]), _f32(d2[j])) for j in range(k)], _f32(out["wq"])
    sw = torch.sqrt(torch.as_tensor(out["wq"], dtype=torch.float64))
    basis = span_basis(torch.as_tensor(phi, dtype=torch.float64) * sw)
    arms = (("gram", df.ProjectionExact(), raw, "raw"),
            ("cgs", df.ProjectionDiagonal(), sq.orthogonalize_pair(raw, w), "orthogonalized"),
            ("cgs2", df.ProjectionDiagonal(), sq.orthogonalize_pair(raw, w, passes=2), "orthogonalized"),
            ("mgs", df.ProjectionQR(), raw, "raw"))
    for name, defl, st, storage in arms:
        o = sq.solve_sequential(target, defl, n_seeds=n_seeds, iters=iters, dtype=torch.float32, device=device,
                                stored_arrays=st, storage=storage)
        agg = score(o, target, name, storage=storage)
        hist[f"R_{name}"] = np.stack([h[2] for h in o["history"][target - 1]])
        amp = occupancy(basis, torch.as_tensor(o["raw_shapes"][target - 1], dtype=torch.float64) * sw)[0]
        frac = occupancy(basis, torch.as_tensor(o["shapes"][target - 1], dtype=torch.float64) * sw)[1]
        for s in range(n_seeds):
            diag.append({"arm": name, "seed": s, "stage_mode": target,
                         **set_diagnostics(torch.stack([a[s] for a, _ in st]), w),
                         "amp_raw": float(amp[s]), "frac_span": float(frac[s])})
        print(f"  [E-R2 접두부 {name}] 모드{target} 정답 {agg['correct']}/{n_seeds} 하위 {agg['lower_mode_basin']} "
              f"비수렴 {agg['non_converged']}", flush=True)
    hist["it"] = np.array([h[0] for h in out["history"][target - 1]])
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix.csv"), rows)
    manifest.write_jsonl(os.path.join(d, "p1_r1_fp32_prefix_records.jsonl"), recs)
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix_diag.csv"), diag)
    np.savez_compressed(os.path.join(d, "p1_r1_fp32_prefix_hist.npz"), **hist)
    manifest.write_json(os.path.join(d, "manifest_p1_r1_fp32_prefix.json"), manifest.build({
        "driver": "run_paperA_r1.fp32_prefix", "launch": launch, "quick": bool(quick), "target": target,
        "n_seeds": n_seeds, "iters": iters, "dtype": "float32",
        "prefix": "raw outputs of modes 1..target-1 from a rerun of the committed float32 weighted-MGS arm",
        "arms": {"gram": "raw set + normal equations", "cgs": "set orthogonalized once at storage (classical "
                 "Gram-Schmidt, float32) + diagonal rule", "cgs2": "the same with a second pass per vector",
                 "mgs": "raw set + weighted modified Gram-Schmidt"},
        "diagnostics": "set_diagnostics of the array set each rule receives; measured in float64",
        "reproduction_gate": g, "prespecification": PRESPEC}))
    print(f"[E-R2 접두부] 게이트 {g}", flush=True)
    return {"rows": rows, "gate": g, "target": target, "outdir": d}


def _reference_remainder(P, f, w) -> tuple:
    """fp64 SVD 최소제곱 사영의 나머지 노름과 후보 노름 — `ml.fixed_span_routes`의 기준과 같은 계산이다."""
    import torch
    P, f, w = P.double(), f.double(), w.double()
    sw = torch.sqrt(w)
    z = f - torch.linalg.lstsq(sw[:, None] * P.T, sw * f, driver="gelsd").solution @ P
    return float(torch.sqrt((w * z * z).sum())), float(torch.sqrt((w * f * f).sum()))


def fp32_prefix64(outdir=None, target: int = FP32_TARGET, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS,
                  device=None, quick: bool = False) -> dict:
    """보완 1 — 비교하는 세 실현과 무관한 fp64 접두부에서 시작한 fp32 모드 `target`.

    접두부는 보관된 원시 쌍(모드 1–2)에서 정확 사영으로 이어 푼 fp64 모드 3…target − 1의 원시 출력이다(커밋된
    `b_frozen` 경로 — 게이트). A 갈래는 그 원시 집합을 fp32로 내려 네 실현에 준다. B 갈래는 같은 스팬을 fp64에서
    정규직교화한 뒤 내려 세 규칙에 준다 — 저장 집합이 잘 조건화돼 있으면 세 실현이 같아지는지 보는 음성 대조다."""
    import torch
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from .run_p1_neural import _cell
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        target, n_seeds, iters = 4, 2, 12
    k = target - 1
    pair, wq, xs = _prefix_pair(d, n_seeds)
    o64 = sq.solve_sequential(k, df.ProjectionExact(), n_seeds=n_seeds, iters=iters, device=device, stored_arrays=pair)
    pre = []
    for m in range(3, k + 1):
        pre += _cell(o64, m, ml.FROZEN["b"], "I0", "gauss")[0]
    g = gate(pre, _old(d, "p1_rf_records.jsonl", lambda o: o["arm"] == ml.FROZEN["b"] and 3 <= int(o["mode"]) <= k))
    phi, d2 = (torch.as_tensor(np.asarray(o64[x][:k]), dtype=torch.float64) for x in ("raw_shapes", "raw_d2"))
    chk = _fp64_check(phi, d2, xs, wq)
    for r in chk:                       # 학습의 수렴 판정까지 붙인다(모드 1–2는 보관본이라 커밋된 기록이 정답 100/100이다)
        o = next((x for x in pre if x["mode"] == r["mode"] and x["seed"] == r["seed"]), None)
        r["outcome_training"] = o["outcome"] if o else "archived"
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix64_fp64_check.csv"), chk)
    raw = [(_f32(phi[j]), _f32(d2[j])) for j in range(k)]
    ortho = []
    for u, u2 in sq.orthogonalize_pair([(phi[j], d2[j]) for j in range(k)], wq, passes=2):
        n = torch.sqrt((wq * u * u).sum(-1))[..., None]
        ortho.append((_f32(u / n), _f32(u2 / n)))
    w, sw = _f32(wq), torch.sqrt(wq.double())
    basis = span_basis(phi * sw)
    E, D, M = df.ProjectionExact(), df.ProjectionDiagonal(), df.ProjectionQR()
    arms = (("A_gram", E, raw, "raw"), ("A_cgs", D, sq.orthogonalize_pair(raw, w), "orthogonalized"),
            ("A_cgs2", D, sq.orthogonalize_pair(raw, w, passes=2), "orthogonalized"), ("A_mgs", M, raw, "raw"),
            ("B_gram", E, ortho, "raw"), ("B_diag", D, ortho, "orthogonalized"), ("B_mgs", M, ortho, "raw"))
    recs, rows, diag, fixed = [], [], [], []
    keep = {"raw_phi": phi.numpy(), "raw_d2": d2.numpy(), "xs": xs.numpy(), "wq": wq.numpy()}
    for name, defl, st, storage in arms:
        o = sq.solve_sequential(target, defl, n_seeds=n_seeds, iters=iters, dtype=torch.float32, device=device,
                                stored_arrays=st, storage=storage)
        r, agg = _cell(o, target, name, "I0", "gauss", n_ref=14)
        for x, t in zip(r, _tails(o["history"][target - 1])):
            x.update({"dtype": "float32", **t})
        agg.update({"dtype": "float32", "storage": storage})
        recs += r
        rows.append(agg)
        c, c2 = _f32(o["raw_shapes"][target - 1]), _f32(o["raw_d2"][target - 1])
        keep[f"cand_{name}"] = torch.stack([c, c2]).numpy()
        amp = occupancy(basis, c.double() * sw)[0]
        frac = occupancy(basis, torch.as_tensor(o["shapes"][target - 1], dtype=torch.float64) * sw)[1]
        for s in range(n_seeds):
            diag.append({"arm": name, "seed": s, "stage_mode": target, **set_diagnostics(torch.stack([a[s] for a, _ in st]), w),
                         "amp_raw": float(amp[s]), "frac_span": float(frac[s])})
            if name.startswith("A_"):
                P, P2 = torch.stack([a[s] for a, _ in raw]), torch.stack([b[s] for _, b in raw])
                res, (z, f) = ml.fixed_span_routes(P, P2, c[s], c2[s], w), _reference_remainder(P, c[s], w)
                fixed.append({"candidate": name, "seed": s, "tau": z / f, "kappa_gram": res["kappa_gram"],
                              **{f"err_rem_{q}": res[q]["rel_err"] for q in ml.ROUTES},
                              **{f"err_input_{q}": res[q]["rel_err"] * z / f for q in ml.ROUTES}})
        print(f"  [보완1 fp64 접두부 {name}] 모드{target} 정답 {agg['correct']}/{n_seeds} 하위 {agg['lower_mode_basin']} "
              f"비수렴 {agg['non_converged']}", flush=True)
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix64.csv"), rows)
    manifest.write_jsonl(os.path.join(d, "p1_r1_fp32_prefix64_records.jsonl"), recs)
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix64_diag.csv"), diag)
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_prefix64_fixed.csv"), fixed)
    np.savez_compressed(os.path.join(d, "p1_r1_fp32_prefix64.npz"), **keep)
    manifest.write_json(os.path.join(d, "manifest_p1_r1_fp32_prefix64.json"), manifest.build({
        "driver": "run_paperA_r1.fp32_prefix64", "launch": launch, "quick": bool(quick), "target": target,
        "n_seeds": n_seeds, "iters": iters, "dtype": "float32",
        "prefix": "float64: archived raw pair (modes 1-2) continued with exact projection through mode target-1",
        "A": "the raw float64 outputs cast to float32 and given to gram / cgs / cgs2 / mgs",
        "B": "the same span mass-orthonormalized in float64 (two passes), then cast; negative control",
        "fixed": "fixed_span_routes on the raw set with each A arm's terminal raw output as the candidate; errors "
                 "relative to the reference remainder (rem) and to the candidate norm (input)",
        "reproduction_gate": g, "prespecification": ADDENDUM}))
    print(f"[보완1 fp64 접두부] 게이트 {g}", flush=True)
    return {"rows": rows, "gate": g, "target": target, "outdir": d}


def _median(v) -> float:
    """표와 같은 중앙값 — 짝수 개면 가운데 두 값의 평균이고, 실패한 풀이의 무한대는 큰 값으로 센다."""
    return float(np.median(np.asarray(v, float)))


def fixed_input_audit(outdir=None, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """커밋된 고정 입력 시험(`p1_fp32_raw_sets.npz`)의 오차를 후보 노름으로도 나눈다(새 학습 없음).

    τ = ‖z‖/‖φ‖(z = 기준 나머지)이고 후보 기준 오차 = τ × 나머지 기준 오차다. 같은 시드의 세 경로는 같은 τ를 쓰므로 쌍
    로그 차이는 변하지 않고 주변 중앙값만 변한다."""
    import torch
    d = manifest.ensure_outdir(outdir)
    z = np.load(os.path.join(d, "p1_fp32_raw_sets.npz"))
    S, w = _f32(z["raw_shapes"]), _f32(z["wq"])
    rows = []
    for r in manifest.read_csv(os.path.join(d, "p1_fp32_fixed_span.csv")):
        m, s = int(r["stage_mode"]), int(r["seed"])
        rem, inp = _reference_remainder(S[:m - 1, s], S[m - 1, s], w)
        rows.append({"stage_mode": m, "seed": s, "tau": rem / inp, **{f"err_rem_{q}": float(r[f"err_{q}"]) for q in ml.ROUTES},
                     **{f"err_input_{q}": float(r[f"err_{q}"]) * rem / inp for q in ml.ROUTES}})
    st = {}
    for m in sorted({r["stage_mode"] for r in rows}):
        rr = [r for r in rows if r["stage_mode"] == m]
        v = {n: {q: np.array([r[f"err_{n}_{q}"] for r in rr]) for q in ml.ROUTES} for n in ("rem", "input")}
        lg = {n: {q: np.log10(np.clip(a, 1e-300, np.inf)) for q, a in x.items()} for n, x in v.items()}
        st[m] = {"n": len(rr), "tau_median": float(np.median([r["tau"] for r in rr])),
                 "tau_range": [min(r["tau"] for r in rr), max(r["tau"] for r in rr)],
                 **{f"{n}_median": {q: _median(a) for q, a in v[n].items()} for n in v},
                 **{f"{n}_p95": {q: float(np.quantile(a, 0.95, method="nearest")) for q, a in v[n].items()} for n in v},
                 **{f"log10_{n}": {"gram_minus_cgs": float(np.median(x["gram"] - x["cgs"])),
                                   "cgs_minus_mgs": float(np.median(x["cgs"] - x["mgs"]))} for n, x in lg.items()},
                 "ci": {"gram_minus_cgs": ml._boot_median(lg["input"]["gram"] - lg["input"]["cgs"], B, seed)[1:],
                        "cgs_minus_mgs": ml._boot_median(lg["input"]["cgs"] - lg["input"]["mgs"], B, seed)[1:]},
                 "wins": {"cgs_below_gram": int((v["rem"]["cgs"] < v["rem"]["gram"]).sum()),
                          "mgs_below_cgs": int((v["rem"]["mgs"] < v["rem"]["cgs"]).sum())}}
    manifest.write_csv(os.path.join(d, "p1_r1_fixed_input_audit.csv"), rows)
    manifest.write_json(os.path.join(d, "p1_r1_fixed_input_audit.json"), {"by_stage": st, "source": "p1_fp32_raw_sets.npz, p1_fp32_fixed_span.csv",
                                                                          "bootstrap": {"B": B, "seed": seed}})
    return {"rows": rows, "by_stage": st, "outdir": d}


def fp32_rf(outdir=None, n_modes: int = ml.N_MODES_P1, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS,
            device=None, quick: bool = False) -> dict:
    """커밋된 fp32 RF를 다시 돌려 시드별 저장 집합 진단을 남기고, 저장 직전에 한 번 더 직교화한 RF2를 같은 접두부에서
    모드 `n_modes`까지 잇는다. 두 실행의 차이는 저장 집합의 직교성뿐이다(보고하는 장은 둘 다 한 번 사영)."""
    import torch
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from .run_p1_neural import _cell
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        n_modes, n_seeds, iters = 4, 2, 12
    pre = ml.p1_prefix(n_seeds, iters, dtype=torch.float32, device=device)
    raw, w = ml._pair(pre, torch.float32), _f32(pre["wq"])
    recs, rows, diag, hist = [], [], [], {}
    for arm, passes, storage in (("rf_fp32", 1, "orthogonalized"), ("rf2_fp32", 2, "reorthogonalized")):
        out = sq.solve_sequential(n_modes, df.ProjectionDiagonal(), n_seeds=n_seeds, iters=iters,
                                  dtype=torch.float32, device=device,
                                  stored_arrays=sq.orthogonalize_pair(raw, w, passes), storage=storage)
        for m in range(1 if arm == "rf_fp32" else 3, n_modes + 1):
            src = pre if m <= 2 else out
            r, agg = _cell(src, m, arm, "I0", "gauss", n_ref=n_modes + 4)
            for x, t in zip(r, _tails(src["history"][m - 1])):
                x.update({"dtype": "float32", **t})
            agg.update({"dtype": "float32", "storage": storage if m > 2 else "network"})
            recs += r
            rows.append(agg)
            hist[f"R_{arm}_m{m}"] = np.stack([h[2] for h in src["history"][m - 1]])
        for m in range(3, n_modes + 1):
            S = [_f32(a) for a, _ in out["stored"][:m - 1]]
            diag += [{"arm": arm, "stage_mode": m, "seed": s, **set_diagnostics(torch.stack([a[s] for a in S]), w)}
                     for s in range(n_seeds)]
        print(f"  [E-R2 {arm}] 정답 {[r['correct'] for r in rows if r['arm'] == arm]}", flush=True)
    g = gate([r for r in recs if r["arm"] == "rf_fp32"], _old(d, "p1_rf_fp32_records.jsonl", lambda o: True))
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_rf.csv"), rows)
    manifest.write_jsonl(os.path.join(d, "p1_r1_fp32_rf_records.jsonl"), recs)
    manifest.write_csv(os.path.join(d, "p1_r1_fp32_rf_diag.csv"), diag)
    np.savez_compressed(os.path.join(d, "p1_r1_fp32_rf_hist.npz"), it=np.array([h[0] for h in out["history"][2]]), **hist)
    manifest.write_json(os.path.join(d, "manifest_p1_r1_fp32_rf.json"), manifest.build({
        "driver": "run_paperA_r1.fp32_rf", "launch": launch, "quick": bool(quick), "n_modes": n_modes,
        "n_seeds": n_seeds, "iters": iters, "dtype": "float32",
        "rf_fp32": "rerun of the committed float32 storage-orthogonalization control",
        "rf2_fp32": "the same prefix and rule; every stored state receives a second pass of the same projection, the "
                    "reported field stays the single-pass one",
        "diagnostics": "stored set handed to each stage, per seed, measured in float64 (mgs_defect runs the "
                       "orthonormalization in float32)",
        "reproduction_gate": g, "prespecification": PRESPEC}))
    print(f"[E-R2 RF] 게이트 {g}", flush=True)
    return {"rows": rows, "gate": g, "outdir": d}


def fp32_gram_history(outdir=None, n_modes: int = FP32_TARGET, n_seeds: int = ml.N_SEEDS, iters: int = ml.ITERS,
                      device=None, quick: bool = False) -> dict:
    """커밋된 fp32 그람 갈래를 모드 `n_modes`까지 다시 돌려 꼬리 변화를 남긴다(수렴 허용오차 민감도)."""
    import torch
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from .run_p1_neural import _cell
    from .run_p1_qr import ARM_EXACT
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        n_modes, n_seeds, iters = 3, 4, 20
    out = sq.solve_sequential(n_modes, df.ProjectionExact(), n_seeds=n_seeds, iters=iters, dtype=torch.float32,
                              device=device)
    recs = []
    for m in range(1, n_modes + 1):
        r, _ = _cell(out, m, "gram_fp32", "I0", "gauss", n_ref=14 if not quick else n_modes + 4)
        for x, t in zip(r, _tails(out["history"][m - 1])):
            x.update({"dtype": "float32", **t})
        recs += r
    g = gate(recs, _old(d, "p1_fp32_records.jsonl", lambda o: o["arm"] == ARM_EXACT and int(o["mode"]) <= n_modes))
    manifest.write_jsonl(os.path.join(d, "p1_r1_fp32_gram_records.jsonl"), recs)
    np.savez_compressed(os.path.join(d, "p1_r1_fp32_gram_hist.npz"), it=np.array([h[0] for h in out["history"][-1]]),
                        R=np.stack([h[2] for h in out["history"][-1]]))
    manifest.write_json(os.path.join(d, "manifest_p1_r1_fp32_gram.json"), manifest.build({
        "driver": "run_paperA_r1.fp32_gram_history", "launch": launch, "quick": bool(quick), "n_modes": n_modes,
        "n_seeds": n_seeds, "iters": iters, "dtype": "float32", "reproduction_gate": g, "prespecification": PRESPEC}))
    print(f"[E-R2 그람 이력] 게이트 {g}", flush=True)
    return {"records": recs, "gate": g, "outdir": d}


# ── E-R3: P4 — 정해 준 상관, 5배 예산, 이어 돌리기 ─────────────────────────────────────────────────

def _p4_dims(quick: bool) -> dict:
    return dict(n_per_block=6, width=16, depth=2, n_ref=4) if quick else dict(n_per_block=20, width=64, depth=4, n_ref=8)


def _dense_n(n: int, quick: bool) -> int:
    """보완 2의 블록당 훈련점 수(한 변). 배선 시험에서는 작은 수로 바꾼다."""
    return {40: 8, 30: 7}.get(int(n), int(n)) if quick else int(n)


def _p4_stored(spec: dict, S1, S2, w):
    """셀의 저장 규약대로 모드 3이 넘겨받는 두 상태. basis면 같은 스팬에서 상관만 α/√(1+α²)로 정한다."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    if spec["storage"] == "raw":
        return [S1, S2]
    if spec["storage"] == "projected":
        return [S1, vmap(lambda a, b: pn.PROJECTIONS[spec["rule"]](a, b[None], w))(S2, S1)]
    dot = lambda a, b: (w * (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])).sum(-1)[:, None, None]      # noqa: E731
    q1 = S1 / torch.sqrt(dot(S1, S1))
    u = S2 - dot(S2, q1) * q1
    u = u - dot(u, q1) * q1                                # 두 번 — 쌍이 거의 평행한 시드에서도 정규직교
    q2 = u / torch.sqrt(dot(u, u))
    a = float(spec["alpha"])
    return [q1, (q2 + a * q1) / math.sqrt(1.0 + a * a)]


def _p4_params(d: str, name: str, rule: str, m: int, dims: dict, dev):
    z = np.load(os.path.join(d, name))
    return ml._p4_ensemble(z, rule, m, dims["width"], dims["depth"], dev)


def p4_cells(outdir=None, cells=None, n_seeds: int = ml.N_SEEDS, device=None, quick: bool = False,
             chunk: int = 20_000) -> dict:
    """보관된 모드 1·2의 망(`p4_params_raw.npz`)에서 상태를 되살려 모드 3만 푼다. 셀은 `P4_CELLS`의 이름이다."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    from .run_p4_neural import _reference, _score
    d = manifest.ensure_outdir(outdir)
    dims, dev, nu = _p4_dims(quick), _dev(device), float(pn.P4_GEOMETRY["nu"])
    if quick:
        n_seeds = 2
    names = list(P4_CELLS) if cells is None else list(cells)
    if quick and cells is None:
        names = ["raw_diag_cont", "basis_0.1", "proj_diag_4k", "raw_exact_4k"]
    made = {}
    for cell in names:
        spec, launch = dict({**P4_CELLS, **P4_DENSE_CELLS}[cell]), manifest.launch_provenance()
        dense = spec.pop("n_per_block", None)
        n_block = dims["n_per_block"] if dense is None else _dense_n(dense, quick)
        pre = ("p4_params_raw.npz", spec["rule"]) if dense is None else (f"p4_params_r1_n{dense}_prefix.npz", "diagonal")
        pts, w = pn.quadrature(n_block, dev)
        if quick:
            spec.update(iters=6, **({"continue_to": 12} if "continue_to" in spec else {}))
        rule, iters = spec["rule"], int(spec["iters"])
        last = int(spec.get("continue_to") or iters)
        proj = pn.PROJECTIONS[rule]
        with torch.no_grad():
            S1, S2 = (ml._p4_states(_p4_params(d, *pre, m, dims, dev), pts, chunk) for m in (1, 2))
            st = _p4_stored(spec, S1, S2, w)
            M = ml._p4_mass(torch.stack(st), w)                                   # (2, 시드, 2n_q)
            r = ((M[0] * M[1]).sum(-1).abs()
                 / (torch.linalg.vector_norm(M[0], dim=-1) * torch.linalg.vector_norm(M[1], dim=-1))).cpu().numpy()
        kept = {}

        def fields(it, ens):
            raw = vmap(lambda p: pn._state_one(p, ens.base, pts))(ens.params)
            S = vmap(lambda a, *b: proj(a, torch.stack(b, 0), w))(raw, *st)
            if it == iters:                        # 원래 예산의 끝 — 솔버의 마지막 평가와 같은 연산으로 채점한다
                kept.update(lam=vmap(lambda a: pn._rq_from_state(a, w, nu))(S).clamp_min(0).cpu().numpy(),
                            shapes=S[:, :2].cpu().numpy())
            return ml._p4_mass(raw, w), ml._p4_mass(S, w)

        rec = _Recorder(span_basis(M), fields, (iters, last), every=100 if iters > 4000 else 25)
        out = pn.solve_p4_neural(n_modes=3, n_seeds=n_seeds, iters=iters, projection=rule, device=device,
                                 storage="raw", stored_states=st, on_snapshot=rec, return_params=True,
                                 continue_to=spec.get("continue_to"),
                                 continue_lr=CONTINUE_LR if "continue_to" in spec else None,
                                 n_per_block=n_block, width=dims["width"], depth=dims["depth"])
        ext, lam_ref, shapes = _reference(d, dims["n_ref"], 3.0, 3, out["pts"])
        rows, recs = [], []
        hist = out["history"][2]
        ends = [(iters, dict(out, lam=[None, None, kept["lam"]], shapes=[None, None, kept["shapes"]],
                             history=[[], [], [h for h in hist if h[0] <= iters]]))]
        if last > iters:
            ends.append((last, out))
        for it, o in ends:
            n0 = len(recs)
            _score(o, rows, recs, 3, n_seeds, it, ext, lam_ref, shapes, out["w"], modes=(3,))
            i, tails = rec.it.index(it), _tails(o["history"][2])
            for x in recs[n0:]:
                s = int(x["seed"])
                x.update({"cell": cell, "storage": spec["storage"], "r": float(r[s]), "amp_raw": float(rec.amp[i][s]),
                          "frac_span": float(rec.frac[i][s]), **tails[s],
                          **({"alpha": spec["alpha"]} if "alpha" in spec else {})})
            rows[-1].update({"cell": cell, "storage": spec["storage"], "in_span": int((rec.frac[i] >= 0.5).sum())})
        src = {"raw": "p4_raw_records.jsonl", "projected": "p4_projected_rerun_records.jsonl"}.get(spec["storage"])
        g = {"checked": False, "why": "커밋된 같은 셀이 없다"}
        if src and dense is None and (quick or iters == 4000):
            g = gate([x for x in recs if int(x["iters"]) == iters],
                     _old(d, src, lambda o: o["arm"] == pn.ARM_NAME[rule] and int(o["mode"]) == 3), fields=("Lam", "outcome"))
        manifest.write_csv(os.path.join(d, f"p4_r1_{cell}.csv"), rows)
        manifest.write_jsonl(os.path.join(d, f"p4_r1_{cell}_records.jsonl"), recs)
        np.savez_compressed(os.path.join(d, f"p4_r1_{cell}_traj.npz"), **rec.arrays(hist))
        np.savez_compressed(os.path.join(d, f"p4_params_r1_{cell}.npz"),
                            **{f"{rule}_m3_{k_}": v for k_, v in out["params"][2].items()})
        manifest.write_json(os.path.join(d, f"manifest_p4_r1_{cell}.json"), manifest.build({
            "driver": "run_paperA_r1.p4_cells", "launch": launch, "quick": bool(quick), "cell": cell, **spec,
            "continue_lr": CONTINUE_LR if "continue_to" in spec else None, "n_seeds": n_seeds, **dims, "n_per_block": n_block, "beta": 3.0,
            "prefix": f"mode-1 and mode-2 states re-evaluated from {pre[0]} on the training quadrature",
            "basis": "q1, q2 = mass-orthonormal basis of the stored pair; v1 = q1, v2 = (q2 + alpha q1)/sqrt(1 + "
                     "alpha^2) on all six state components" if spec["storage"] == "basis" else None,
            "seconds": float(out["seconds"]), "params": f"p4_params_r1_{cell}.npz (not in the repository)",
            "reproduction_gate": g, "prespecification": PRESPEC if dense is None else ADDENDUM2}))
        made[cell] = {"rows": rows, "gate": g}
        print(f"  [E-R3 {cell}] " + " | ".join(
            f"{x['iters']}회 정답 {x['correct']} 하위 {x['lower_mode_basin']} 가짜 {x['spurious']} "
            f"비수렴 {x['non_converged']} f≥½ {x['in_span']}" for x in rows) + f" 게이트 {g} {out['seconds']:.0f}s", flush=True)
    return {"cells": made, "outdir": d}


def p4_dense_prefix(n_per_block: int = 40, outdir=None, n_seeds: int = ml.N_SEEDS, device=None, quick: bool = False) -> dict:
    """보완 2 — 훈련점만 늘려 P4 모드 1·2를 처음부터 푼다(대각 규칙, 원시 저장). 같은 구적의 모드 3 셀들이 이 망을 함께 쓴다."""
    from ..neural import p4_neural as pn
    from .run_p4_neural import _reference, _score
    d = manifest.ensure_outdir(outdir)
    launch, dims, n = manifest.launch_provenance(), _p4_dims(quick), _dense_n(n_per_block, quick)
    n_seeds, iters = (2, 6) if quick else (n_seeds, ml.ITERS)
    out = pn.solve_p4_neural(n_modes=2, n_seeds=n_seeds, iters=iters, projection="diagonal", storage="raw", device=device,
                             return_params=True, n_per_block=n, width=dims["width"], depth=dims["depth"])
    ext, lam_ref, shapes = _reference(d, dims["n_ref"], 3.0, 3, out["pts"])
    rows, recs = [], []
    _score(out, rows, recs, 2, n_seeds, iters, ext, lam_ref, shapes, out["w"])
    tails = [_tails(h) for h in out["history"]]
    for x in recs:
        x.update({"storage": "raw", **tails[int(x["mode"]) - 1][int(x["seed"])]})
    stem = f"p4_r1_n{n_per_block}_prefix"
    manifest.write_csv(os.path.join(d, f"{stem}.csv"), rows)
    manifest.write_jsonl(os.path.join(d, f"{stem}_records.jsonl"), recs)
    np.savez_compressed(os.path.join(d, f"p4_params_r1_n{n_per_block}_prefix.npz"),
                        **{f"diagonal_m{m}_{k}": v for m, pm in enumerate(out["params"], start=1) for k, v in pm.items()})
    manifest.write_json(os.path.join(d, f"manifest_{stem}.json"), manifest.build({
        "driver": "run_paperA_r1.p4_dense_prefix", "launch": launch, "quick": bool(quick), "n_seeds": n_seeds, "iters": iters, **dims,
        "n_per_block": n, "beta": 3.0, "rule": "diagonal", "storage": "raw", "modes": [1, 2], "seconds": float(out["seconds"]),
        "params": f"p4_params_r1_n{n_per_block}_prefix.npz (not in the repository)", "prespecification": ADDENDUM2}))
    print(f"  [보완2 접두부 n={n}] " + " | ".join(f"모드{x['mode']} 정답 {x['correct']} 비수렴 {x['non_converged']}" for x in rows) +
          f" {out['seconds']:.0f}s", flush=True)
    return {"rows": rows, "outdir": d}


def p4_dense_fine(outdir=None, device=None, quick: bool = False, chunk: int = 20_000) -> dict:
    """보완 2 — 남긴 망의 고유값과 MAC을 훈련 구적, 8겹 코너 등급 구적, 블록마다 80² 균일 구적에서 잰다(학습 없음).

    뒤의 두 구적은 학습에 쓰지 않은 것이고 점의 배치가 서로 다르다. 저장 집합은 그 구적에서 셀의 규약대로 다시 만든다."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    from .run_p4_neural import _reference
    d = manifest.ensure_outdir(outdir)
    launch, dims, dev, nu = manifest.launch_provenance(), _p4_dims(quick), _dev(device), float(pn.P4_GEOMETRY["nu"])
    rows = []
    for N in (40, 30):
        pre = f"p4_params_r1_n{N}_prefix.npz"
        if not os.path.exists(os.path.join(d, pre)):
            continue
        names = [c for c, s in P4_DENSE_CELLS.items() if s["n_per_block"] == N and os.path.exists(os.path.join(d, f"p4_params_r1_{c}.npz"))]
        quads = {"train": pn.quadrature(_dense_n(N, quick), "cpu"), "uniform": pn.quadrature(12 if quick else 80, "cpu"),
                 "graded": pn.quadrature_graded(6 if quick else ml.ADF_N_PER_CELL, 2 if quick else 8, device="cpu")}
        for rule_, (pts, w) in quads.items():
            ext, lam_ref, shapes = _reference(d, dims["n_ref"], 3.0, 3, pts.numpy())
            sw = torch.sqrt(w)
            F = torch.stack([torch.cat([torch.as_tensor(x[0]) * sw, torch.as_tensor(x[1]) * sw]) for x in shapes]).to(dev)
            F, pts, w = F / torch.linalg.vector_norm(F, dim=1, keepdim=True), pts.to(dev), w.to(dev)

            def score(name, m, S):
                lam, A = vmap(lambda a: pn._rq_from_state(a, w, nu))(S).cpu().numpy(), ml._p4_mass(S, w)
                mac = ((A @ F.T) ** 2 / (A * A).sum(-1, keepdim=True)).cpu().numpy()
                target = ext.get(m, float(lam_ref[m - 1]))
                for s in range(len(lam)):
                    j = int(np.argmax(mac[s]))
                    rows.append({"cell": name, "mode": m, "seed": s, "rule": rule_, "n_pts": int(len(w)), "Lam": float(lam[s]),
                                 "e_lam": abs(float(lam[s]) - target) / target, "mac": float(mac[s, j]), "matched_mode": j + 1,
                                 "mac_mode1": float(mac[s, 0])})

            with torch.no_grad():
                S1, S2 = (ml._p4_states(_p4_params(d, pre, "diagonal", m, dims, dev), pts, chunk) for m in (1, 2))
                score(f"n{N}_prefix", 1, S1)
                score(f"n{N}_prefix", 2, vmap(lambda a, b: pn.PROJECTIONS["diagonal"](a, b[None], w))(S2, S1))
                for c in names:
                    spec = P4_DENSE_CELLS[c]
                    R = ml._p4_states(_p4_params(d, f"p4_params_r1_{c}.npz", spec["rule"], 3, dims, dev), pts, chunk)
                    score(c, 3, vmap(lambda a, *b: pn.PROJECTIONS[spec["rule"]](a, torch.stack(b, 0), w))(R, *_p4_stored(spec, S1, S2, w)))
    manifest.write_csv(os.path.join(d, "p4_r1_dense_fine.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_p4_r1_dense_fine.json"), manifest.build({
        "driver": "run_paperA_r1.p4_dense_fine", "launch": launch, "quick": bool(quick),
        "rules": {"train": "the training rule of the cell", "graded": "eight-layer corner-graded composite rule (97,200 points)",
                  "uniform": "80 x 80 Gauss points per block (19,200 points)"}, "prespecification": ADDENDUM2}))
    return {"rows": rows, "outdir": d}


def half_energy_area(density, w) -> float:
    """변형에너지의 절반을 담는 가장 작은 영역의 넓이 비율 — 밀도가 큰 점부터 채운다."""
    density, w = np.asarray(density, float), np.asarray(w, float)
    o = np.argsort(-density, kind="stable")
    cum = np.cumsum((density * w)[o])
    k = int(np.searchsorted(cum, 0.5 * cum[-1] * (1.0 - 1e-12))) + 1
    return float(w[o][:k].sum() / w.sum())


def p4_energy_spread(outdir=None, n_fine: int = 200, device=None, quick: bool = False, chunk: int = 20_000) -> dict:
    """모드 3 장의 변형에너지가 얼마나 좁은 곳에 몰려 있는가 — 블록마다 `n_fine`² 가우스에서 잰다(학습 없음)."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    d = manifest.ensure_outdir(outdir)
    launch, dims, dev, nu = manifest.launch_provenance(), _p4_dims(quick), _dev(device), float(pn.P4_GEOMETRY["nu"])
    n_fine = 16 if quick else n_fine
    pts, w = pn.quadrature(n_fine, dev)
    P, wn, c_, rows = pts.cpu().numpy(), w.cpu().numpy(), 1.0 / (1.0 - nu ** 2), []
    for cell, spec in {"proj_diag_4k": P4_CELLS["proj_diag_4k"], **P4_DENSE_CELLS}.items():
        N = spec.get("n_per_block")
        pre = ("p4_params_raw.npz", spec["rule"]) if N is None else (f"p4_params_r1_n{N}_prefix.npz", "diagonal")
        if not os.path.exists(os.path.join(d, f"p4_params_r1_{cell}.npz")):
            continue
        with torch.no_grad():
            S1, S2 = (ml._p4_states(_p4_params(d, *pre, m, dims, dev), pts, chunk) for m in (1, 2))
            R = ml._p4_states(_p4_params(d, f"p4_params_r1_{cell}.npz", spec["rule"], 3, dims, dev), pts, chunk)
            S = vmap(lambda a, *b: pn.PROJECTIONS[spec["rule"]](a, torch.stack(b, 0), w))(R, *_p4_stored(spec, S1, S2, w))
            ux, uy, vx, vy = (S[:, i] for i in range(2, 6))
            dens = (c_ * (ux ** 2 + vy ** 2 + 2.0 * nu * ux * vy + 0.5 * (1.0 - nu) * (uy + vx) ** 2)).cpu().numpy()      # `_rq_from_state`의 피적분함수
        for s, e in enumerate(dens):
            i = int(np.argmax(e))
            rows.append({"cell": cell, "seed": s, "half_energy_area": half_energy_area(e, wn), "peak_x": float(P[i, 0]), "peak_y": float(P[i, 1])})
    manifest.write_csv(os.path.join(d, "p4_r1_energy_spread.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_p4_r1_energy_spread.json"), manifest.build({
        "driver": "run_paperA_r1.p4_energy_spread", "launch": launch, "quick": bool(quick), "n_fine": n_fine,
        "half_energy_area": "smallest share of the domain area that carries half of the strain energy of the mode-3 field", "prespecification": ADDENDUM2}))
    return {"rows": rows, "outdir": d}


def p4_relevel(outdir=None, cells=None, levels=(0, 8), n_per_cell: int = ml.ADF_N_PER_CELL, device=None,
               quick: bool = False, chunk: int = 20_000) -> dict:
    """남긴 모드 3의 망을 코너 등급 구적에서 다시 잰다 — 저장 집합도 그 구적에서 셀의 규약대로 다시 만든다."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    dims, dev, nu = _p4_dims(quick), _dev(device), float(pn.P4_GEOMETRY["nu"])
    if quick:
        levels, n_per_cell = (0, 2), dims["n_per_block"]
    names = [c for c in (cells or P4_CELLS) if os.path.exists(os.path.join(d, f"p4_params_r1_{c}.npz"))]
    rows = []
    for L in levels:
        pts, w = (t.to(dev) for t in pn.quadrature_graded(n_per_cell, L, device="cpu"))
        for cell in names:
            spec = P4_CELLS[cell]
            with torch.no_grad():
                S1, S2 = (ml._p4_states(_p4_params(d, "p4_params_raw.npz", spec["rule"], m, dims, dev), pts, chunk)
                          for m in (1, 2))
                S3 = ml._p4_states(_p4_params(d, f"p4_params_r1_{cell}.npz", spec["rule"], 3, dims, dev), pts, chunk)
                S = vmap(lambda a, *b: pn.PROJECTIONS[spec["rule"]](a, torch.stack(b, 0), w))(
                    S3, *_p4_stored(spec, S1, S2, w))
                lam = vmap(lambda a: pn._rq_from_state(a, w, nu))(S).cpu().numpy()
            rows += [{"cell": cell, "seed": s, "level": L, "n_pts": int(len(w)), "Lam": float(v)}
                     for s, v in enumerate(lam)]
    manifest.write_csv(os.path.join(d, "p4_r1_relevel.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_p4_r1_relevel.json"), manifest.build({
        "driver": "run_paperA_r1.p4_relevel", "launch": launch, "quick": bool(quick), "levels": list(levels),
        "n_per_cell": n_per_cell, "cells": names, "rule": "only the eigenvalue criterion is re-evaluated; convergence "
        "and mode identity stay those of the training quadrature, as in the committed audit", "prespecification": PRESPEC}))
    return {"rows": rows, "outdir": d}


def p4_refined_mac(outdir=None, levels=(0, 8), n_per_cell: int = ml.ADF_N_PER_CELL, device=None, quick: bool = False,
                   chunk: int = 20_000) -> dict:
    """보완 1 — 두 저장 정책(커밋된 망)과 새 셀의 고유값과 **MAC**을 모두 코너 등급 구적에서 다시 잰다.

    10월의 재채점은 고유값만 정밀 구적으로 바꾸고 MAC은 훈련 구적의 값을 썼다. 여기서는 FEM 기준 모드 1–6을 같은 점에서
    평가해 MAC과 대응 모드까지 다시 구한다. 수렴 판정은 학습 이력의 것이다."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    from .run_p4_neural import _reference
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    dims, dev, nu = _p4_dims(quick), _dev(device), float(pn.P4_GEOMETRY["nu"])
    if quick:
        levels, n_per_cell = (0, 2), dims["n_per_block"]
    conv = {}
    for src, f in (("raw", "p4_raw_records.jsonl"), ("projected", "p4_projected_rerun_records.jsonl")):
        conv.update({(src, r["arm"], int(r["mode"]), int(r["seed"])): r["outcome"] != "non_converged" for r in _old(d, f, lambda o: True)})
    cells = [c for c in P4_CELLS if os.path.exists(os.path.join(d, f"p4_params_r1_{c}.npz"))]
    for c in cells:
        rr = ml._load(d, f"p4_r1_{c}_records.jsonl")
        last = max(int(r["iters"]) for r in rr)
        conv.update({(c, r["arm"], 3, int(r["seed"])): r["outcome"] != "non_converged" for r in rr if int(r["iters"]) == last})
    rows = []
    for L in levels:
        pts, w = pn.quadrature_graded(n_per_cell, L, device="cpu")
        ext, lam_ref, shapes = _reference(d, dims["n_ref"], 3.0, 3, pts.numpy())
        sw = torch.sqrt(w)
        F = torch.stack([torch.cat([torch.as_tensor(x[0]) * sw, torch.as_tensor(x[1]) * sw]) for x in shapes]).to(dev)
        F = F / torch.linalg.vector_norm(F, dim=1, keepdim=True)
        pts, w = pts.to(dev), w.to(dev)

        def score(source, rule, m, S):
            lam = vmap(lambda a: pn._rq_from_state(a, w, nu))(S).cpu().numpy()
            A = ml._p4_mass(S, w)
            mac = ((A @ F.T) ** 2 / (A * A).sum(-1, keepdim=True)).cpu().numpy()
            for s in range(len(lam)):
                j = int(np.argmax(mac[s])) + 1
                r = {"source": source, "rule": rule, "mode": m, "seed": s, "level": int(L), "n_pts": int(len(w)), "Lam": float(lam[s]),
                     "e_lam": abs(float(lam[s]) - ext.get(m, float(lam_ref[m - 1]))) / ext.get(m, float(lam_ref[m - 1])),
                     "mac": float(mac[s, j - 1]), "matched_mode": j, "mac_mode1": float(mac[s, 0])}
                rows.append({**r, "outcome": reclassify(r, conv[(source, pn.ARM_NAME[rule], m, s)])})

        with torch.no_grad():
            for rule in ml.P4_ARMS:
                proj = pn.PROJECTIONS[rule]
                for source, f in (("raw", "p4_params_raw.npz"), ("projected", "p4_params_projected.npz")):
                    if not os.path.exists(os.path.join(d, f)) or (source, pn.ARM_NAME[rule], 1, 0) not in conv:
                        continue
                    stored = []
                    for m in (1, 2, 3):
                        R = ml._p4_states(_p4_params(d, f, rule, m, dims, dev), pts, chunk)
                        S = vmap(lambda a, *b: proj(a, torch.stack(b, 0), w))(R, *stored) if stored else R
                        score(source, rule, m, S)
                        stored.append(R if source == "raw" else S)
            for c in cells:
                rule = P4_CELLS[c]["rule"]
                S1, S2 = (ml._p4_states(_p4_params(d, "p4_params_raw.npz", rule, m, dims, dev), pts, chunk) for m in (1, 2))
                R = ml._p4_states(_p4_params(d, f"p4_params_r1_{c}.npz", rule, 3, dims, dev), pts, chunk)
                score(c, rule, 3, vmap(lambda a, *b: pn.PROJECTIONS[rule](a, torch.stack(b, 0), w))(R, *_p4_stored(P4_CELLS[c], S1, S2, w)))
    manifest.write_csv(os.path.join(d, "p4_r1_refined_mac.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_p4_r1_refined_mac.json"), manifest.build({
        "driver": "run_paperA_r1.p4_refined_mac", "launch": launch, "quick": bool(quick), "levels": list(levels), "n_per_cell": n_per_cell,
        "sources": "raw, projected: the archived October networks (three rules, modes 1-3); the rest: the new mode-3 cells",
        "scoring": "eigenvalue, MAC and matched mode (graded Q2 FEM modes 1-6 evaluated at the same points) on the graded "
                   "quadrature; convergence from the training history", "prespecification": ADDENDUM}))
    return {"rows": rows, "outdir": d}


# ── E-R4: 같은 CPU 한 코어에서 잰 시간 ────────────────────────────────────────────────────────────

def cpu_times(outdir=None, reps: int = 3, iters: int = ml.ITERS, threads: int = 1, reps_short: int = 21,
              quick: bool = False) -> dict:
    """학습(시드 1개, 모드 1–3), 비용표의 고전 풀이, 승인 검사를 같은 프로세스·같은 스레드 수로 잰다."""
    import torch
    from ..bases.monomial import MonomialBasis
    from ..neural import core
    from ..neural import deflation as df
    from ..neural import p4_neural as pn
    from ..neural import sequential as sq
    from ..neural.net import EnsembleMLP
    from ..problems import p1_beam as p1
    from ..problems import p4_lshape as p4
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        reps, iters, reps_short = 1, 4, 2
    torch.set_num_threads(int(threads))
    rows = []

    def add(problem, item, ts, **kw):
        ts = sorted(float(t) for t in ts)
        rows.append({"problem": problem, "item": item, **kw, "reps": len(ts), "threads": int(threads),
                     "seconds_median": float(np.median(ts)), "seconds_min": ts[0], "seconds_max": ts[-1]})
        print(f"  [E-R4 {problem} {item} {kw}] 중앙 {rows[-1]['seconds_median']:.4g} s", flush=True)

    def timed(fn, n):
        fn()                                                  # 예열 — 첫 호출의 추적·캐시 비용은 재지 않는다
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return ts

    small = _p4_dims(quick)
    runs = {"P1": [sq.solve_sequential(3, df.ProjectionExact(), n_seeds=1, iters=iters, device="cpu")["stage_seconds"]
                   for _ in range(reps)]}
    runs["P4"] = [pn.solve_p4_neural(n_modes=3, n_seeds=1, iters=iters, projection="exact", device="cpu",
                                     n_per_block=small["n_per_block"], width=small["width"],
                                     depth=small["depth"])["stage_seconds"] for _ in range(reps)]
    for problem, per in runs.items():
        for m in (1, 2, 3):
            add(problem, "neural_stage", [s[m - 1] for s in per], mode=m, iters=iters, solver="exact projection")
    add("P1", "classical", timed(lambda: p1.solve(MonomialBasis(8), n_q=16, n_modes=6), reps_short), solver="monomial_raw, 8 dof")
    for n, beta, dof in ((4, 1.0, 322), (8, 3.0, 1410)):
        add("P4", "classical", timed(lambda: p4.solve(n, beta=beta, n_modes=6), reps_short), solver=f"graded Q2 (beta={beta}), {dof} dof")
    # 승인 검사 — 망의 값과 무관한 시간이므로 초기 망으로 잰다. 사슬의 k번째 단계가 하는 일을 k = 1…3에서 잰다.
    nets = [EnsembleMLP(1, seed=k, device="cpu") for k in range(3)]
    (x1, w1), (x2, w2) = core.gauss_nodes(256, "cpu"), core.gauss_nodes(512, "cpu")
    with torch.no_grad():
        arr = [core.eval_phi(e, x1) for e in nets]
        for k in (1, 2, 3):
            P = torch.stack([a[0] for a, _ in arr[:k]])
            PD = torch.stack([b[0] for _, b in arr[:k]])

            def field():
                f, f2 = (t[0] for t in core.eval_phi(nets[k - 1], x1))
                return df.ProjectionExact().apply(f, f2, P[:k - 1], PD[:k - 1], w1)[:2] if k > 1 else (f, f2)

            def second():
                A = [tuple(t[0] for t in core.eval_phi(e, x2)) for e in nets[:k]]
                f, f2 = A[-1]
                if k > 1:
                    f, f2, _ = df.ProjectionExact().apply(f, f2, torch.stack([a for a, _ in A[:-1]]),
                                                          torch.stack([b for _, b in A[:-1]]), w2)
                return float(core.rayleigh(f, f2, w2))

            f, f2 = field()
            lam = np.array([float(core.rayleigh(f, f2, w1)) ** 0.25])
            checks = {"check_field": field, "check_defect": lambda: sq.diagonal_operator_gap(P, w1),
                      "check_score": lambda: sq.classify_stage(f.numpy()[None], lam, target=k, xs=x1.numpy(), wq=w1.numpy()),
                      "check_second_rule": second}
            for name, fn in checks.items():
                add("P1", name, timed(fn, reps_short), mode=k)
    manifest.write_csv(os.path.join(d, "r1_cpu_times.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_r1_cpu_times.json"), manifest.build({
        "driver": "run_paperA_r1.cpu_times", "launch": launch, "quick": bool(quick), "reps": reps, "iters": iters,
        "reps_short": reps_short, "threads": int(threads), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "checks": "check_field = evaluate the stage network and its curvature at 256 nodes and deflate; check_defect = "
                  "||I - C||_2 of the stored set; check_score = eigenvalue error and MAC against 14 reference modes, "
                  "including their evaluation; check_second_rule = re-evaluate all k networks on 512 nodes, deflate and "
                  "recompute the quotient", "prespecification": PRESPEC}))
    return {"rows": rows, "threads": int(threads), "outdir": d}


def cpu_times_curriculum(outdir=None, reps: int = 3, iters: int = ml.ITERS, threads: int = 1, quick: bool = False) -> dict:
    """보완 1 — 비용표의 P1 행이 쓰는 커리큘럼 갈래를 같은 CPU 조건에서 잰다(시드 1개, 모드 1–3)."""
    import torch
    from ..neural import deflation as df
    from ..neural.curriculum import solve_curriculum
    d = manifest.ensure_outdir(outdir)
    launch = manifest.launch_provenance()
    if quick:
        reps, iters = 1, 4
    torch.set_num_threads(int(threads))
    per = [solve_curriculum(3, df.ProjectionExact(), n_seeds=1, iters=iters, device="cpu")["stage_seconds"] for _ in range(reps)]
    rows = []
    for m in (1, 2, 3):
        ts = sorted(float(x[m - 1]) for x in per)
        rows.append({"problem": "P1", "item": "neural_stage", "mode": m, "iters": iters, "solver": "c_curriculum", "reps": len(ts),
                     "threads": int(threads), "seconds_median": float(np.median(ts)), "seconds_min": ts[0], "seconds_max": ts[-1]})
        print(f"  [E-R4 커리큘럼 m{m}] 중앙 {rows[-1]['seconds_median']:.4g} s", flush=True)
    manifest.write_csv(os.path.join(d, "r1_cpu_times_curriculum.csv"), rows)
    manifest.write_json(os.path.join(d, "manifest_r1_cpu_times_curriculum.json"), manifest.build({
        "driver": "run_paperA_r1.cpu_times_curriculum", "launch": launch, "quick": bool(quick), "reps": reps, "iters": iters,
        "threads": int(threads), "cpu_affinity": sorted(os.sched_getaffinity(0)), "prespecification": ADDENDUM}))
    return {"rows": rows, "outdir": d}


# ── 판정 ────────────────────────────────────────────────────────────────────────────────

def _vec(recs, f, n_seeds: int) -> np.ndarray:
    by = {int(r["seed"]): f(r) for r in recs}
    if sorted(by) != list(range(n_seeds)):
        raise ValueError(f"시드가 0..{n_seeds - 1}이 아니다: {sorted(by)[:5]}…")
    return np.array([by[s] for s in range(n_seeds)], float)


def _ok(recs, n: int) -> np.ndarray:
    return _vec(recs, lambda r: r["outcome"] == "correct", n)


def _contrast(a, b, B: int, seed: int) -> dict:
    ci = ml.paired_bootstrap(a, b, B, seed)
    d_ = (np.asarray(a) - np.asarray(b)).astype(int)
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "difference_ci": ci, "verdict": ml.rule(ci),
            "n_plus": int((d_ > 0).sum()), "n_minus": int((d_ < 0).sum()), "p_exact": signflip_p(d_)}


def _counts(recs) -> dict:
    c = {o: sum(r["outcome"] == o for r in recs) for o in mt.OUTCOMES}
    if recs and "frac_span" in recs[0]:
        c["in_span"] = sum(float(r["frac_span"]) >= 0.5 for r in recs)
    return c


def _small_r_stats(d: str, B: int, seed: int) -> tuple:
    recs = ml._load(d, "p1_r1_small_r_records.jsonl")
    n = len({int(r["seed"]) for r in recs})
    cell = {}
    for r in recs:
        cell.setdefault((int(r["budget"]), float(r["alpha"])), []).append(r)
    budgets = sorted({b for b, _ in cell})
    grid = sorted(a for a in {a for _, a in cell} if a > 0 and all((b, a) in cell for b in budgets))
    S = {b: sum(_ok(cell[(b, a)], n) for a in grid) for b in budgets}
    stay = {b: sum(_vec(cell[(b, a)], lambda r: float(r["frac_span"]) < 0.5, n) for a in grid) for b in budgets}
    rng = np.random.default_rng(seed).integers(0, n, size=(min(B, 5000), n))
    r50 = {}
    for b in budgets:
        al = sorted(a for bb, a in cell if bb == b and a > 0)
        rs = [a / math.sqrt(1 + a * a) for a in al]
        M = np.stack([_ok(cell[(b, a)], n) for a in al])
        bt = np.array([transition(rs, M[:, i].mean(1)) for i in rng])
        r50[str(b)] = {"r50": transition(rs, M.mean(1)), "ci": [float(np.quantile(bt, q, method="nearest")) for q in (0.025, 0.975)]}
    out = {"counts": {str(b): {f"{a:g}": _counts(cell[(b, a)]) for a in sorted(a for bb, a in cell if bb == b)} for b in budgets},
           "grid": grid, "S_mean": {str(b): float(S[b].mean()) for b in budgets}, "transition": r50,
           "amp_median": {str(b): {f"{a:g}": float(np.median([float(r["amp_raw"]) for r in cell[(b, a)]]))
                                   for a in sorted(a for bb, a in cell if bb == b)} for b in budgets},
           "identity_max_abs": max(abs(float(r["frac_span"]) - (x := (float(r["r"]) * float(r["amp_raw"])) ** 2) / (1 + x))
                                   for r in recs), "contrasts": {}}
    for hi, lo in zip(budgets[1:], budgets[:-1]):
        out["contrasts"][f"{hi}-{lo}"] = {"correct": _contrast(S[hi], S[lo], B, seed), "outside_span": _contrast(stay[hi], stay[lo], B, seed)}
    prim = ({"R1_budget_shift": out["contrasts"]["20000-4000"]["correct"]} if "20000-4000" in out["contrasts"] else {})
    return out, prim


def _auc_table(diag, ok, B: int, seed: int) -> dict:
    """실패한 시드의 진단값이 성공한 시드보다 클 확률과 ‖I − C‖₂ 대비 차이(시드 부트스트랩)."""
    keys = ("dev_identity", "kappa_gram_times_eps", "mgs_defect")
    X = {k: np.array([float(diag[s][k]) for s in range(len(ok))]) for k in keys}
    bad = ok == 0
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(min(B, 5000)):
        i = rng.integers(0, len(ok), len(ok))
        bs.append([auc(X[k][i][bad[i]], X[k][i][~bad[i]]) for k in keys])
    bs = np.array(bs)
    q = lambda v: [float(x) for x in np.nanquantile(v, (0.025, 0.975))] if np.isfinite(v).any() else [float("nan")] * 2   # noqa: E731
    return {"n_fail": int(bad.sum()), "n_success": int((~bad).sum()),
            "auc": {k: {"value": auc(X[k][bad], X[k][~bad]), "ci": q(bs[:, j])} for j, k in enumerate(keys)},
            "dev_identity_minus": {k: {"value": auc(X[keys[0]][bad], X[keys[0]][~bad]) - auc(X[k][bad], X[k][~bad]),
                                       "ci": q(bs[:, 0] - bs[:, j])} for j, k in enumerate(keys) if j}}


def _fp32_prefix_stats(d: str, B: int, seed: int) -> tuple:
    recs = ml._load(d, "p1_r1_fp32_prefix_records.jsonl")
    n, t = len({int(r["seed"]) for r in recs}), max(int(r["mode"]) for r in recs)
    by = {a: [r for r in recs if r["arm"] == a and int(r["mode"]) == t] for a in ("gram", "cgs", "cgs2", "mgs")}
    ok = {a: _ok(v, n) for a, v in by.items()}
    con = {f"{a}_minus_{b}": _contrast(ok[a], ok[b], B, seed)
           for a, b in (("cgs", "gram"), ("mgs", "cgs"), ("cgs2", "cgs"), ("mgs", "gram"), ("cgs2", "mgs"))}
    dg = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix_diag.csv"))
    med = {a: {k: float(np.median([float(r[k]) for r in dg if r["arm"] == a]))
               for k in ("dev_identity", "kappa_gram_times_eps", "mgs_defect", "frac_span", "amp_raw")} for a in by}
    chk = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix_fp64_check.csv"))
    pre = [r for r in recs if r["arm"] == "prefix_mgs" and int(r["mode"]) < t]
    out = {"target": t, "correct": {a: int(v.sum()) for a, v in ok.items()}, "counts": {a: _counts(v) for a, v in by.items()},
           "contrasts": con, "diagnostics_median": med,
           "prefix_correct_fp32": sum(r["outcome"] == "correct" for r in pre), "prefix_cells": len(pre),
           "prefix_correct_fp64": sum(r["outcome_fp64"] == "correct" for r in chk),
           "cgs_auc": _auc_table({int(r["seed"]): r for r in dg if r["arm"] == "cgs"}, ok["cgs"], B, seed)}
    return out, ({f"R2_{k}": con[k] for k in ("cgs_minus_gram", "mgs_minus_cgs", "cgs2_minus_cgs")} if t == FP32_TARGET else {})


def _fp32_rf_stats(d: str, B: int, seed: int) -> dict:
    recs = ml._load(d, "p1_r1_fp32_rf_records.jsonl")
    n = len({int(r["seed"]) for r in recs})
    get = lambda a, m: [r for r in recs if r["arm"] == a and int(r["mode"]) == m]                   # noqa: E731
    modes = sorted({int(r["mode"]) for r in recs if r["arm"] == "rf2_fp32"})
    dg = manifest.read_csv(os.path.join(d, "p1_r1_fp32_rf_diag.csv"))
    med = {a: {m: {k: float(np.median([float(r[k]) for r in dg if r["arm"] == a and int(r["stage_mode"]) == m]))
                   for k in ("dev_identity", "kappa_gram_times_eps", "mgs_defect")} for m in modes} for a in ("rf_fp32", "rf2_fp32")}
    return {"counts": {a: {m: _counts(get(a, m)) for m in modes} for a in ("rf_fp32", "rf2_fp32")}, "diagnostics_median": med,
            "rf2_minus_rf": {m: _contrast(_ok(get("rf2_fp32", m), n), _ok(get("rf_fp32", m), n), B, seed) for m in modes},
            "auc_by_stage": {m: _auc_table({int(r["seed"]): r for r in dg if r["arm"] == "rf_fp32" and int(r["stage_mode"]) == m},
                                           _ok(get("rf_fp32", m), n), B, seed) for m in modes}}


def _order(raw, ref, n: int) -> dict:
    """사영 저장에서 정답인 시드 가운데, 원시 저장에서 잃은 시드와 지킨 시드를 저장 쌍 상관 r로 가를 수 있는가."""
    from scipy.stats import mannwhitneyu
    r = _vec(raw, lambda x: float(x["r"]), n)
    a, b = _ok(raw, n), _ok(ref, n)
    lost, kept = r[(b == 1) & (a == 0)], r[(b == 1) & (a == 1)]
    out = {"n_reference_correct": int(b.sum()), "n_lost": len(lost), "n_kept": len(kept), "auc": auc(lost, kept)}
    if len(lost) and len(kept):
        out.update({"max_r_kept": float(kept.max()), "min_r_lost": float(lost.min()),
                    "p_exact": float(mannwhitneyu(lost, kept, alternative="two-sided", method="exact").pvalue)})
    return out


def _p4_stats(d: str, B: int, seed: int) -> tuple:
    cells = {}
    for c in P4_CELLS:
        p = os.path.join(d, f"p4_r1_{c}_records.jsonl")
        if os.path.exists(p):
            cells[c] = ml._load(d, os.path.basename(p))
    if not cells:
        raise FileNotFoundError("p4_r1_*")
    n = len({int(r["seed"]) for r in next(iter(cells.values()))})
    at = lambda c, it: [r for r in cells[c] if int(r["iters"]) == it]                                # noqa: E731
    out = {"cells": {c: {str(it): _counts(at(c, it)) for it in sorted({int(r["iters"]) for r in v})} for c, v in cells.items()},
           "gates": {}, "assigned": {}, "order": {}}
    for c in cells:
        m = os.path.join(d, f"manifest_p4_r1_{c}.json")
        if os.path.exists(m):
            out["gates"][c] = json.load(open(m, encoding="utf-8"))["reproduction_gate"]
    prim = {}
    short = min(int(r["iters"]) for v in cells.values() for r in v)
    long_ = max(int(r["iters"]) for v in cells.values() for r in v)
    base = [c for c in cells if c.startswith("basis_")]
    for c in base:
        out["assigned"][c.split("_")[1]] = _counts(at(c, short))
    if {"basis_0.03", "basis_0.1"} <= set(cells):
        prim["R3_assigned_r"] = out["assigned_contrast"] = _contrast(_ok(at("basis_0.03", short), n), _ok(at("basis_0.1", short), n), B, seed)
    if {"raw_diag_cont", "proj_diag_4k"} <= set(cells):
        a, b = at("raw_diag_cont", short), at("proj_diag_4k", short)
        out["order"]["4k"] = _order(a, b, n)
        lost = [s for s in range(n) if _ok(b, n)[s] == 1 and _ok(a, n)[s] == 0]
        end = {int(r["seed"]): r for r in at("raw_diag_cont", long_)}
        beg = {int(r["seed"]): r for r in a}
        tr = {}
        for s in lost:
            k = f"{beg[s]['outcome']} -> {end[s]['outcome']}"
            tr[k] = tr.get(k, 0) + 1
        nc = [s for s in lost if beg[s]["outcome"] == "non_converged"]
        out["continuation"] = {"lost_seeds": lost, "transitions": tr, "n_non_converged_lost": len(nc),
                               "of_these_lower_mode_at_end": sum(end[s]["outcome"] == "lower_mode_basin" for s in nc),
                               "of_these_in_span_at_end": sum(float(end[s]["frac_span"]) >= 0.5 for s in nc),
                               "kept_then": int(sum(_ok(a, n))), "kept_at_end": int(sum(_ok(at("raw_diag_cont", long_), n)))}
    if {"raw_diag_20k", "proj_diag_20k"} <= set(cells):
        a, b = at("raw_diag_20k", long_), at("proj_diag_20k", long_)
        prim["R3_storage_20k"] = out["storage_20k"] = _contrast(_ok(a, n), _ok(b, n), B, seed)
        out["order"]["20k"] = _order(a, b, n)
        if "raw_exact_20k" in cells:
            out["exact_20k_minus_projected_20k"] = _contrast(_ok(at("raw_exact_20k", long_), n), _ok(b, n), B, seed)
    rl = os.path.join(d, "p4_r1_relevel.csv")
    if os.path.exists(rl):
        rr = manifest.read_csv(rl)
        hi = max(int(r["level"]) for r in rr)
        out["relevel"] = {"level": hi, "correct": {}}
        for c, v in cells.items():
            last = {int(r["seed"]): r for r in at(c, max(int(r["iters"]) for r in v))}
            lam = {int(r["seed"]): float(r["Lam"]) for r in rr if r["cell"] == c and int(r["level"]) == hi}
            if lam:
                new = {s: reclassify(dict(x, e_lam=abs(lam[s] - x["Lam_ref"]) / x["Lam_ref"]), x["outcome"] != "non_converged")
                       for s, x in last.items()}
                out["relevel"]["correct"][c] = [sum(x["outcome"] == "correct" for x in last.values()), sum(v_ == "correct" for v_ in new.values())]
    return out, prim


TOL_CELLS = {      # 이름: (기록 파일, 고르는 조건) — 모두 커밋된 기록과 비트 대조한 재실행이거나 이번에 새로 돌린 셀이다
    "p1_a_prime": ("p1_r1_history_records.jsonl", lambda r: r["arm"] == ml.FROZEN["a_prime"]),
    "p1_rf": ("p1_r1_history_records.jsonl", lambda r: r["arm"] == ml.FROZEN["rf"]),
    "p1_b": ("p1_r1_history_records.jsonl", lambda r: r["arm"] == ml.FROZEN["b"]),
    "fp32_gram": ("p1_r1_fp32_gram_records.jsonl", lambda r: int(r["mode"]) == FP32_TARGET),
    "fp32_rf": ("p1_r1_fp32_rf_records.jsonl", lambda r: r["arm"] == "rf_fp32" and int(r["mode"]) == FP32_TARGET),
    "fp32_mgs": ("p1_r1_fp32_prefix_records.jsonl", lambda r: r["arm"] == "prefix_mgs" and int(r["mode"]) == FP32_TARGET),
    **{f"fp32_common_{a}": ("p1_r1_fp32_prefix_records.jsonl", lambda r, a=a: r["arm"] == a) for a in ("gram", "cgs", "cgs2", "mgs")},
    "p4_raw_diag_4k": ("p4_r1_raw_diag_cont_records.jsonl", lambda r: int(r["iters"]) < int(r.get("_last", 10 ** 9))),
    **{f"p4_{c}": (f"p4_r1_{c}_records.jsonl", lambda r: True) for c in P4_CELLS if c != "raw_diag_cont"},
}
TOL_CONTRASTS = {"p1_storage": ("p1_rf", "p1_a_prime"), "fp32_rf_gram": ("fp32_rf", "fp32_gram"), "fp32_mgs_rf": ("fp32_mgs", "fp32_rf"),
                 "fp32_common_cgs_gram": ("fp32_common_cgs", "fp32_common_gram"), "fp32_common_mgs_cgs": ("fp32_common_mgs", "fp32_common_cgs"),
                 "fp32_common_cgs2_cgs": ("fp32_common_cgs2", "fp32_common_cgs"), "p4_storage": ("p4_proj_diag_4k", "p4_raw_diag_4k"),
                 "p4_storage_20k": ("p4_proj_diag_20k", "p4_raw_diag_20k"), "p4_assigned": ("p4_basis_0.03", "p4_basis_0.1")}


def _contrast_cells(d: str) -> dict:
    """`TOL_CELLS`의 셀마다 시드 순으로 정렬한 기록 — 있는 것만."""
    out = {}
    for name, (f, keep) in TOL_CELLS.items():
        if os.path.exists(os.path.join(d, f)):
            rr = ml._load(d, f)
            top = max(int(r["iters"]) for r in rr)
            rr = sorted((r for r in rr if keep(dict(r, _last=top))), key=lambda r: int(r["seed"]))
            if rr:
                out[name] = rr
    return out


def gate_grid_from(d: str) -> dict:
    """보완 1 — 주 대비를 e_λ 문턱 × MAC 문턱 × (수렴 문 있음·없음)의 격자에서 다시 센다(사후 민감도, 기준은 안 바꾼다)."""
    cells, out = _contrast_cells(d), {}
    for name, (a, b) in TOL_CONTRASTS.items():
        if a not in cells or b not in cells:
            continue
        out[name] = {}
        for e in GRID_ELAM:
            for m in GRID_MAC:
                for c in ("gate", "none"):
                    x, y = (np.array([reclassify(r, c == "none" or float(r["tail_0.1"]) <= 1e-3, m, e) == "correct" for r in cells[k]], int)
                            for k in (a, b))
                    out[name][f"{e:g}|{m:g}|{c}"] = {"a": int(x.sum()), "b": int(y.sum()), "difference": int((x - y).sum()), "p_exact": signflip_p(x - y)}
    return out


def tolerance_from(d: str) -> dict:
    """수렴 허용오차(1e-4 … 1e-2)와 꼬리 구간(5·10·20 %), 그리고 수렴 문을 뺀 경우의 분류와 주 대비."""
    cells, ok = {}, {}
    for name, rr in _contrast_cells(d).items():
        cells[name] = {}
        for key, conv in [(f"{t:g}|{q:g}", lambda r, t=t, q=q: float(r[f"tail_{q:g}"]) <= t) for t in TOLS for q in TAILS] + [("none", lambda r: True)]:
            oc = [reclassify(r, conv(r)) for r in rr]
            cells[name][key] = {o: oc.count(o) for o in mt.OUTCOMES}
            ok[(name, key)] = np.array([o == "correct" for o in oc], int)
    con = {}
    for name, (a, b) in TOL_CONTRASTS.items():
        if a in cells and b in cells:
            con[name] = {k: {"difference": int((ok[(a, k)] - ok[(b, k)]).sum()), "p_exact": signflip_p(ok[(a, k)] - ok[(b, k)])} for k in cells[a]}
    return {"cells": cells, "contrasts": con}


def _exact_control_stats(d: str, B: int, seed: int) -> dict:
    ex, dg = {}, {}
    for out, f in ((ex, "p1_r1_small_r_exact_records.jsonl"), (dg, "p1_r1_small_r_records.jsonl")):
        for r in ml._load(d, f):
            out.setdefault(f"{int(r['budget'])}|{float(r['alpha']):g}", []).append(r)
    n = len({int(r["seed"]) for v in ex.values() for r in v})
    return {"correct": {k: _counts(v) for k, v in ex.items()},
            "exact_minus_diagonal": {k: _contrast(_ok(v, n), _ok(dg[k], n), B, seed) for k, v in ex.items() if k in dg},
            "frac_span_max": max(float(r["frac_span"]) for v in ex.values() for r in v)}


def _prefix64_stats(d: str, B: int, seed: int) -> dict:
    recs = ml._load(d, "p1_r1_fp32_prefix64_records.jsonl")
    n = len({int(r["seed"]) for r in recs})
    ok = {a: _ok([r for r in recs if r["arm"] == a], n) for a in sorted({r["arm"] for r in recs})}
    chk = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix64_fp64_check.csv"))
    good = [s for s in range(n) if all(r["outcome_training"] in ("archived", "correct") and r["outcome_fp64"] == "correct"
                                       for r in chk if int(r["seed"]) == s)]
    pairs = [("A_cgs", "A_gram"), ("A_mgs", "A_cgs"), ("A_cgs2", "A_cgs"), ("A_cgs2", "A_mgs"), ("B_mgs", "B_gram"), ("B_mgs", "B_diag"), ("B_diag", "B_gram")]
    dg = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix64_diag.csv"))
    fx = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix64_fixed.csv"))
    return {"correct_all": {a: int(v.sum()) for a, v in ok.items()}, "n_verified": len(good), "verified_seeds": good,
            "correct_verified": {a: int(v[good].sum()) for a, v in ok.items()},
            "counts": {a: _counts([r for r in recs if r["arm"] == a]) for a in ok},
            "contrasts": {f"{a}_minus_{b}": _contrast(ok[a], ok[b], B, seed) for a, b in pairs},
            "diagnostics_median": {a: {k: float(np.median([float(r[k]) for r in dg if r["arm"] == a]))
                                       for k in ("dev_identity", "kappa_gram_times_eps", "mgs_defect", "frac_span", "amp_raw")} for a in ok},
            "fixed_input_median": {c: {k: float(np.median([float(r[k]) for r in fx if r["candidate"] == c]))
                                       for k in ("tau", *(f"err_{n_}_{q}" for n_ in ("rem", "input") for q in ml.ROUTES))}
                                   for c in sorted({r["candidate"] for r in fx})}}


def _refined_mac_stats(d: str, B: int, seed: int) -> dict:
    rows = manifest.read_csv(os.path.join(d, "p4_r1_refined_mac.csv"))
    hi = max(int(r["level"]) for r in rows)
    get = lambda src, rule, m, L: sorted((r for r in rows if r["source"] == src and r["rule"] == rule and int(r["mode"]) == m    # noqa: E731
                                          and int(r["level"]) == L), key=lambda r: int(r["seed"]))
    out, dmac = {"level": hi, "correct": {}, "raw_minus_projected_mode3": {}}, []
    for src, rule, m in sorted({(r["source"], r["rule"], int(r["mode"])) for r in rows}):
        a, b = get(src, rule, m, 0), get(src, rule, m, hi)
        out["correct"].setdefault(src, {}).setdefault(rule, {})[m] = [sum(r["outcome"] == "correct" for r in x) for x in (a, b)]
        dmac += [abs(float(x["mac"]) - float(y["mac"])) for x, y in zip(a, b) if x["outcome"] == "correct"]
    for rule in ml.P4_ARMS:
        x, y = get("raw", rule, 3, hi), get("projected", rule, 3, hi)
        if x and y:
            out["raw_minus_projected_mode3"][rule] = _contrast(_ok(x, len(x)), _ok(y, len(y)), B, seed)
    out["max_mac_change_of_correct_cells"] = max(dmac) if dmac else None
    return out


def addendum_from(d: str, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """보완 1의 요약 — 모두 보조다(주 검정족에 넣지 않는다)."""
    out = {}
    for name, fn in (("exact_control", _exact_control_stats), ("prefix64", _prefix64_stats), ("refined_mac", _refined_mac_stats)):
        try:
            out[name] = fn(d, B, seed)
        except FileNotFoundError:
            out[name] = None
    p = os.path.join(d, "p1_r1_fixed_input_audit.json")
    out["fixed_input"] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    return out


def stats_from(d: str, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """사전규정의 판정. 자료가 없는 묶음은 None이고, 주 검정족의 크기는 언제나 6이다."""
    out, prim = {}, {}
    for name, fn in (("small_r", _small_r_stats), ("fp32_prefix", _fp32_prefix_stats), ("p4", _p4_stats)):
        try:
            out[name], p = fn(d, B, seed)
            prim.update(p)
        except FileNotFoundError:
            out[name] = None
    try:
        out["fp32_rf"] = _fp32_rf_stats(d, B, seed)
    except FileNotFoundError:
        out["fp32_rf"] = None
    out["tolerance"], out["gate_grid"] = tolerance_from(d), gate_grid_from(d)
    out["addendum"] = addendum_from(d, B, seed)
    adj = holm({k: v["p_exact"] for k, v in prim.items()}, m=len(PRIMARY))
    out["primary"] = {"family_size": len(PRIMARY), "tests": {k: dict(prim[k], p_holm=adj[k]) for k in PRIMARY if k in prim}}
    return out


def stats(outdir=None, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """판정 파일 `paperA_r1_stats.json` — 10월의 판정 파일은 건드리지 않는다."""
    d = manifest.ensure_outdir(outdir)
    res = stats_from(d, B=B, seed=seed)
    res["prespecification"] = PRESPEC
    res["bootstrap"] = {"B": B, "seed": seed, "cluster": "seed (paired)"}
    manifest.write_json(os.path.join(d, "paperA_r1_stats.json"), res)
    return res


# ── 사후 분석 — 자료를 본 뒤에 썼다. 판정(`stats`)과 섞지 않고 `paperA_r1_posthoc.json`에 따로 남긴다 ────────────────

UNDER_TOL = 0.05      # 정밀 구적의 R이 훈련 구적의 R보다 이만큼 넘게 크면 적분 부족으로 본다(고유값 허용오차와 같은 수)


def _under(lam_train: float, lam_fine: float) -> bool:
    return bool(lam_fine > (1.0 + UNDER_TOL) * lam_train)


def failure_kind(outcome: str, lam_train: float, lam_fine: float, frac_span: float) -> str:
    """실패한 실행을 세 갈래로 가른다 — 적분 부족(훈련 구적이 그 장의 R을 낮게 잰다), 저장 공간 점유(f ≥ 1/2), 그 밖.
    정답은 커밋된 분류를 그대로 둔다."""
    if outcome == "correct":
        return "correct"
    if _under(lam_train, lam_fine):
        return "under_integrated"
    return "in_span" if frac_span >= 0.5 else "other"


def small_r_posthoc_from(d: str, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """E-R1을 세 기준으로 다시 센다 — 등록한 분류, 수렴 문을 뺀 정확도, 저장 공간 밖(f < 1/2)."""
    recs = ml._load(d, "p1_r1_small_r_records.jsonl")
    n = len({int(r["seed"]) for r in recs})
    crit = {"correct": lambda r: r["outcome"] == "correct", "accurate": lambda r: reclassify(r, True) == "correct",
            "outside": lambda r: float(r["frac_span"]) < 0.5}
    cell = {}
    for r in recs:
        cell.setdefault((int(r["budget"]), float(r["alpha"])), []).append(r)
    budgets = sorted({b for b, _ in cell})
    grid = sorted(a for a in {a for _, a in cell} if a > 0 and all((b, a) in cell for b in budgets))
    rng = np.random.default_rng(seed).integers(0, n, size=(min(B, 5000), n))
    out = {"counts": {str(b): {f"{a:g}": {k: int(_vec(v, f, n).sum()) for k, f in crit.items()} for (bb, a), v in sorted(cell.items())
                               if bb == b} for b in budgets}, "transition": {}, "contrasts": {}}
    for k, f in crit.items():
        out["transition"][k], out["contrasts"][k] = {}, {}
        for b in budgets:
            al = sorted(a for bb, a in cell if bb == b and a > 0)
            rs, M = [a / math.sqrt(1 + a * a) for a in al], np.stack([_vec(cell[(b, a)], f, n) for a in al])
            bt = [transition(rs, M[:, i].mean(1)) for i in rng]
            out["transition"][k][str(b)] = {"r50": transition(rs, M.mean(1)),
                                            "ci": [float(np.quantile(bt, q, method="nearest")) for q in (0.025, 0.975)]}
        S = {b: sum(_vec(cell[(b, a)], f, n) for a in grid) for b in budgets}
        for hi, lo in zip(budgets[1:], budgets[:-1]):
            out["contrasts"][k][f"{hi}-{lo}"] = _contrast(S[hi], S[lo], B, seed)
    return out


def p4_posthoc_from(d: str) -> dict:
    """P4 모드 3의 실패를 적분 부족과 저장 공간 점유로 가르고, 이어 돌린 시드의 끝과 상관 경계를 적는다.

    기준 시드는 사영 저장 4,000회에서 정답인 시드다. 정밀 구적의 R은 `p4_relevel`(새 셀)과 10월의 `p4_adf_neural.csv`
    (4,000회 원시 저장)에서 읽는다."""
    def at_level(rows):
        top = max(int(r["level"]) for r in rows)
        return [r for r in rows if int(r["level"]) == top]

    cells = {}
    for c in P4_CELLS:
        if os.path.exists(os.path.join(d, f"p4_r1_{c}_records.jsonl")):
            rr = ml._load(d, f"p4_r1_{c}_records.jsonl")
            its = [int(r["iters"]) for r in rr]
            cells[c] = {int(r["seed"]): r for r, it in zip(rr, its) if it == max(its)}
            if c == "raw_diag_cont":
                cells["raw_diag_4k"] = {int(r["seed"]): r for r, it in zip(rr, its) if it == min(its)}
    if not cells:
        raise FileNotFoundError("p4_r1_*")
    fine = {}
    for r in at_level(manifest.read_csv(os.path.join(d, "p4_r1_relevel.csv"))):
        fine.setdefault(r["cell"], {})[int(r["seed"])] = float(r["Lam"])
    old = [r for r in manifest.read_csv(os.path.join(d, "p4_adf_neural.csv")) if r["arm"] == "diagonal" and int(r["mode"]) == 3]
    fine["raw_diag_4k"] = {int(r["seed"]): float(r["Lam"]) for r in at_level(old)}
    cells = {c: v for c, v in cells.items() if c in fine}
    ref = sorted(s for s, r in cells["proj_diag_4k"].items() if r["outcome"] == "correct")
    lam1 = next(float(r["Lam_ref"]) for r in ml._load(d, "p4_raw_records.jsonl") if int(r["mode"]) == 1)
    kind = {c: {s: failure_kind(r["outcome"], float(r["Lam"]), fine[c][s], float(r["frac_span"])) for s, r in v.items()} for c, v in cells.items()}
    names = ("correct", "under_integrated", "in_span", "other")
    tally = lambda c, S: {k: sum(kind[c][s] == k for s in S) for k in names}                             # noqa: E731
    out = {"under_tol": UNDER_TOL, "reference_seeds": ref, "lam_ref_mode1": lam1,
           "kinds": {c: {"all": tally(c, v), "reference": tally(c, ref), "rest": tally(c, [s for s in v if s not in ref])} for c, v in cells.items()},
           "classes_reference": {c: _counts([v[s] for s in ref]) for c, v in cells.items()}, "boundary": {}, "refined_ratio": {}}
    for c, v in cells.items():
        q = {s: fine[c][s] / float(r["Lam"]) for s, r in v.items()}
        span = lambda S: [min(q[s] for s in S), max(q[s] for s in S)] if S else None                     # noqa: E731
        out["refined_ratio"][c] = {"correct": span([s for s in v if kind[c][s] == "correct"]), "failed": span([s for s in v if kind[c][s] != "correct"]),
                                   **{k: span([s for s in v if kind[c][s] == k]) for k in names[1:]}}
    for c in ("raw_diag_4k", "raw_diag_cont", "raw_diag_20k"):
        if c in cells:
            S = [s for s in ref if not _under(float(cells[c][s]["Lam"]), fine[c][s])]
            a, b = ([float(cells[c][s]["r"]) for s in S if (float(cells[c][s]["frac_span"]) >= 0.5) == inside] for inside in (True, False))
            out["boundary"][c] = {"n_in": len(a), "n_out": len(b), "max_r_out": max(b, default=None), "min_r_in": min(a, default=None), "auc": auc(a, b)}
    # 같은 구분을 9월에 잰 다른 종류의 구적(블록마다 40², 60² 균일 가우스, 사영 저장)에서 본다 — 변화는 훈련 구적의 R에 대한 비율이다
    out["uniform_rules"] = {}
    for n, f in ((40, "p4_quadrature_check_records.jsonl"), (60, "p4_quadrature_check60_records.jsonl")):
        if os.path.exists(os.path.join(d, f)):
            by = {}
            for r in ml._load(d, f):
                if int(r["mode"]) == 3:
                    by.setdefault(r["arm"], {})[int(r["seed"])] = abs(float(r["quad_drift"]))
            out["uniform_rules"][str(n)] = {
                arm: {"seeds": sorted(s for s, x in v.items() if x > UNDER_TOL), "min_rest": min(x for s, x in v.items() if s not in ref),
                      "top2_reference": sorted((x for s, x in v.items() if s in ref), reverse=True)[:2]} for arm, v in by.items()}
    out["continued_non_converged"] = []
    for s in ref if {"raw_diag_4k", "raw_diag_cont"} <= set(cells) else []:
        if cells["raw_diag_4k"][s]["outcome"] == "non_converged":
            r = cells["raw_diag_cont"][s]
            e1 = abs(float(r["Lam"]) - lam1) / lam1
            out["continued_non_converged"].append({
                "seed": s, "r": float(r["r"]), "outcome": r["outcome"], "matched_mode": int(r["matched_mode"]), "mac": float(r["mac"]),
                "e_lam_mode1": e1, "frac_span": float(r["frac_span"]), "tail_0.1": float(r["tail_0.1"]),
                "meets_mode1_criteria": bool(int(r["matched_mode"]) == 1 and float(r["mac"]) >= mt.MAC_MIN and e1 <= mt.ELAM_MAX)})
    return out


def cpu_cost_from(d: str) -> dict:
    """같은 CPU 한 스레드에서 잰 시간으로 다시 센 시도당 비율 — 짝은 비용표(표 16)와 같다."""
    rows = manifest.read_csv(os.path.join(d, "r1_cpu_times.csv"))
    cur = manifest.read_csv(os.path.join(d, "r1_cpu_times_curriculum.csv"))
    t = lambda rr, **kw: next(float(r["seconds_median"]) for r in rr if all(str(r[k]) == str(v) for k, v in kw.items()))      # noqa: E731
    big, small = "graded Q2 (beta=3.0), 1410 dof", "graded Q2 (beta=1.0), 322 dof"
    pairs = {"P1_mode1": (t(cur, item="neural_stage", mode=1), t(rows, problem="P1", item="classical", solver="monomial_raw, 8 dof")),
             **{f"P4_mode{m}": (t(rows, problem="P4", item="neural_stage", mode=m), t(rows, problem="P4", item="classical", solver=s))
                for m, s in ((1, big), (2, small), (3, big))}}
    chk = {str(m): sum(float(r["seconds_median"]) for r in rows if r["problem"] == "P1" and r["item"].startswith("check_") and str(r["mode"]) == str(m))
           for m in (1, 2, 3)}
    return {**{k: {"neural_seconds": a, "classical_seconds": b, "ratio": a / b, "orders": math.log10(a / b)} for k, (a, b) in pairs.items()},
            "acceptance_seconds_per_mode": chk}


def posthoc(outdir=None, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """`paperA_r1_posthoc.json` — 사후 분석. 판정 파일은 건드리지 않는다."""
    d, out = manifest.ensure_outdir(outdir), {"status": "post hoc: written after the new data were inspected; the prespecified decisions are in paperA_r1_stats.json"}
    for name, fn in (("small_r", lambda: small_r_posthoc_from(d, B, seed)), ("p4", lambda: p4_posthoc_from(d)), ("cpu_cost", lambda: cpu_cost_from(d))):
        try:
            out[name] = fn()
        except FileNotFoundError:
            out[name] = None
    manifest.write_json(os.path.join(d, "paperA_r1_posthoc.json"), out)
    return out


# ── 보완 2의 판정 — 크기 3의 따로 된 검정족. 본 판정 파일은 건드리지 않는다 ──────────────────────────────

def dense_stats_from(d: str, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """훈련점을 늘린 P4의 판정. 기준은 커밋된 사영 저장 셀(1,200점)의 비트 일치 재실행 `proj_diag_4k`다."""
    load = lambda c: sorted(ml._load(d, f"p4_r1_{c}_records.jsonl"), key=lambda r: int(r["seed"]))          # noqa: E731
    R = {c: load(c) for c in ("proj_diag_4k", *P4_DENSE_CELLS)}
    n = len(R["proj_diag_4k"])
    ok = {c: _ok(rr, n) for c, rr in R.items()}
    pairs = {"R5_quadrature": ("n40_proj_diag", "proj_diag_4k"), "R5_storage": ("n40_raw_diag", "n40_proj_diag"),
             "R5_assigned_r": ("n40_basis_0.1", "n40_proj_diag")}
    second = {"exact_minus_projected": ("n40_raw_exact", "n40_proj_diag"), "n30_minus_n20": ("n30_proj_diag", "proj_diag_4k"), "n40_minus_n30": ("n40_proj_diag", "n30_proj_diag")}
    prim = {k: _contrast(ok[a], ok[b], B, seed) for k, (a, b) in pairs.items()}
    adj = holm({k: v["p_exact"] for k, v in prim.items()}, m=len(PRIMARY_DENSE))
    fine = {}
    for r in manifest.read_csv(os.path.join(d, "p4_r1_dense_fine.csv")):
        if r["rule"] != "train":
            fine.setdefault((r["cell"], int(r["mode"])), {}).setdefault(int(r["seed"]), {})[r["rule"]] = float(r["Lam"])
    worst = lambda c, s, m=3: max(fine[(c, m)][s].values())                                                # noqa: E731
    kind = {c: {int(r["seed"]): failure_kind(r["outcome"], float(r["Lam"]), worst(c, int(r["seed"])), float(r["frac_span"])) for r in R[c]} for c in P4_DENSE_CELLS}
    names = ("correct", "under_integrated", "in_span", "other")
    sens = {}
    for k, (a, b) in pairs.items():
        sens[k] = {}
        for key, conv in [(f"{t:g}|{q:g}", lambda r, t=t, q=q: float(r[f"tail_{q:g}"]) <= t) for t in TOLS for q in TAILS if f"tail_{q:g}" in R[a][0]] + [("none", lambda r: True)]:
            x, y = (np.array([reclassify(r, conv(r)) == "correct" for r in R[c]], int) for c in (a, b))
            sens[k][key] = {"a": int(x.sum()), "b": int(y.sum()), "difference": int((x - y).sum()), "p_exact": signflip_p(x - y)}
    solved = [s for s in range(n) if ok["n40_proj_diag"][s] == 1]
    raw = {int(r["seed"]): r for r in R["n40_raw_diag"]}
    clean = [s for s in solved if not _under(float(raw[s]["Lam"]), worst("n40_raw_diag", s))]
    inside, outside = ([float(raw[s]["r"]) for s in clean if (float(raw[s]["frac_span"]) >= 0.5) == q] for q in (True, False))
    agree = {c: sum(len({_under(float(r["Lam"]), v) for v in fine[(c, 3)][int(r["seed"])].values()}) == 1 for r in R[c]) for c in P4_DENSE_CELLS}
    pre = {}
    for N in (40, 30):
        rr = ml._load(d, f"p4_r1_n{N}_prefix_records.jsonl")
        pre[str(N)] = {str(m): sum(r["outcome"] == "correct" for r in rr if int(r["mode"]) == m) for m in (1, 2)}
    return {"primary": {"family_size": len(PRIMARY_DENSE), "tests": {k: dict(prim[k], p_holm=adj[k]) for k in PRIMARY_DENSE}},
            "secondary": {k: _contrast(ok[a], ok[b], B, seed) for k, (a, b) in second.items()},
            "ladder": {"20": int(ok["proj_diag_4k"].sum()), "30": int(ok["n30_proj_diag"].sum()), "40": int(ok["n40_proj_diag"].sum())},
            "counts": {c: _counts(R[c]) for c in R}, "without_gate": {k: v["none"] for k, v in sens.items()}, "sensitivity": sens,
            "kinds": {c: {k: sum(v == k for v in kind[c].values()) for k in names} for c in P4_DENSE_CELLS},
            "kinds_solved": {c: {k: sum(kind[c][s] == k for s in solved) for k in names} for c in P4_DENSE_CELLS},
            "fine_rules_agree": agree, "order": _order(R["n40_raw_diag"], R["n40_proj_diag"], n),
            "boundary": {"n_in": len(inside), "n_out": len(outside), "max_r_out": max(outside, default=None), "min_r_in": min(inside, default=None), "auc": auc(inside, outside)},
            "r_quantiles": [float(x) for x in np.quantile([float(r["r"]) for r in R["n40_raw_diag"]], (0, 0.25, 0.5, 0.75, 1))], "prefix_correct": pre}


def dense_stats(outdir=None, B: int = ml.B_BOOT, seed: int = ml.BOOT_SEED) -> dict:
    """보완 2의 판정 파일 `paperA_r1_dense_stats.json`."""
    d = manifest.ensure_outdir(outdir)
    res = {**dense_stats_from(d, B=B, seed=seed), "prespecification": ADDENDUM2, "bootstrap": {"B": B, "seed": seed, "cluster": "seed (paired)"}}
    manifest.write_json(os.path.join(d, "paperA_r1_dense_stats.json"), res)
    return res
