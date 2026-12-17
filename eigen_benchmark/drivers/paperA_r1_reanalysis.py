"""커밋된 자료의 재집계 — 새 학습은 없다.

논문이 인용하는 값 가운데 12월 실험(`run_paperA_r1`)의 판정 파일에 없는 것을 여기서 만든다. 모두 자료를 본 뒤의 집계다.

- `p4_gate_free`        수렴 문을 뺀 P4 저장 대비와, 비수렴으로 잃은 아홉 시드
- `chain_costs`         모드 1..k를 모두 학습하는 종단 비용
- `verified_costs`, `mode1_ratios`  같은 승인 검사를 세 계열 모두에 물린 종단 비용(검사 시간은 `paperA_r1_acceptance`)
- `holm_table_s24`      표 S24의 쌍 검정 열두 개에 건 Holm 보정
- `strict_basins`       lower-mode basin을 고유값까지 보는 정의로 세면 달라지는 셀
- `neighbour_ratios`    이웃 기준 고유값의 비
- `rerun_agreement`     되풀이한 실행의 e_λ 비트 일치
- `archived_network_scores`, `revision_gates`  보관 망의 재채점과 12월 재실행 게이트의 합
- `trained_basis_ranks`, `random_feature_ranks`  표 13·S28의 랭크를 문턱마다 특이값으로 다시 센 값
- `mode_error_auc`      앞 모드의 오차가 fp32의 직교성 손실을 드러내는가
- `repeated_runs`       되풀이한 설정 전체의 일치 — 일치하지 않는 공유 줄기 (e)까지
- `p4_lower_mode_origin`, `p4_rule_cells`  P4의 공통 실패 17시드가 모드 1·2에서 시작했는가와 10월 셀의 적분 부족
- `schedule_effect`     예산에 비례해 늘어나는 학습률 일정의 영향
- `dense_threshold_grid`  더 촘촘한 훈련 구적(보완 2)의 세 대비를 고유값·MAC 문턱의 격자에서 다시 센 수
- `prefix_rescore`      P1 접두부 게이트 46/100의 원인 — 채점에 쓴 기준 모드형. torch가 필요하다
- `small_r_leakage`     표 7에 더한 작은 상관의 학습 전 누설. torch가 필요하다
- `gram_regularization` P4 그람 풀이의 10⁻¹⁴ 정규화가 장과 고유값에 주는 변화. torch와 망 파일(`p4_params_raw.npz`)이 필요하다
"""
from __future__ import annotations

import os

import numpy as np

from .. import metrics as mt
from ..problems import p1_beam as p1
from . import manifest
from . import run_paperA_mlst as ml
from .run_paperA_r1 import GRID_ELAM, GRID_MAC, _under, auc, holm, reclassify, signflip_p

DIAG, EXACT, QR = (f"p4_neural_2d[{x} projection]" for x in ("diagonal", "exact", "qr"))
EPS = (1e-2, 1e-3, 1e-4, 1e-6)
N = 50


def _recs(d: str, name: str, **kw) -> list:
    return [r for r in ml._load(d, name) if all(r.get(k) == v for k, v in kw.items())]


def _by_seed(rr) -> list:
    out = {int(r["seed"]): r for r in rr}
    if sorted(out) != list(range(N)):
        raise ValueError(f"시드 {len(out)}개 — 0..{N - 1}이 아니다")
    return [out[s] for s in range(N)]


def _ok(rr) -> np.ndarray:
    return np.array([r["outcome"] == "correct" for r in rr], int)


def _accurate(r) -> bool:
    return reclassify(r, True) == "correct"


def p4_gate_free(d: str) -> dict:
    """모드 3 — 수렴 문을 빼도 저장 대비가 그대로인가."""
    lam1 = float(next(r for r in manifest.read_csv(os.path.join(d, "p4_reference.csv")) if int(r["mode"]) == 1)["lambda_extrapolated"])
    out = {}
    for name, arm in (("diagonal", DIAG), ("exact", EXACT), ("qr", QR)):
        pro, raw = (_by_seed(_recs(d, f, arm=arm, mode=3)) for f in ("p4_projected_rerun_records.jsonl", "p4_raw_records.jsonl"))
        a, b = (np.array([_accurate(r) for r in rr], int) for rr in (pro, raw))
        out[name] = {"projected": {"correct": int(_ok(pro).sum()), "accurate": int(a.sum())},
                     "raw": {"correct": int(_ok(raw).sum()), "accurate": int(b.sum())},
                     "discordant_without_gate": [int((a > b).sum()), int((b > a).sum())], "p_exact": signflip_p(b - a),
                     "raw_minus_projected": ml.paired_bootstrap(b, a)}
        if name == "diagonal":
            nc = [r for r in raw if r["outcome"] == "non_converged"]
            lost = [r for p, r in zip(pro, raw) if p["outcome"] == "correct" and r["outcome"] == "non_converged"]
            m1 = [r for r in lost if int(r["matched_mode"]) == 1 and float(r["mac"]) >= mt.MAC_MIN]
            out["raw_non_converged"] = {"n": len(nc), "meet_both_target_criteria": sum(map(_accurate, nc))}
            out["lost_non_converged"] = {
                "seeds": [int(r["seed"]) for r in lost], "meet_both_target_criteria": sum(map(_accurate, lost)),
                "meet_eigenvalue_only": [int(r["seed"]) for r in lost if float(r["e_lam"]) <= mt.ELAM_MAX],
                "mac_mode1_at_least_0.9": len(m1), "and_within_5_percent_of_mode1": sum(abs(float(r["Lam"]) / lam1 - 1) <= mt.ELAM_MAX for r in m1)}
    return out


GRADIENT_ARMS = {          # 표 15의 경사 학습 계열: (기록의 이름, 시간표의 이름, 순차 갈래인가)
    "a_prime_projection_diagonal": ("a_prime_projection_diagonal", True), "b_projection_exact": ("b_projection_exact", True),
    "b_prime_projection_qr": ("b_prime_projection_qr", True), "c_curriculum(stage1=0.5)": ("c_curriculum", True),
    "d_neural_basis_galerkin(M=9)": ("d_neural_basis_galerkin", False), "e_simultaneous_subspace": ("e_simultaneous_subspace", False)}


def chain_costs(d: str) -> dict:
    """한 시도 = 모드 1..k의 학습. 성공 = 하위 모드가 모두 기준을 통과하고 모드 k가 ε까지 맞는 것.

    비용은 시드별 결합 결과로 센 성공 수로 나눈다(모드 사이의 독립을 가정하지 않는다). 갈래는 표 15처럼 단계 비용의 기대값이
    가장 작은 것을 고른다. 부분공간 갈래는 한 번의 풀이가 모든 모드를 주므로 사슬 비용이 시도 비용과 같다."""
    from .paperA_mlst_audit import _target_records
    recs = _target_records(d)
    t = {(r["arm"], int(r["mode"])): float(r["seconds_per_attempt"]) for r in manifest.read_csv(os.path.join(d, "p1_single_seed_cost.csv"))}
    cost = lambda c, n: c * N / n if n else None                                                          # noqa: E731
    out = {}
    for k in (1, 2, 3):
        for eps in EPS:
            by = {}
            for arm, (timing, sequential) in GRADIENT_ARMS.items():
                rec = {m: _by_seed(recs[(arm, m)]) for m in range(1, k + 1)}
                stage = t[(timing, k)]
                chain = sum(t[(timing, j)] for j in range(1, k + 1)) if sequential else stage
                hit = np.array([[r["outcome"] == "correct" and float(r["e_lam"]) <= eps for r in rec[m]] for m in range(1, k + 1)])
                low = np.array([_ok(rec[m]) for m in range(1, k)] or [np.ones(N, int)]).all(axis=0)
                n_stage, n_chain, n_all = int(hit[-1].sum()), int((hit[-1] & low).sum()), int(hit.all(axis=0).sum())
                by[arm] = {"stage_seconds": stage, "chain_seconds": chain, "n_stage": n_stage, "n_chain": n_chain, "n_chain_all_modes_meet_eps": n_all,
                           "E_stage": cost(stage, n_stage), "E_chain": cost(chain, n_chain), "E_chain_all_modes_meet_eps": cost(chain, n_all)}
            reached = [a for a in by if by[a]["E_stage"] is not None]
            best = min(reached, key=lambda a: by[a]["E_stage"]) if reached else None
            out[f"{k}|{eps:g}"] = {"arm": best, **(by[best] if best else {q: None for q in ("E_stage", "E_chain")}), "by_arm": by}
    return out


def check_times(path: str) -> dict:
    """{(계열, 모드): 승인 검사 시간의 합} — `paperA_r1_acceptance.times`의 중앙값."""
    out = {}
    for r in manifest.read_csv(path):
        k = (r["family"], int(r["mode"]))
        out[k] = out.get(k, 0.0) + float(r["seconds_median"])
    return out


def _check_family(family: str, solver: str, eps: float, mode: int) -> str:
    if family == "neural_randfeat":
        return "random_features_" + solver.split("nf=")[1].rstrip(")")
    if family == "classical":
        return "monomial_10" if (mode, eps) == (3, 1e-6) else "monomial_8"             # 비용표가 고른 자유도(표 S29)
    return "separate_nets" if solver.startswith("d_") else "sequential"


def verified_costs(d: str, times: str | None = None) -> dict:
    """모드 k의 검증된 해 하나의 기대 시간 — 한 시도는 모드 1..k의 풀이와 모드 1..k의 승인 검사다. 세 계열에 같은 검사를 물린다.

    성공은 하위 모드가 모두 벤치마크 기준을 통과하고 모드 k가 ε까지 맞는 것이며, 시드별 결합 결과로 센다. 갈래는 표 15·S29처럼 단계
    비용의 기대값이 가장 작은 것이다. 시도 시간은 대표 실행 하나의 실측이므로 이 값은 대입 추정이다. 512점 재평가는 시간만 세고 성공
    기준으로 쓰지 않는다."""
    from .paperA_mlst_audit import _target_records
    t, recs, chain, out = check_times(times or os.path.join(d, "r1_acceptance_times.csv")), _target_records(d), chain_costs(d), {}
    for r in manifest.read_csv(os.path.join(d, "p1_cheapest_to_epsilon_target.csv")):
        k, eps, fam, solver = int(r["mode"]), float(r["eps"]), r["family"], r["solver"]
        key = f"{k}|{eps:g}|{fam}"
        if str(r["reached"]) != "True":
            out[key] = None
            continue
        stage = attempt = float(r["seconds_per_attempt"])
        n, n_stage = int(r["n_seeds"]), int(r["n_target"])
        n_chain = n_stage
        if fam == "neural_gradient":
            c = chain[f"{k}|{eps:g}"]
            attempt, n_chain = c["chain_seconds"], c["n_chain"]
        elif fam == "neural_randfeat":
            R = {m: _by_seed(recs[(solver, m)]) for m in range(1, k + 1)}
            n_chain = sum(r_["outcome"] == "correct" and float(r_["e_lam"]) <= eps and all(R[m][s]["outcome"] == "correct" for m in range(1, k))
                          for s, r_ in enumerate(R[k]))
        chk = sum(t[(_check_family(fam, solver, eps, k), m)] for m in range(1, k + 1))
        e = lambda x, q: x * n / q if q else None                                                         # noqa: B023, E731
        lo, hi = mt.wilson(n_chain, n)
        out[key] = {"solver": solver, "stage_seconds": stage, "attempt_seconds": attempt, "check_seconds": chk, "n": n, "n_stage": n_stage, "n_chain": n_chain,
                    "E_stage": e(stage, n_stage), "E_chain": e(attempt, n_chain), "E_verified": e(attempt + chk, n_chain),
                    "E_verified_wilson": None if n == 1 or not n_chain else [(attempt + chk) / hi, (attempt + chk) / lo]}
    return out


def mode1_ratios(d: str, times: str | None = None) -> dict:
    """표 16의 P1 모드 1 세 줄을 시도 비율로 — 승인 검사를 빼고, 또 양쪽에 물리고."""
    v = verified_costs(d, times)
    g, f, c = (v[f"1|0.0001|{k}"] for k in ("neural_gradient", "neural_randfeat", "classical"))
    pair = lambda a, b: {"without_checks": a["attempt_seconds"] / b["attempt_seconds"],                   # noqa: E731
                         "with_checks": (a["attempt_seconds"] + a["check_seconds"]) / (b["attempt_seconds"] + b["check_seconds"])}
    return {"gradient / classical": pair(g, c), "random features / classical": pair(f, c), "gradient / random features": pair(g, f)}


def holm_table_s24(d: str) -> dict:
    """표 S24의 열두 줄 — 정확 부호 뒤집기 p(0·±1 차이에서는 정확 McNemar)와 Holm 보정(크기 12)."""
    from .paperA_mlst_audit import rescore
    ref3 = float(next(r for r in manifest.read_csv(os.path.join(d, "p4_reference.csv")) if int(r["mode"]) == 3)["lambda_extrapolated"])
    rf = lambda a: _ok(_by_seed(_recs(d, "p1_rf_records.jsonl", arm=a, mode=3)))                          # noqa: E731
    ba = lambda a: _ok(_by_seed(_recs(d, "p1_basis_invariance_records.jsonl", arm=f"basis_alpha={a}", mode=3)))      # noqa: E731
    f32 = lambda a: _ok(_by_seed(_recs(d, "p1_fp32_records.jsonl", arm=a, mode=6)))                       # noqa: E731
    rf32 = _ok(_by_seed(_recs(d, "p1_rf_fp32_records.jsonl", mode=6)))
    pairs = {"P1 mode 3: RF vs (a')": (rf("rf_frozen"), rf("a_prime_frozen")), "P1 mode 3: RF vs (b)": (rf("rf_frozen"), rf("b_frozen")),
             "P1 mode 3: diagonal alpha = 0.01 vs 1": (ba("0.01"), ba("1")), "P1 mode 3: diagonal alpha = 0 vs 0.01": (rf("rf_frozen"), ba("0.01")),
             "P1 fp32 mode 6: RF vs (b)": (rf32, f32("b_projection_exact")), "P1 fp32 mode 6: RF vs (b')": (rf32, f32("b_prime_projection_qr"))}
    for name, arm, key in (("diagonal", DIAG, "diagonal"), ("exact", EXACT, "exact"), ("weighted MGS", QR, "qr")):
        R = {s: _recs(d, f, arm=arm, mode=3) for s, f in (("projected", "p4_projected_rerun_records.jsonl"), ("raw", "p4_raw_records.jsonl"))}
        pairs[f"P4 mode 3, {name}: projected vs raw"] = (_ok(_by_seed(R["projected"])), _ok(_by_seed(R["raw"])))
        new = {}
        for s, f in (("projected", "p4_adf_neural_projected.csv"), ("raw", "p4_adf_neural.csv")):
            hi = {int(r["seed"]): float(r["Lam"]) for r in manifest.read_csv(os.path.join(d, f)) if r["arm"] == key and int(r["mode"]) == 3 and int(r["level"]) == 8}
            oc = rescore(R[s], hi, ref3)["outcomes"]
            new[s] = np.array([oc[i] == "correct" for i in range(N)], int)
        pairs[f"P4 mode 3, {name}, eight-layer: projected vs raw"] = (new["projected"], new["raw"])
    out = {k: {"discordant": [int((a > b).sum()), int((b > a).sum())], "p_exact": signflip_p(a - b)} for k, (a, b) in pairs.items()}
    adj = holm({k: v["p_exact"] for k, v in out.items()})
    return {k: dict(v, p_holm=adj[k]) for k, v in out.items()}


def _strict(r, lam_ref) -> bool:
    """대응 모드의 고유값과도 5 % 안인가 — 기록에는 목표 모드에 대한 절대 오차만 있으므로 두 부호 가운데 가까운 쪽을 쓴다."""
    lt, lm, e = lam_ref[int(r["mode"]) - 1], lam_ref[int(r["matched_mode"]) - 1], float(r["e_lam"])
    lam = [float(r["Lam"])] if "Lam" in r else [lt * (1 - e), lt * (1 + e)]
    return min(abs(x / lm - 1) for x in lam) <= mt.ELAM_MAX


def strict_basins(d: str) -> dict:
    """셀마다 [코드의 정의(MAC만), 고유값까지 보는 정의]의 하위 모드 분지 수 — 두 수가 다른 셀만 적는다."""
    l1 = p1.beta_roots(14) ** 4
    l4 = [float(r["lambda_extrapolated"]) for r in manifest.read_csv(os.path.join(d, "p4_reference.csv"))]
    tables = {"S3/S19 (a')": (l1, _recs(d, "p1_rf_records.jsonl", arm="a_prime_frozen")),
              "S14 Gram": (l1, _recs(d, "p1_fp32_records.jsonl", arm="b_projection_exact")),
              "S14 MGS": (l1, _recs(d, "p1_fp32_records.jsonl", arm="b_prime_projection_qr")), "S14 RF": (l1, _recs(d, "p1_rf_fp32_records.jsonl")),
              "S4 w=1e4": (l1, _recs(d, "p1_neural_penalty_ext_records.jsonl", arm="a_penalty(w=10000)")),
              "Table 7 basis": (l1, _recs(d, "p1_basis_invariance_records.jsonl")),
              "S34 Gram, fp64 prefix": (l1, _recs(d, "p1_r1_fp32_prefix64_records.jsonl", arm="A_gram")),
              "P4": (l4, _recs(d, "p4_raw_records.jsonl") + _recs(d, "p4_projected_rerun_records.jsonl"))}
    out = {}
    for name, (lam_ref, rr) in tables.items():
        c = {}
        for r in rr:
            if r["outcome"] == "lower_mode_basin":
                x = c.setdefault(str(int(r["mode"])), [0, 0])
                x[0] += 1
                x[1] += int(_strict(r, lam_ref))
        out[name] = {m: v for m, v in sorted(c.items(), key=lambda t: int(t[0])) if v[0] != v[1]}
    return out


def neighbour_ratios(d: str) -> dict:
    l1 = p1.beta_roots(16) ** 4
    l4 = np.array([float(r["lambda_extrapolated"]) for r in manifest.read_csv(os.path.join(d, "p4_reference.csv"))])
    small = lambda v: float((v[1:] / v[:-1]).min())                                                      # noqa: E731
    return {"P1 modes 1-16": small(l1), "P4 modes 1-4": small(l4[:4]), "P4 modes 4-6": small(l4[3:6]),
            "overlap_below": (1 + mt.ELAM_MAX) / (1 - mt.ELAM_MAX)}


def rerun_agreement(d: str) -> dict:
    """같은 설정을 다시 돌린 실행들이 앞선 기록과 e_λ에서 비트까지 같은 셀의 수."""
    ix = lambda rr, ren=lambda a: a: {(ren(r["arm"]), int(r["mode"]), int(r["seed"])): float(r.get("Lam", r["e_lam"])) for r in rr}      # noqa: E731
    aug = [r for r in _recs(d, "p1_neural_records.jsonl", ladder="I0", nodes="gauss", iters=4000)]
    fro = {"a_prime_frozen": "a_prime_projection_diagonal", "b_frozen": "b_projection_exact"}
    old4 = _recs(d, "p4_neural_records.jsonl") + _recs(d, "p4_neural_arms_records.jsonl")
    pairs = {"fp64 (b) modes 1-16": (ix(_recs(d, "p1_fp64_deep_b_records.jsonl")), ix(_recs(d, "p1_fp64_qcheck_b_records.jsonl"))),
             "fp64 (b') modes 1-16": (ix(_recs(d, "p1_fp64_deep_qr_records.jsonl")), ix(_recs(d, "p1_fp64_qcheck_qr_records.jsonl"))),
             "fp32 (b) and (b') modes 1-10": (ix(_recs(d, "p1_fp32_records.jsonl")), ix(_recs(d, "p1_fp32_qcheck_records.jsonl"))),
             "fp32 (b) October rerun": (ix(_recs(d, "p1_fp32_records.jsonl", arm="b_projection_exact")),
                                        ix(_recs(d, "p1_fp32_rerun_records.jsonl"), lambda a: a.replace("_fp32_rerun", ""))),
             "frozen branches vs August arms, modes 3-10": (ix(aug), ix([r for r in _recs(d, "p1_rf_records.jsonl") if r["arm"] in fro], fro.get)),
             "P4 projected storage rerun": (ix(old4), ix(_recs(d, "p4_projected_rerun_records.jsonl")))}
    out = {}
    for k, (a, b) in pairs.items():
        K = [q for q in b if q in a]
        out[k] = {"n": len(K), "bit_identical": sum(a[q] == b[q] for q in K)}
    return out


def archived_network_scores(d: str) -> dict:
    """보관된 P4 망(저장 방식 둘 × 규칙 셋 × 모드 셋 × 50시드)을 12월에 다시 평가한 값이 10월 기록과 같은가."""
    old = {(s, r["arm"].split("[")[1].split()[0], int(r["mode"]), int(r["seed"])): r
           for s, f in (("raw", "p4_raw_records.jsonl"), ("projected", "p4_projected_rerun_records.jsonl")) for r in ml._load(d, f)}
    out = {"n": 0, "bit_identical": 0, "same_class": 0}
    for r in manifest.read_csv(os.path.join(d, "p4_r1_refined_mac.csv")):
        if r["source"] in ("raw", "projected") and int(r["level"]) == 0:
            o = old[(r["source"], r["rule"], int(r["mode"]), int(r["seed"]))]
            out["n"] += 1
            out["bit_identical"] += int(float(r["Lam"]) == float(o["Lam"]))
            out["same_class"] += int(r["outcome"] == o["outcome"])
    return out


def revision_gates(d: str) -> dict:
    """12월 실험의 매니페스트에 적힌 재현 게이트(앞선 기록과 비트 일치)를 모은다."""
    import glob
    import json
    out = {"n": 0, "bit_identical": 0, "runs": []}
    for f in sorted(glob.glob(os.path.join(d, "manifest_*_r1_*.json"))):
        with open(f, encoding="utf-8") as h:
            g = json.load(h).get("reproduction_gate") or {}
        if g.get("checked"):
            out["n"] += int(g["n"])
            out["bit_identical"] += int(g["bit_identical"])
            out["runs"].append(os.path.basename(f)[9:-5])
    return out


RANK_CUTOFFS = (1e-10, 1e-12, 1e-16)


def ranks_from_singular_values(P, w) -> dict:
    """질량 행렬 P diag(w) Pᵀ의 수치 랭크 — 가장 큰 고유값에 대한 문턱마다, 앞쪽 축(시드)별로.

    고유값 대신 가중한 기저의 특이값을 센다(λ = σ²). fp64로 만든 질량 행렬의 고유값은 10⁻¹⁶ 문턱을
    분해하지 못해 numpy 판에 따라 셈이 달라지지만, 특이값의 문턱은 10⁻⁸이라 반올림과 멀다."""
    s = np.linalg.svd(np.asarray(P, float) * np.sqrt(np.asarray(w, float)), compute_uv=False)
    return {f"{t:.0e}": (s ** 2 > t * (s ** 2).max(axis=-1, keepdims=True)).sum(axis=-1) for t in RANK_CUTOFFS}


def trained_basis_ranks(d: str) -> dict:
    """보관된 학습 기저(16시드, 벌점 없음)의 질량 행렬 랭크 — 문턱 셋, 시드 중앙값.

    상관 행렬의 랭크가 아니라 질량 행렬의 랭크다."""
    z = np.load(os.path.join(d, "p1_neural_collinearity_basis.npz"))
    out = {}
    for key in (k for k in z.files if k.endswith("|w_orth=0")):
        P = z[key]
        n = np.sqrt(np.einsum("smi,i,smi->sm", P, z["wq"], P))
        unit = ranks_from_singular_values(P / n[:, :, None], z["wq"])
        out[key.split("|")[0]] = {"n": int(P.shape[0]), "nominal": int(P.shape[1]),
                                  **{t: float(np.median(v)) for t, v in ranks_from_singular_values(P, z["wq"]).items()},
                                  "correlation_1e-12": float(np.median(unit["1e-12"]))}
    return out


def random_feature_ranks(d: str, n_seeds: int = 50, n_q: int = 512, scale: float = 3.0) -> dict:
    """무작위 특징의 랭크 — 보관된 실행과 같은 시드로 특징을 다시 만들어 특이값으로 센다. `archived`는 그 실행이 fp64 고유값으로 센 값이다."""
    from ..neural.pielm import _features
    from ..quadrature import gauss_legendre
    x, w = gauss_legendre(n_q, 0.0, 1.0)
    out = {}
    for r in manifest.read_csv(os.path.join(d, "p1_neural_mode_sweep.csv")):
        if not r["arm"].startswith("f_eig_pielm") or int(r["mode"]) != 1:
            continue
        nf, P = int(r["arm"].split("nf=")[1].rstrip(")")), []
        for sd in range(n_seeds):
            rng = np.random.default_rng(sd)
            a, b = rng.uniform(-scale, scale, nf), rng.uniform(-scale, scale, nf)
            P.append(_features(x, a, b)[0])
        v = ranks_from_singular_values(np.array(P), w)
        out[str(nf)] = {"n": n_seeds, "nominal": nf, **{t: float(np.median(c)) for t, c in v.items()},
                        "archived": {t: float(r[f"rank_tol_{t}"]) for t in v}}
    return out


DENSE_PAIRS = {"R5_quadrature": ("n40_proj_diag", "proj_diag_4k"), "R5_storage": ("n40_raw_diag", "n40_proj_diag"), "R5_assigned_r": ("n40_basis_0.1", "n40_proj_diag")}


def dense_threshold_grid(d: str) -> dict:
    """보완 2의 세 대비 — 수렴 문은 그대로 두고 e_λ와 MAC 문턱만 바꿔 다시 센다(본 대비의 `gate_grid`와 같은 격자)."""
    cell = {c: _by_seed(_recs(d, f"p4_r1_{c}_records.jsonl")) for c in {q for ab in DENSE_PAIRS.values() for q in ab}}
    out = {}
    for k, (a, b) in DENSE_PAIRS.items():
        out[k] = {}
        for e in GRID_ELAM:
            for m in GRID_MAC:
                x, y = (np.array([reclassify(r, float(r["tail_0.1"]) <= 1e-3, m, e) == "correct" for r in cell[c]], int) for c in (a, b))
                out[k][f"{e:g}|{m:g}"] = {"a": int(x.sum()), "b": int(y.sum()), "difference": int((x - y).sum()), "p_exact": signflip_p(x - y)}
    return out


def mode_error_auc(d: str, B: int = 5000, seed: int = ml.BOOT_SEED) -> dict:
    """fp32의 저장 시 1회 직교화 — 모드 6의 실패를 저장 집합의 결손과 바로 앞 모드(5)의 오차가 얼마나 가르는가(AUC, 시드 부트스트랩).

    제 이력(`own`)과 공통 접두부(`common`)를 따로, 수렴 문을 둔 분류와 뺀 분류로 각각 센다. RF에서는 저장하는 장이 보고하는 장이므로
    ‖I − C‖₂는 보고한 모드들의 상호 직교성이기도 하다."""
    rng0 = lambda: np.random.default_rng(seed)                                                           # noqa: E731
    keys = ("dev_identity", "kappa_gram_times_eps", "mgs_defect")
    dg = {("own", int(r["seed"])): r for r in manifest.read_csv(os.path.join(d, "p1_r1_fp32_rf_diag.csv")) if r["arm"] == "rf_fp32" and int(r["stage_mode"]) == 6}
    dg.update({("common", int(r["seed"])): r for r in manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix_diag.csv")) if r["arm"] == "cgs"})
    runs = {"own": (_recs(d, "p1_rf_fp32_records.jsonl"), _recs(d, "p1_rf_fp32_records.jsonl", mode=6)),
            "common": (_recs(d, "p1_r1_fp32_prefix_records.jsonl", arm="prefix_mgs"), _recs(d, "p1_r1_fp32_prefix_records.jsonl", arm="cgs", mode=6))}
    out = {}
    for name, (pre, last) in runs.items():
        low, five, six = [r for r in pre if int(r["mode"]) <= 5], _by_seed([r for r in pre if int(r["mode"]) == 5]), _by_seed(last)
        X = {**{k: np.array([float(dg[(name, s)][k]) for s in range(N)]) for k in keys}, "mode5_e_lam": np.array([float(r["e_lam"]) for r in five]),
             "mode5_one_minus_mac": np.array([1.0 - float(r["mac"]) for r in five])}
        out[name] = {"modes_1_to_5": {"n": len(low), "correct": int(_ok(low).sum()), "max_e_lam": max(float(r["e_lam"]) for r in low),
                                      "max_one_minus_mac": max(1.0 - float(r["mac"]) for r in low)}}
        for gate, ok in (("gate", _ok(six)), ("no_gate", np.array([_accurate(r) for r in six], int))):
            bad, rng, bs = ok == 0, rng0(), {k: [] for k in X}
            for _ in range(B):
                i = rng.integers(0, N, N)
                for k, v in X.items():
                    bs[k].append(auc(v[i][bad[i]], v[i][~bad[i]]))
            out[name][gate] = {k: {"value": auc(v[bad], v[~bad]), "ci": [float(q) for q in np.nanquantile(bs[k], (0.025, 0.975))]} for k, v in X.items()}
            out[name][gate + "_n_fail"] = int(bad.sum())
    for v in out.values():                                                   # 실패 수는 따로 둔다 — 위 두 묶음은 AUC만 담는다
        v["n_fail"] = {g: v.pop(g + "_n_fail") for g in ("gate", "no_gate")}
    return out


def repeated_runs(d: str) -> dict:
    """같은 설정을 다시 학습한 실행을 모두, 가장 먼저 남은 기록과 견준다 — 일치하지 않는 것도 함께 적는다.

    순차 갈래(fp64)의 몇 모드는 기록된 e_λ가 10⁻¹⁵ 크기로 다르다. 그 모드의 50시드가 한꺼번에 다르므로 학습이 아니라 채점에 쓴
    기준 고유값의 반올림이 바뀐 것이다."""
    same = {"a_prime_frozen": "a_prime_projection_diagonal", "b_frozen": "b_projection_exact", "b_projection_exact_fp32_rerun": "b_projection_exact", "gram_fp32": "b_projection_exact",
            "prefix_mgs": "b_prime_projection_qr", "small_r_alpha=0.01": "basis_alpha=0.01", "small_r_exact_alpha=0.01": "basis_exact_alpha=0.01",
            "e_simultaneous_subspace(obj=trace)": "e_simultaneous_subspace"}
    groups = {
        "sequential arms, P1 in fp64": (("p1_neural", "p1_neural_qr", "p1_neural_warm_cold", "p1_fp64_deep_b", "p1_fp64_deep_qr", "p1_fp64_qcheck_b", "p1_fp64_qcheck_qr", "p1_fp64_budget14", "p1_rf",
                                         "p1_basis_invariance", "p1_basis_exact", "p1_r1_history", "p1_r1_small_r", "p1_r1_small_r_exact"),
                                        lambda r: r.get("ladder") in ("I0", None) and int(r["iters"]) == 4000 and r["arm"][0] not in "de" and not r["arm"].startswith("a_penalty") and r.get("nodes") == "gauss"),
        "sequential arms, P1 in fp32": (("p1_fp32", "p1_rf_fp32", "p1_fp32_qcheck", "p1_fp32_rerun", "p1_r1_fp32_gram", "p1_r1_fp32_prefix", "p1_r1_fp32_rf"),
                                        lambda r: r["arm"] in same or r["arm"] in ("b_projection_exact", "b_prime_projection_qr", "rf_fp32")),
        "P4": (("p4_neural", "p4_neural_arms", "p4_projected_rerun", "p4_raw", "p4_r1_proj_diag_4k", "p4_r1_raw_diag_cont", "p4_r1_raw_exact_4k"), lambda r: int(r["iters"]) == 4000),
        "arm (e), trace objective": (("p1_neural", "p1_e_objective"), lambda r: same.get(r["arm"], r["arm"]) == "e_simultaneous_subspace" and int(r["iters"]) == 4000)}
    out = {}
    for g, (files, keep) in groups.items():
        first, n, bit, cls, gap, per = {}, 0, 0, 0, 0.0, {}
        for f in files:
            for r in filter(keep, _recs(d, f"{f}_records.jsonl")):
                storage = r.get("storage") or ("raw" if f.startswith("p4_raw") else "projected" if f.startswith("p4") else "")
                key = (same.get(r["arm"], r["arm"]), storage, int(r["mode"]), int(r["seed"]))
                if key not in first:
                    first[key] = (f, float(r["e_lam"]), r["outcome"])
                    continue
                src, e, o = first[key]                                       # 한 드라이버가 같은 설정을 두 번 학습한 것(8월의 (b) 모드 1–3)도 여기서 센다
                n, cls, gap = n + 1, cls + (o == r["outcome"]), max(gap, abs(e - float(r["e_lam"])))
                bit += e == float(r["e_lam"])
                per.setdefault((src, f, key[0], key[2]), []).append(e != float(r["e_lam"]))
        bad = [sum(v) for v in per.values() if any(v)]
        out[g] = {"n": n, "bit_identical": bit, "same_class": cls, "max_difference": gap, "seeds_per_differing_mode": min(bad) if bad else None,
                  "differing_modes": sorted({k[3] for k, v in per.items() if any(v)})}
    return out


def _p4_levels(d: str, policy: str) -> dict:
    f = {"projected": "p4_adf_neural_projected.csv", "raw": "p4_adf_neural.csv"}[policy]
    return {(r["arm"], int(r["mode"]), int(r["seed"]), int(r["level"])): float(r["Lam"]) for r in manifest.read_csv(os.path.join(d, f))}


def _p4_rule_records(d: str, policy: str) -> dict:
    f = {"projected": "p4_projected_rerun_records.jsonl", "raw": "p4_raw_records.jsonl"}[policy]
    return {(a, m): _by_seed(_recs(d, f, arm=arm, mode=m)) for a, arm in (("diagonal", DIAG), ("exact", EXACT), ("qr", QR)) for m in (1, 2, 3)}


def p4_lower_mode_origin(d: str) -> dict:
    """사영 저장의 1,200점 실행 — 모드 3이 실패한 시드에서 모드 1·2가 이미 실패했는가, 이미 적분 부족이었는가. 규칙마다 따로 센다."""
    L, R, out = _p4_levels(d, "projected"), _p4_rule_records(d, "projected"), {}
    for a in ("diagonal", "exact", "qr"):
        split = {"failed": [], "rest": []}
        for s in range(N):
            split["rest" if R[(a, 3)][s]["outcome"] == "correct" else "failed"].append(s)
        out[a] = {k: {"n": len(v), "lower_mode_failed": sum(any(R[(a, m)][s]["outcome"] != "correct" for m in (1, 2)) for s in v),
                      "lower_mode_under_integrated": sum(any(_under(L[(a, m, s, 0)], L[(a, m, s, 8)]) for m in (1, 2)) for s in v)} for k, v in split.items()}
    return out


def p4_rule_cells(d: str) -> dict:
    """10월의 4,000회 모드 3 셀 — 표 S37에 실을 분류와 적분 부족의 수. 원시 저장 450칸 전체의 수도 함께 센다."""
    out = {}
    for policy in ("projected", "raw"):
        L, R = _p4_levels(d, policy), _p4_rule_records(d, policy)
        for a in ("diagonal", "exact", "qr"):
            rr = R[(a, 3)]
            out[f"{policy}_{a}"] = {"correct": int(_ok(rr).sum()), "accurate": sum(_accurate(r) for r in rr), **{k: sum(r["outcome"] == k for r in rr) for k in ("lower_mode_basin", "spurious", "non_converged")},
                                    "under_integrated": sum(r["outcome"] != "correct" and _under(L[(a, 3, s, 0)], L[(a, 3, s, 8)]) for s, r in enumerate(rr))}
        if policy == "raw":
            bad = [(a, m, s) for (a, m), rr in R.items() for s, r in enumerate(rr) if r["outcome"] != "correct"]
            out["raw_cells_not_correct"] = {"n": len(bad), "under_integrated": sum(_under(L[(*q, 0)], L[(*q, 8)]) for q in bad)}
    return out


def schedule_effect(d: str) -> dict:
    """학습률 일정은 예산에 비례해 늘어난다(StepLR, ⌊반복/3⌋) — 같은 4,000회 시점에 저장 공간(f ≥ 1/2)으로 넘어간 시드가 일정에 따라 다르다."""
    z, out = np.load(os.path.join(d, "p1_r1_small_r_traj.npz")), {}
    for a in ("0.001", "0.003", "0.01"):
        it, f, g = z[f"it_B20000_a{a}"], z[f"frac_B20000_a{a}"], z[f"frac_B4000_a{a}"]
        i = int(np.flatnonzero(np.asarray(it) == 4000)[0])
        out[a] = {"in_span_at_4000_of_20000": int((f[i] >= 0.5).sum()), "in_span_at_end_of_4000": int((g[-1] >= 0.5).sum()), "in_span_at_end_of_20000": int((f[-1] >= 0.5).sum())}
    return out


def analytic_mode_august(x, n: int) -> np.ndarray:
    """8월 3일 채점에 쓴 기준 모드형(`ff8d851`의 `p1_beam.analytic_mode`) — cosh/sinh를 그대로 쓴 식이라 고차에서 상쇄가 난다."""
    b = float(p1.beta_roots(max(n, 1))[n - 1])
    s = p1._sigma(b)
    x = np.asarray(x, dtype=float)
    return (np.cosh(b * x) - np.cos(b * x)) - s * (np.sinh(b * x) - np.sin(b * x))


def prefix_rescore(d: str, device: str | None = None) -> dict:
    """10월에 다시 푼 P1 접두부(모드 1–2)를 두 기준 모드형으로 채점해 8월 기록과 견준다.

    10월의 게이트(e_λ·MAC·분류가 모두 비트 일치)는 46/100이었다. 그 사이에 채점의 기준 모드형이 상쇄 없는 식으로 바뀌었으므로,
    8월의 식으로 채점하면 재실행 자체가 같은지 알 수 있다. 비트 비교는 기록을 만든 컨테이너에서만 뜻이 있다."""
    import torch
    from torch.func import vmap
    from ..neural import core
    from ..neural import deflation as df
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    old = {(int(r["mode"]), int(r["seed"])): r for r in _recs(d, "p1_neural_records.jsonl", arm="a_prime_projection_diagonal", ladder="I0", nodes="gauss", iters=4000)
           if int(r["mode"]) < 3}
    z = np.load(os.path.join(d, "p1_mlst_prefix.npz"))
    _, wq = core.gauss_nodes(256, dev, torch.float64)
    f1, g1, f2, g2 = (torch.tensor(z[k], device=dev) for k in ("raw_phi1", "raw_d2_1", "raw_phi2", "raw_d2_2"))
    a, b, _ = vmap(lambda p, q, A, B: df.ProjectionDiagonal().apply(p, q, A, B, wq))(f2, g2, f1[:, None, :], g1[:, None, :])
    W, lam, out = np.diag(z["wq"]), p1.beta_roots(14) ** 4, {}
    for name, fn in (("August formula (cosh/sinh)", analytic_mode_august), ("current formula (exponential)", p1.analytic_mode)):
        ref = np.stack([fn(z["xs"], k) for k in range(1, 15)], axis=1)
        n = {"n": 0, "e_lam": 0, "mac": 0, "all_three": 0, "max_mac_difference": 0.0}
        for m, (phi, d2) in ((1, (f1, g1)), (2, (a, b))):
            lm, F = core.rayleigh(phi, d2, wq).clamp_min(0).double().cpu().numpy() ** 0.25, phi.double().cpu().numpy()
            for s in range(N):
                r, o = mt.classify(F[s], float(lm[s]) ** 4, ref, lam, target=m, converged=True, M=W), old[(m, s)]
                e, c = r["e_lam"] == o["e_lam"], r["mac"] == o["mac"]
                n["n"] += 1
                n["e_lam"] += int(e)
                n["mac"] += int(c)
                n["all_three"] += int(e and c and r["outcome"] == o["outcome"])
                n["max_mac_difference"] = max(n["max_mac_difference"], abs(float(r["mac"]) - float(o["mac"])))
        out[name] = n
    return out


SMALL_R = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.05)


def small_r_leakage(d: str, alphas=SMALL_R, device: str | None = None) -> dict:
    """표 7의 '학습 전 누설' 열을 작은 상관까지 — `run_paperA_mlst.p1_basis`의 연산자 수준 계산과 같은 후보·같은 식이다."""
    import torch
    from ..neural import core
    from ..neural import deflation as df
    from ..neural import sequential as sq
    from ..neural.net import EnsembleMLP
    z = np.load(os.path.join(d, "p1_mlst_prefix.npz"))
    pair, wq = [(torch.as_tensor(z[f"raw_phi{k}"]), torch.as_tensor(z[f"raw_d2_{k}"])) for k in (1, 2)], torch.as_tensor(z["wq"])
    Q = ml._orthonormal_pair(pair, wq)
    Qp = torch.stack([Q[0][0], Q[1][0]])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ens = EnsembleMLP(N, seed=2, device=dev)                                # 모드 3 단계의 초기 망
    with torch.no_grad():
        cand = core.eval_phi(ens, torch.as_tensor(z["xs"], device=dev))[0].cpu()
    nrm = lambda v: float(torch.sqrt((wq * v * v).sum()))                                                # noqa: E731
    out = {}
    for a in alphas:
        Vp, leak, gap = sq.mix_basis(Qp, a), [], []
        for s in range(N):
            V = Vp[:, s]
            t = cand[s] - df.project_diagonal(cand[s], V, wq) @ V
            leak.append(float(torch.linalg.vector_norm(torch.einsum("ki,i,i->k", V, wq, t))) / nrm(t))
            gap.append(abs(sq.diagonal_operator_gap(V, wq) - a / np.sqrt(1 + a * a)))
        out[f"{a:g}"] = {"r": float(a / np.sqrt(1 + a * a)), "leakage_median": float(np.median(leak)), "operator_gap_max_error": float(max(gap))}
    return out


def gram_regularization(d: str, params: str | None = None, device: str | None = None) -> dict:
    """원시 저장 + 그람의 끝 망(50시드)에서, 정규화를 넣은 사영과 뺀 사영의 차이."""
    import torch
    from torch.func import vmap
    from ..neural import p4_neural as pn
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pts, w = pn.quadrature(20, dev)
    z = np.load(params or os.path.join(d, "p4_params_raw.npz"))
    with torch.no_grad():
        S = [ml._p4_states(ml._p4_ensemble(z, "exact", m, 64, 4, dev), pts, 20000) for m in (1, 2, 3)]
        P, M = torch.stack(S[:2], 1), lambda A: ml._p4_mass(A, w)
        reg = vmap(lambda a, b: pn._project_exact(a, b, w))(S[2], P)
        mgs = vmap(lambda a, b: pn._project_qr(a, b, w))(S[2], P)
        B = M(P)
        G = torch.einsum("sin,sjn->sij", B, B)
        free = S[2] - torch.einsum("si,si...->s...", torch.linalg.solve(G, torch.einsum("sin,sn->si", B, M(S[2]))), P)
        nrm = lambda A: torch.linalg.vector_norm(M(A), dim=1)                                           # noqa: E731
        lam = lambda A: vmap(lambda a: pn._rq_from_state(a, w, .29))(A)                                 # noqa: E731
        return {"n": N, "field_vs_unregularized_max": float((nrm(reg - free) / nrm(free)).max()),
                "field_vs_weighted_mgs_max": float((nrm(reg - mgs) / nrm(mgs)).max()), "eigenvalue_max": float((lam(reg) / lam(free) - 1).abs().max()),
                "smallest_gram_eigenvalue_over_regularization": float(torch.linalg.eigvalsh(G)[:, 0].min() / 1e-14)}


def main(outdir=None, device=None, params: str | None = None) -> dict:
    """`paperA_r1_reanalysis.json` — torch나 망 파일이 없으면 그것이 필요한 항목만 빠진다."""
    d, launch = manifest.ensure_outdir(outdir), manifest.launch_provenance()
    out = {"status": "re-aggregation of committed data; post hoc; no training",
           **{f.__name__: f(d) for f in (
               p4_gate_free, chain_costs, holm_table_s24, strict_basins, neighbour_ratios, rerun_agreement, archived_network_scores, revision_gates,
               trained_basis_ranks, random_feature_ranks, dense_threshold_grid, mode_error_auc, repeated_runs,
               p4_lower_mode_origin, p4_rule_cells, schedule_effect)}}
    for name, fn in (("prefix_rescore", lambda: prefix_rescore(d, device)), ("small_r_leakage", lambda: small_r_leakage(d, device=device)),
                     ("gram_regularization", lambda: gram_regularization(d, params, device))):
        try:
            out[name] = fn()
        except (ImportError, FileNotFoundError) as e:
            out[name] = {"skipped": f"{type(e).__name__}: {e}"}
    manifest.write_json(os.path.join(d, "paperA_r1_reanalysis.json"), out)
    manifest.write_json(os.path.join(d, "manifest_paperA_r1_reanalysis.json"), manifest.build({
        "driver": "paperA_r1_reanalysis.main", "launch": launch, "training": False, "outputs": ["paperA_r1_reanalysis.json"]}))
    return out


if __name__ == "__main__":
    import sys
    main(params=sys.argv[1] if len(sys.argv) > 1 else None)
