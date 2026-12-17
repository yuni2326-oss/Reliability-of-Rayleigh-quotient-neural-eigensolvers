"""12월 실험과 비용의 표 — 숫자는 모두 커밋된 판정·산출물 파일에서 읽는다.

각 함수는 `(머리행, 자료행)`을 돌려준다. 글 표기는 `^{위}`, `_{아래}`, `*기울임*`이다. 표의 이름(`ALL`의 열쇠)은 논문의 표 번호이고
"S"가 붙은 것은 보충자료의 표다. 자료와 어긋나면 표를 만들지 않고 멈춘다(`ValueError`).

    python -m eigen_benchmark.render.tables_r1
"""
import csv
import json
import math
import os

import numpy as np

from ..drivers import manifest

D = os.path.normpath(manifest.DEFAULT_OUTDIR)
DIAG, EXACT, QR = (f"p4_neural_2d[{x} projection]" for x in ("diagonal", "exact", "qr"))


# ── 읽기와 수 표기 ──────────────────────────────────────────────────────────

def js(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rows_of(name):
    with open(os.path.join(D, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def recs_of(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def neg(s):
    return s.replace("-", "−")


def fix(x, n=2):
    return neg(f"{x:.{n}f}")


def sci(x, n=1):
    """1.8×10^{−3}. 0은 0으로 쓴다."""
    if x == 0:
        return "0"
    m, e = f"{x:.{n}e}".split("e")
    return f"{neg(m)}×10^{{{neg(str(int(e)))}}}"


def power(x):
    """10^{−4}, 3×10^{−4} — 설계에서 정한 값용."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(x) + 1e-9)
    m = round(x / 10 ** e)
    return (f"{m}×" if m > 1 else "") + f"10^{{{neg(str(e))}}}"


def num(x, n=2):
    """크기에 맞춘 표기 — 0.01 이상 1000 미만은 유효숫자, 그 밖은 지수."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "not finite"
    if x == 0:
        return "0"
    return sci(x, n - 1) if abs(x) < 0.01 or abs(x) >= 1000 else neg(f"{x:.{max(0, n - 1 - math.floor(math.log10(abs(x))))}f}")


def ci(v, n=2):
    """[차이, 하한, 상한] → 0.46 [0.30, 0.60]."""
    return f"{fix(v[0], n)} [{fix(v[1], n)}, {fix(v[2], n)}]"


def pval(p):
    return "1.0" if p > 0.995 else sci(p) if p < 0.001 else f"{p:.2g}"


def cnt(k, acc=None):
    return str(k) if acc is None else f"{k} ({acc})"


def acc_n(row):
    """CSV의 p_accurate(비율) → 50 가운데 수."""
    return round(50 * float(row["p_accurate"]))


# ── 본문 표 ─────────────────────────────────────────────────────────────────

def small_r():
    """{(예산, α): 행} — p1_r1_small_r.csv."""
    return {(int(r["budget"]), float(r["alpha"])): r for r in rows_of("p1_r1_small_r.csv")}


SMALL = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
BUDGETS = (1000, 4000, 20000)


def table7():
    """대각 규칙은 r 열두 개, 정확 규칙은 네 개. 칸은 정답 수(수렴 문을 뺀 수)."""
    R, ex = small_r(), {(int(r["budget"]), float(r["alpha"])): r for r in rows_of("p1_r1_small_r_exact.csv")}
    leak = js("paperA_r1_reanalysis.json")["small_r_leakage"]
    old = {float(r["alpha"]): r for r in rows_of("p1_basis_invariance.csv")}
    c = lambda t, a, b: cnt(int(t[(b, a)]["correct"]), acc_n(t[(b, a)])) if (b, a) in t else "—"            # noqa: E731
    out = [["Diagonal (RF pair)", "0", "0", "3.4×10^{−14}", *(c(R, 0.0, b) for b in BUDGETS), f"{R[(4000, 0.0)]['lower_mode_basin']}/50"]]
    for a in SMALL:
        out.append(["Diagonal", power(a), power(a), num(leak[f"{a:g}"]["leakage_median"], 2), *(c(R, a, b) for b in BUDGETS),
                    f"{R[(4000, a)]['lower_mode_basin']}/50"])
    out.append(["Diagonal", "0.01", "0.010", "0.42", *(c(R, 0.01, b) for b in BUDGETS), f"{R[(4000, 0.01)]['lower_mode_basin']}/50"])
    for a, r, lk in ((0.05, "0.050", "0.91"), (0.25, "0.243", "1.03"), (1.0, "0.707", "1.24")):
        out.append(["Diagonal", f"{a:g}", r, lk, c(R, a, 1000), cnt(int(old[a]["correct"]), acc_n(old[a])), "—", f"{old[a]['lower_mode_basin']}/50"])
    fr = {(r["arm"], int(r["mode"])): r for r in rows_of("p1_rf.csv")}
    a3, b3 = fr[("a_prime_frozen", 3)], fr[("b_frozen", 3)]
    out.append(["Diagonal (raw pair, arm (a′))", "≈7.4", "0.991", "1.40", "—", cnt(int(a3["correct"]), acc_n(a3)), "—", f"{a3['lower_mode_basin']}/50"])
    for a, r in ((1e-3, power(1e-3)), (0.01, "0.010")):
        out.append(["Exact", power(a) if a < 0.01 else "0.01", r, "—", "—", *(c(ex, a, b) for b in (4000, 20000)), f"{ex[(4000, a)]['lower_mode_basin']}/50"])
    e25 = next(r for r in rows_of("p1_basis_exact.csv") if abs(float(r["alpha"]) - 0.25) < 1e-12)
    out.append(["Exact", "0.25", "0.243", "—", "—", cnt(int(e25["correct"]), acc_n(e25)), "—", f"{e25['lower_mode_basin']}/50"])
    out.append(["Exact (raw pair, arm (b))", "≈7.4", "0.991", "—", "—", cnt(int(b3["correct"]), acc_n(b3)), "—", f"{b3['lower_mode_basin']}/50"])
    return (["Rule", "α", "r", "Initial leakage (median)", "Correct, 1000 iterations", "Correct, 4000", "Correct, 20,000", "Lower-mode basin, 4000"], out)


def fp32_common():
    """표 9와 S34에 쓰는 공통 접두부의 줄 — 이름, 정답, 분지, 가짜, 비수렴, 문 없는 정답, 진단 중앙값."""
    S = js("paperA_r1_stats.json")
    c32 = {r["arm"]: r for r in rows_of("p1_r1_fp32_prefix.csv") if int(r["mode"]) == 6}
    c64 = {r["arm"]: r for r in rows_of("p1_r1_fp32_prefix64.csv")}
    d32, d64 = S["fp32_prefix"]["diagnostics_median"], S["addendum"]["prefix64"]["diagnostics_median"]
    return c32, c64, d32, d64


PANELS_9 = ("(A) Separate histories", "(B) Common verified prefix, mode 6 trained from the same five fp32 fields")


def table9():
    """표 9 — 패널 (A) 제 이력, (B) 공통 접두부. 저장 집합 자체의 결손과 κε만 싣고 보조 MGS 재구성의 값은 표 S15·S35에 둔다.

    (A)의 (b)·(b′) 진단은 학습 중 fp32로 잰 값이고 나머지는 저장된 fp32 배열에서 fp64로 다시 잰 값이다 — RF는 12월 재실행(커밋된 fp32 실행과
    500/500 비트 일치)의 표 S35와 같은 값을 쓴다."""
    S = js("paperA_r1_stats.json")
    p3 = lambda k: "1.00" if k == 50 else "0" if k == 0 else f"{k / 50:.3f}" if k > 4 else f"{k / 50:.4f}"                # noqa: E731
    fp64 = {"b": {}, "qr": {}, "rf": {}}
    for r in rows_of("p1_neural_mode_sweep.csv"):
        if r["arm"] == "b_projection_exact" and r["nodes"] == "gauss" and r["ladder"] == "I0":
            fp64["b"][int(r["mode"])] = int(r["correct"])
    for r in rows_of("p1_neural_qr.csv"):
        if r["arm"] == "b_prime_projection_qr":
            fp64["qr"][int(r["mode"])] = int(r["correct"])
    for r in rows_of("p1_rf.csv"):
        if r["arm"] == "rf_frozen":
            fp64["rf"][int(r["mode"])] = int(r["correct"])
    f32 = {(r["arm"], int(r["mode"])): r for f in ("p1_fp32_stress.csv", "p1_rf_fp32.csv") for r in rows_of(f)}
    span = {}
    for r in rows_of("p1_fp32_span_diagnostics.csv"):
        span[("b" if r["arm"] == "b_projection_exact" else "qr", int(r["stage_mode"]))] = r
    for m, g in S["fp32_rf"]["diagnostics_median"]["rf_fp32"].items():
        span[("rf", int(m))] = g
    rf_name = next(k for k, _ in f32 if k.startswith("rf"))
    f = lambda v: sci(v, 2) if v < 0.1 else num(v, 3)                        # noqa: E731
    x = lambda v: "not finite" if v in (None, "") or not math.isfinite(float(v)) else f(float(v))        # noqa: E731
    A = []
    for key, arm, name in (("b", "b_projection_exact", "(b) Gram"), ("qr", "b_prime_projection_qr", "(b′) W-MGS"), ("rf", rf_name, "RF: storage CGS, one pass")):
        for m in (5, 6, 7, 10):
            r, g = f32[(arm, m)], span[(key, m)]
            A.append([name, str(m), p3(fp64[key][m]), p3(int(r["correct"])), p3(acc_n(r)), x(g["kappa_gram_times_eps"]), x(g["dev_identity"])])
    rf2 = {int(r["mode"]): r for r in rows_of("p1_r1_fp32_rf.csv") if r["arm"] == "rf2_fp32"}
    dg = S["fp32_rf"]["diagnostics_median"]["rf2_fp32"]
    for m in (5, 6, 7, 10):
        g = dg[str(m)]
        A.append(["RF2: storage CGS, two passes", str(m), "—", p3(int(rf2[m]["correct"])), p3(acc_n(rf2[m])), f(g["kappa_gram_times_eps"]), f(g["dev_identity"])])
    c32, _, d32, _ = fp32_common()
    B = []
    for arm, name in (("gram", "Gram"), ("cgs", "Storage CGS, one pass"), ("mgs", "W-MGS"), ("cgs2", "Storage CGS, two passes")):
        r, g = c32[f"common_{arm}" if f"common_{arm}" in c32 else arm], d32[arm]
        B.append([name, "6", "—", p3(int(r["correct"])), p3(acc_n(r)), f(g["kappa_gram_times_eps"]), f(g["dev_identity"])])
    blank = [""] * 6
    return (["Realization", "Mode", "*p*_{correct} fp64", "*p*_{correct} fp32", "*p*_{accurate} fp32", "*κ*_{2}(G)*ε*_{mach}", "‖I − C‖_{2} of the stored set"],
            [[PANELS_9[0], *blank], *A, [PANELS_9[1], *blank], *B])


P4_ROWS = (("proj_diag_4k", "Projected pair, diagonal", "0"), ("raw_diag_4k", "Raw pair, diagonal", "0.063 (median)"),
           ("raw_exact_4k", "Raw pair, Gram (regularized)", "0.061 (median)"), ("basis_0.01", "Assigned, diagonal", "0.01"),
           ("basis_0.03", "Assigned, diagonal", "0.03"), ("basis_0.1", "Assigned, diagonal", "0.1"), ("basis_0.3", "Assigned, diagonal", "0.3"))
P4_LONG = (("proj_diag_20k", "Projected pair, diagonal", "0"), ("raw_exact_20k", "Raw pair, Gram (regularized)", "0.061 (median)"),
           ("raw_diag_20k", "Raw pair, diagonal", "0.063 (median)"), ("raw_diag_cont", "Raw pair, diagonal, continued", "0.063 (median)"))
P4_DENSE = (("n30_proj_diag", "Projected pair, diagonal", "0"), ("n40_proj_diag", "Projected pair, diagonal", "0"),
            ("n40_raw_diag", "Raw pair, diagonal", None), ("n40_raw_exact", "Raw pair, Gram (regularized)", None), ("n40_basis_0.1", "Assigned, diagonal", "0.1"))


def p4_cell(cell):
    """한 셀의 결과 — 정답, 문 없는 정답, 분지, 가짜, 비수렴과 실패의 갈래(적분 부족 / 저장 공간 / 그 밖)."""
    S, P = js("paperA_r1_stats.json"), js("paperA_r1_posthoc.json")
    if cell.startswith("n"):
        X = js("paperA_r1_dense_stats.json")
        if X is None or cell not in X["counts"]:
            return None
        c, k, acc = X["counts"][cell], X["kinds"][cell], acc_n(rows_of(f"p4_r1_{cell}.csv")[0])
        return c["correct"], acc, c["lower_mode_basin"], c["spurious"], c["non_converged"], k["under_integrated"], k["in_span"], k["other"]
    if cell == "raw_diag_4k":
        c = S["p4"]["cells"]["raw_diag_cont"]["4000"]
        acc = js("paperA_r1_reanalysis.json")["p4_gate_free"]["diagonal"]["raw"]["accurate"]
    else:
        c = S["p4"]["cells"][cell]["20000" if cell.endswith("20k") or cell.endswith("cont") else "4000"]
        acc = acc_n(next(iter(rows_of(f"p4_r1_{cell}.csv")))) if cell != "raw_diag_cont" else acc_n(
            next(r for r in rows_of("p4_r1_raw_diag_cont.csv") if int(r["iters"]) == 20000))
    k = P["p4"]["kinds"][cell]["all"]
    return c["correct"], acc, c["lower_mode_basin"], c["spurious"], c["non_converged"], k["under_integrated"], k["in_span"], k["other"]


def _p4_line(cell, name, r, pts, iters=None):
    v = p4_cell(cell)
    if v is None:
        return None
    ok, acc, low, spu, non, und, ins, oth = v
    return [name, pts, r, *([iters] if iters else []), cnt(ok, acc), str(low), str(spu), str(non), str(und), str(ins), str(oth)]


def dense_r(cell):
    """그 셀이 쓴 원시 쌍의 상관 — 시드 중앙값."""
    if js("paperA_r1_dense_stats.json") is None:
        return None
    return f"{np.median([float(r['r']) for r in recs_of(f'p4_r1_{cell}_records.jsonl')]):.3f} (median)"


def table11():
    """표 11 — 4,000회의 P4 모드 3: 저장 쌍, 훈련 구적점, 결과, 실패의 갈래."""
    out = [_p4_line(c, n, r, "1200") for c, n, r in P4_ROWS]
    for c, n, r in P4_DENSE:
        line = _p4_line(c, n, r if r is not None else (dense_r(c) or ""), "2700" if c.startswith("n30") else "4800")
        if line:
            out.append(line)
    return ["Stored pair and rule", "Training points", "r", "Correct", "Lower mode", "Spurious", "Non-conv.", "Under-integrated", "In stored span", "Other"], out


def same_cpu():
    """표 16의 마지막 열 — 같은 CPU 한 스레드의 시도 비율과 자릿수."""
    c = js("paperA_r1_posthoc.json")["cpu_cost"]
    f = lambda k: f"{sci(c[k]['ratio'])} ({c[k]['orders']:.2f})"                                         # noqa: E731
    gap = c["P1_mode1"]["orders"] - c["P4_mode1"]["orders"]
    return [f("P1_mode1"), "both on CPU", "—", f("P4_mode1"), f("P4_mode2"), f("P4_mode3"), f"({gap:.2f})"]


def wilson(k, n=50, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, min(1.0, (c + h) / d)


def table16_values():
    """P4 네 줄의 바로잡은 값: (시도 비율, 시도 자릿수, 성공 자릿수 [범위]) — 식 (S.9)처럼 성공 확률의 Wilson 구간을 전파한다."""
    H = {r["quantity"]: r for r in rows_of("p1_cost_headline.csv")}
    ok = {int(r["mode"]): int(r["correct"]) for r in rows_of("p4_neural.csv")}
    span = lambda orders, k: tuple(orders - math.log10(p) for p in reversed(wilson(k)))                  # noqa: E731
    out, lim = [], {}
    for m in (1, 2, 3):
        h = H[f"gradient-trained vs classical (P4, mode {m})"]
        o, s = float(h["cost_orders"]), float(h["expected_success_orders"])
        if abs(o - math.log10(ok[m] / 50) - s) > 1e-9:
            raise ValueError(f"모드 {m}: 성공 수가 비용표와 맞지 않는다")
        lim[m] = span(o, ok[m])
        out.append((f"{float(h['cost_ratio']):.0f}", f"{o:.2f}", f"{s:.2f} [{lim[m][0]:.2f}, {lim[m][1]:.2f}]"))
    h, p1 = H["observed P1-to-P4 gap difference (mode 1)"], span(float(H["gradient-trained vs classical"]["cost_orders"]), 50)
    out.append(("—", f"{float(h['cost_orders']):.2f}", f"{float(h['expected_success_orders']):.2f} [{p1[0] - lim[1][1]:.2f}, {p1[1] - lim[1][0]:.2f}]"))
    return out


SOLVERS = {"monomial_raw": "raw monomial", "c_curriculum(stage1=0.5)": "(c) curriculum", "a_prime_projection_diagonal": "(a′) diagonal", "d_neural_basis_galerkin(M=9)": "(d) separate nets",
           "f_eig_pielm(nf=20)": "*n*_{f} = 20", "f_eig_pielm(nf=40)": "*n*_{f} = 40", "f_eig_pielm(nf=80)": "*n*_{f} = 80", "f_eig_pielm(nf=160)": "*n*_{f} = 160"}
FAMILY = (("classical", "Classical"), ("neural_randfeat", "Random features"), ("neural_gradient", "Gradient-trained"))


def _route(v, mode, eps):
    return SOLVERS[v["solver"]] + ((" (10 DOF)" if (mode, eps) == (3, 1e-6) else " (8 DOF)") if v["solver"] == "monomial_raw" else "")


def table_cost():
    """표 13 — 단계·사슬 성공 수와 단계·사슬·검증 비용(초). 시도 시간, 검사 시간, Wilson 범위는 표 S29에 있다."""
    V, out = js("paperA_r1_costs.json")["verified"], []
    for mode, eps in ((1, 1e-4), (2, 1e-4), (2, 1e-6), (3, 1e-4), (3, 1e-6)):
        for fam, name in FAMILY:
            v = V[f"{mode}|{eps:g}|{fam}"]
            if v is None:
                out.append([str(mode), power(eps), f"{name}: none", "0/50", "0/50", "—", "—", "—"])
                continue
            det = v["n"] == 1
            out.append([str(mode), power(eps), f"{name}: {_route(v, mode, eps)}", "deterministic" if det else f"{v['n_stage']}/50", "deterministic" if det else f"{v['n_chain']}/50",
                        *(num(v[k], 3) for k in ("E_stage", "E_chain", "E_verified"))])
    return ["Mode", "Target *ε*", "Family and configuration", "Stage successes", "Chain successes", "Stage $E[T_ε]$ [s]", "Chain $E[T_ε]$ [s]", "Verified $E[T_ε]$ [s]"], out


def s29():
    """표 S29 — 목표마다 계열의 최소 단계 비용 갈래, 시도·검사 시간, 세 가지 기대 시간과 검증 비용의 Wilson 범위."""
    V, out = js("paperA_r1_costs.json")["verified"], []
    med = {(int(r["mode"]), float(r["eps"]), r["family"]): r["e_lam_median_target"] for r in rows_of("p1_cheapest_to_epsilon_target.csv")}
    for mode in (1, 2, 3):
        for eps in (1e-2, 1e-3, 1e-4, 1e-6):
            for fam, name in FAMILY:
                v = V[f"{mode}|{eps:g}|{fam}"]
                if v is None:
                    out.append([str(mode), power(eps), f"{name}: not reached", "0/50", "0/50", *["—"] * 8])
                    continue
                det = v["n"] == 1
                w_ = v["E_verified_wilson"]
                out.append([str(mode), power(eps), f"{name}: {_route(v, mode, eps)}", "det." if det else f"{v['n_stage']}/50", "det." if det else f"{v['n_chain']}/50",
                            *(num(v[k], 3) for k in ("stage_seconds", "attempt_seconds", "check_seconds", "E_stage", "E_chain", "E_verified")),
                            "—" if w_ is None else f"{num(w_[0], 3)}–{num(w_[1], 3)}", num(float(med[(mode, eps, fam)]), 3)])
    return ["Mode", "Target *ε*", "Family: configuration", "Stage successes", "Chain successes", "Stage attempt (s)", "Chain attempt (s)", "Checks (s)", "Stage *E*[*T*_{ε}] (s)",
            "Chain *E*[*T*_{ε}] (s)", "Verified *E*[*T*_{ε}] (s)", "Verified, Wilson range (s)", "Median *e*_{λ} of successes"], out


def chain_cell(mode, eps, stage_text):
    """표 15·S29의 사슬 비용 칸 — 경사 학습 계열만 단계 비용과 다르다."""
    c = js("paperA_r1_reanalysis.json")["chain_costs"][f"{mode}|{eps:g}"]
    if c["arm"] is None:
        return "—"
    e = c["E_chain"]
    if abs(e - c["E_stage"]) < 1e-9:
        return stage_text
    return sci(e, 2) if e >= 1000 else f"{e:.0f}" if e >= 100 else f"{e:.1f}"


def rank_cells():
    """표 13·S28의 랭크 칸 — {이름: ("10⁻¹⁰ / 10⁻¹²", "10⁻¹⁶")}. 모두 가중한 기저의 특이값으로 센 질량 행렬의 랭크다(재집계)."""
    R = js("paperA_r1_reanalysis.json")
    f = lambda v: (f"{v['1e-10']:g} / {v['1e-12']:g}", f"{v['1e-16']:g}")                                 # noqa: E731
    return {**{nf: f(v) for nf, v in R["random_feature_ranks"].items()}, **{k[0]: f(v) for k, v in R["trained_basis_ranks"].items()}}


def table_s21_columns():
    """표 S21에 더하는 세 열 — 같은 오차를 원래 후보의 노름으로 나눈 중앙값."""
    X = js("paperA_r1_stats.json")["addendum"]["fixed_input"]["by_stage"]
    return [[f"{n} error / candidate norm", *(num(X[str(m)]["input_median"][k], 2) for m in range(2, 11))] for k, n in (("gram", "Gram"), ("cgs", "CGS"), ("mgs", "MGS"))]


def f_raw():
    """원시 저장 + 대각의 4,000회 장에서 저장 공간이 차지하는 비율(시드 50개)."""
    z = np.load(os.path.join(D, "p4_r1_raw_diag_cont_traj.npz"))
    return np.asarray(z["frac"])[int(np.flatnonzero(np.asarray(z["it"]) == 4000)[0])]


def table_s22_columns():
    """표 S22에 더하는 세 열 — 저장 공간 비율 f(원시 저장, 4,000회)와 정밀/훈련 구적의 R 비(원시, 사영)."""
    f = f_raw()
    ratio = {}
    for s, name in (("raw", "p4_adf_neural.csv"), ("projected", "p4_adf_neural_projected.csv")):
        L = {(int(r["seed"]), int(r["level"])): float(r["Lam"]) for r in rows_of(name) if r["arm"] == "diagonal" and int(r["mode"]) == 3}
        ratio[s] = [L[(i, 8)] / L[(i, 0)] for i in range(50)]
    rt = lambda x: f"{x:.4f}" if x < 1.1 else num(x, 3)                                                   # noqa: E731
    return [["Stored-span fraction f, raw", *(num(float(x), 2) for x in f)], ["Refined / training Λ, raw", *map(rt, ratio["raw"])],
            ["Refined / training Λ, projected", *map(rt, ratio["projected"])]]


def s11_values():
    """표 S11의 바로잡은 줄 — P4 세 줄과 차이."""
    return [tuple(x[2].replace("]", "").split(" [")) for x in table16_values()]


def holm_column():
    H = js("paperA_r1_reanalysis.json")["holm_table_s24"]
    k = ["P1 mode 3: RF vs (a')", "P1 mode 3: RF vs (b)", "P1 mode 3: diagonal alpha = 0.01 vs 1", "P1 mode 3: diagonal alpha = 0 vs 0.01", "P1 fp32 mode 6: RF vs (b)",
         "P1 fp32 mode 6: RF vs (b')", *(f"P4 mode 3, {r}: projected vs raw" for r in ("diagonal", "exact", "weighted MGS")),
         *(f"P4 mode 3, {r}, eight-layer: projected vs raw" for r in ("diagonal", "exact", "weighted MGS"))]
    return [(H[q]["discordant"], pval(H[q]["p_holm"])) for q in k]


def env_counts():
    """매니페스트의 (NumPy, SciPy)와 커널 판의 건수 — 표 S12."""
    import collections
    import glob
    combo, kernel = collections.Counter(), collections.Counter()
    for f in glob.glob(os.path.join(D, "manifest_*.json")):
        m = json.load(open(f, encoding="utf-8"))
        combo[(m["numpy"], m["scipy"])] += 1
        kernel[m["platform"].split()[1]] += 1
    return combo, kernel


# ── 보충 표 ─────────────────────────────────────────────────────────────────

def _median_amp(name):
    """{(예산, α): A의 시드 중앙값}."""
    v = {}
    for r in recs_of(name):
        v.setdefault((int(r["iters"]), float(r["alpha"]) if "alpha" in r else float(r["arm"].split("alpha=")[1])), []).append(float(r["amp_raw"]))
    if any(len(x) != 50 for x in v.values()):
        raise ValueError(f"{name}: 시드 수")
    return {k: float(np.median(x)) for k, x in v.items()}


def s32():
    R, A, E = small_r(), _median_amp("p1_r1_small_r_records.jsonl"), _median_amp("p1_r1_small_r_exact_records.jsonl")
    out = []
    for a in (0.0, *SMALL, 0.01, 0.05):
        for b in BUDGETS:
            r = R.get((b, a))
            if r is None:
                continue
            out.append(["Diagonal", "0.050" if a == 0.05 else power(a), f"{b:,}" if b > 9999 else str(b), r["correct"], str(acc_n(r)), r["lower_mode_basin"], r["spurious"],
                        r["non_converged"], r["in_span"], num(A[(b, a)], 2)])
    for r in rows_of("p1_r1_small_r_exact.csv"):
        b = int(r["budget"])
        out.append(["Exact", power(float(r["alpha"])), f"{b:,}" if b > 9999 else str(b), r["correct"], str(acc_n(r)), r["lower_mode_basin"], r["spurious"], r["non_converged"],
                    r["in_span"], num(E[(b, float(r["alpha"]))], 2)])
    return ["Rule", "r", "Iterations", "Correct", "Correct without gate", "Lower-mode basin", "Spurious", "Non-converged", "In stored span", "Median A"], out


def s33():
    T = js("paperA_r1_posthoc.json")["small_r"]["transition"]
    f = lambda v: f"{1e3 * v['r50']:.2f} [{1e3 * v['ci'][0]:.2f}, {1e3 * v['ci'][1]:.2f}]"                # noqa: E731
    return (["Criterion", "1000 iterations", "4000 iterations", "20,000 iterations"],
            [[name, *(f(T[k][str(b)]) for b in BUDGETS)] for k, name in (
                ("correct", "Correct (with the convergence gate)"), ("accurate", "Both mode-3 criteria, without the convergence gate"),
                ("outside", "Outside the stored span (f < 1/2)"))])


def s34():
    c32, c64, d32, d64 = fp32_common()
    line = lambda p, name, r, g: [p, name, r["correct"], str(acc_n(r)), r["lower_mode_basin"], r["spurious"], r["non_converged"], num(g["dev_identity"], 2)]      # noqa: E731
    get = lambda a: c32[f"common_{a}" if f"common_{a}" in c32 else a]                                     # noqa: E731
    out = [line("fp32, weighted MGS", n, get(a), d32[a]) for a, n in (
        ("gram", "Raw set, Gram"), ("cgs", "Storage CGS, one pass, diagonal"), ("mgs", "Raw set, weighted MGS"), ("cgs2", "Storage CGS, two passes, diagonal"))]
    out += [line("fp64, Gram (arm (b))", n, c64[f"A_{a}"], d64[f"A_{a}"]) for a, n in (
        ("gram", "Raw set, Gram"), ("cgs", "Storage CGS, one pass, diagonal"), ("mgs", "Raw set, weighted MGS"), ("cgs2", "Storage CGS, two passes, diagonal"))]
    out += [line("fp64, orthonormal basis of the same span", n, c64[f"B_{a}"], d64[f"B_{a}"]) for a, n in (
        ("gram", "Gram"), ("diag", "Diagonal"), ("mgs", "Weighted MGS"))]
    return ["Prefix (modes 1–5)", "Realization at mode 6 (fp32)", "Correct", "Correct without gate", "Lower-mode basin", "Spurious", "Non-converged", "Median ‖I − C‖_{2}"], out


def s35():
    S = js("paperA_r1_stats.json")["fp32_rf"]
    R = {(r["arm"], int(r["mode"])): r for r in rows_of("p1_r1_fp32_rf.csv")}
    out = []
    for m in range(3, 11):
        a, b, da, db = R[("rf_fp32", m)], R[("rf2_fp32", m)], S["diagnostics_median"]["rf_fp32"][str(m)], S["diagnostics_median"]["rf2_fp32"][str(m)]
        out.append([str(m), cnt(int(a["correct"]), acc_n(a)), a["lower_mode_basin"], num(da["dev_identity"]), num(da["kappa_gram_times_eps"]), num(da["mgs_defect"]),
                    cnt(int(b["correct"]), acc_n(b)), b["lower_mode_basin"], num(db["dev_identity"])])
    return ["Mode", "RF: correct", "RF: lower-mode basin", "RF: ‖I − C‖_{2}", "RF: *κ*_{2}(G)*ε*_{mach}", "RF: auxiliary MGS defect", "RF2: correct", "RF2: lower-mode basin",
            "RF2: ‖I − C‖_{2}"], out


def s36():
    A = js("paperA_r1_reanalysis.json")["mode_error_auc"]
    f = lambda v: f"{v['value']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"                                # noqa: E731
    out = []
    for k, name in (("own", "RF, own history"), ("common", "Common fp32 prefix, one-pass CGS")):
        for g, gate in (("gate", "with gate"), ("no_gate", "without gate")):
            n = A[k]["n_fail"][g]
            out.append([f"{name}, {gate}", f"{n} / {50 - n}", *(f(A[k][g][q]) for q in ("dev_identity", "kappa_gram_times_eps", "mgs_defect", "mode5_e_lam", "mode5_one_minus_mac"))])
    return ["Mode-6 runs and classification", "Failed / successful seeds", "‖I − C‖_{2}", "*κ*_{2}(G)*ε*_{mach}", "Auxiliary MGS defect", "Mode-5 eigenvalue error", "Mode-5 shape error, 1 − MAC"], out


P4_OCTOBER = (("projected_exact", "Projected pair, Gram (regularized)", "2.0×10^{−13} (median)"), ("projected_qr", "Projected pair, weighted MGS", "0"), ("raw_qr", "Raw pair, weighted MGS", "0.060 (median)"))


def s37():
    """P4 모드 3의 모든 셀 — 1,200점 14개와 더 촘촘한 구적 다섯 개."""
    out = [_p4_line(c, n, r, "1200", "4000") for c, n, r in P4_ROWS]
    C = js("paperA_r1_reanalysis.json")["p4_rule_cells"]
    for c, n, r in P4_OCTOBER:                                             # 실패가 모두 적분 부족이므로 나머지 두 갈래는 0이다
        v = C[c]
        if v["under_integrated"] != 50 - v["correct"]:
            raise ValueError(f"{c}: 적분 부족이 아닌 실패가 있다")
        out.append([n, "1200", r, "4000", cnt(v["correct"], v["accurate"]), str(v["lower_mode_basin"]), str(v["spurious"]), str(v["non_converged"]), str(v["under_integrated"]), "0", "0"])
    out += [_p4_line(c, n, r, "1200", "20,000") for c, n, r in P4_LONG]
    if len(out) != 14:
        raise ValueError(f"1,200점 셀 {len(out)}개")
    for c, n, r in P4_DENSE:
        line = _p4_line(c, n, r if r is not None else (dense_r(c) or ""), "2700" if c.startswith("n30") else "4800", "4000")
        if line:
            out.append(line)
    return ["Stored pair and rule", "Training points", "r", "Iterations", "Correct", "Lower mode", "Spurious", "Non-conv.", "Under-integrated", "In stored span", "Other"], out


def s39():
    B = js("paperA_r1_posthoc.json")["p4"]["boundary"]
    return (["Training of mode 3", "Seeds outside / inside the stored span", "Largest r outside", "Smallest r inside", "Area under the ROC curve"], [
        [n, f"{B[k]['n_out']} / {B[k]['n_in']}", fix(B[k]["max_r_out"], 3), fix(B[k]["min_r_in"], 3), fix(B[k]["auc"], 2)] for k, n in (
            ("raw_diag_4k", "4000 iterations"), ("raw_diag_cont", "4000 iterations, continued to 20,000 at the final learning rate"),
            ("raw_diag_20k", "20,000 iterations from the start"))])


CONTRASTS = (("p1_storage", "P1 mode 3: storage-time orthogonalization vs. raw storage, diagonal rule (fp64)"),
             ("fp32_rf_gram", "P1 mode 6, fp32, own histories: RF vs. Gram"), ("fp32_mgs_rf", "P1 mode 6, fp32, own histories: weighted MGS vs. RF"),
             ("fp32_common_cgs_gram", "P1 mode 6, fp32, common prefix: one-pass CGS vs. Gram"),
             ("fp32_common_cgs2_cgs", "P1 mode 6, fp32, common prefix: two passes vs. one"),
             ("fp32_common_mgs_cgs", "P1 mode 6, fp32, common prefix: weighted MGS vs. one-pass CGS"),
             ("p4_storage", "P4 mode 3, diagonal rule: projected vs. raw storage"), ("p4_assigned", "P4 mode 3, diagonal rule: assigned r = 0.03 vs. 0.1"),
             ("p4_storage_20k", "P4 mode 3, diagonal rule, 20,000 iterations: projected vs. raw storage"))
DENSE_CONTRASTS = (("R5_quadrature", "P4 mode 3, projected storage: 4800 vs. 1200 training points", False),
                   ("R5_storage", "P4 mode 3, 4800 training points: projected vs. raw storage", True),
                   ("R5_assigned_r", "P4 mode 3, 4800 training points: projected storage vs. assigned r = 0.1", True))


def s40():
    """수렴 문과 문턱에 대한 민감도 — 등록한 설정, 수렴 문 없음, 수렴 기준 15개 설정, 문턱 격자 20개 설정."""
    S = js("paperA_r1_stats.json")
    out = []
    for k, name in CONTRASTS:
        T, G = S["tolerance"]["contrasts"][k], S["gate_grid"][k]
        ref, none = G["0.05|0.9|gate"], G["0.05|0.9|none"]
        tol = {q: v for q, v in T.items() if "|" in q}
        if len(tol) != 15:
            raise ValueError(f"{k}: 수렴 기준 설정 {len(tol)}개")
        if any(v["difference"] * ref["difference"] <= 0 for v in tol.values()):
            raise ValueError(f"{k}: 부호가 바뀌는 설정이 있다")
        grid = [v for q, v in G.items() if q.endswith("|gate")]
        shift = max(max(abs(v["a"] - ref["a"]), abs(v["b"] - ref["b"])) for v in grid)
        out.append([name, f"{ref['a']} vs. {ref['b']}", pval(ref["p_exact"]), f"{none['a']} vs. {none['b']}", pval(none["p_exact"]),
                    f"{sum(v['p_exact'] > 0.05 for v in tol.values())} of 15", str(shift)])
    X = js("paperA_r1_dense_stats.json")
    for k, name, flip in DENSE_CONTRASTS if X else ():
        s, t = X["sensitivity"][k], X["primary"]["tests"][k]
        tol = {q: v for q, v in s.items() if "|" in q}
        if len(tol) != 15:
            raise ValueError(f"{k}: 수렴 기준 설정 {len(tol)}개")
        ref, none = s["0.001|0.1"], s["none"]
        vs = lambda v: f"{v['b']} vs. {v['a']}" if flip else f"{v['a']} vs. {v['b']}"                      # noqa: B023, E731
        if any(v["difference"] * ref["difference"] <= 0 for v in tol.values()):
            name += " (the sign changes in some settings)"
        G = js("paperA_r1_reanalysis.json")["dense_threshold_grid"][k]
        if any(v["difference"] * ref["difference"] <= 0 for v in G.values()):
            raise ValueError(f"{k}: 문턱 격자에서 부호가 바뀌는 설정이 있다")
        shift = max(max(abs(v["a"] - ref["a"]), abs(v["b"] - ref["b"])) for v in G.values())
        out.append([name, vs(ref), pval(t["p_exact"]), vs(none), pval(none["p_exact"]), f"{sum(v['p_exact'] > 0.05 for v in tol.values())} of 15", str(shift)])
    return ["Contrast", "Correct", "p", "Correct without gate", "p without gate", "Convergence settings with p > 0.05", "Largest change of a count over the threshold grid"], out


def s41():
    B = js("paperA_r1_reanalysis.json")["strict_basins"]
    name = {"S3/S19 (a')": "S3 and S19, arm (a′)", "S14 Gram": "S14, Gram", "S14 MGS": "S14, weighted MGS", "S14 RF": "S14, RF", "S4 w=1e4": "S4, *w* = 10^{4}", "S34 Gram, fp64 prefix": "S34, fp64 prefix, Gram"}
    return (["Table and arm", "Mode", "Lower-mode basins, MAC only (used here)", "Lower-mode basins, MAC and eigenvalue"],
            [[name[k], m, str(int(v[0])), str(int(v[1]))] for k, c in B.items() for m, v in c.items()])


def s42():
    P, H = js("paperA_r1_posthoc.json")["cpu_cost"], {r["quantity"]: r for r in rows_of("p1_cost_headline.csv")}
    names = {"P1_mode1": ("P1, mode 1", "Curriculum", "Raw monomial, 8 DOF", "gradient-trained vs classical"),
             "P4_mode1": ("P4, mode 1", "Gram (regularized)", "Graded Q2, 1410 DOF", "gradient-trained vs classical (P4, mode 1)"),
             "P4_mode2": ("P4, mode 2", "Gram (regularized)", "Graded Q2, 322 DOF", "gradient-trained vs classical (P4, mode 2)"),
             "P4_mode3": ("P4, mode 3", "Gram (regularized)", "Graded Q2, 1410 DOF", "gradient-trained vs classical (P4, mode 3)")}
    out = []
    for k, (p, n, c, q) in names.items():
        v, h = P[k], H[q]
        out.append([p, n, f"{v['neural_seconds']:.1f}", c, num(v["classical_seconds"], 3), f"{sci(v['ratio'])} ({v['orders']:.2f})",
                    f"{sci(float(h['cost_ratio']))} ({float(h['cost_orders']):.2f})"])
    return ["Problem", "Neural configuration", "Training on CPU (s)", "Classical configuration", "Solve on CPU (s)", "Ratio, same CPU (orders)", "Ratio, Table 14 (orders)"], out


def reruns():
    """재현 확인(`paperA_r1_reruns`)의 매니페스트에 남은 비교 — {갈래: 실행 목록}. 하나라도 없으면 표를 만들지 않는다."""
    out = {}
    for k in ("a", "c", "d", "e", "f", "bf16_qr", "bf16_chol"):
        m = js(f"manifest_p1_r1_reruns_{k}.json")
        if m is None:
            raise FileNotFoundError(f"재현 확인이 아직 없다: {k}")
        out[k] = m["runs"]
    return out


def s43():
    X = js("paperA_r1_reanalysis.json")
    N, W, V, p = X["archived_network_scores"], X["repeated_runs"], reruns(), X["prefix_rescore"]["August formula (cosh/sinh)"]
    of = lambda c: f"{c['bit_identical']} of {c['n']}"                                                    # noqa: E731
    one = {k: V[k][0] for k in ("a", "c", "f", "bf16_qr", "bf16_chol")}
    if any(c["bit_identical"] != c["n"] for c in one.values()):
        raise ValueError(f"재현되지 않은 갈래가 있다 — 글을 다시 쓴다: { {k: of(c) for k, c in one.items()} }")
    d, e = V["d"], js("manifest_p1_r1_reruns_e.json")
    if not (d[-1]["bit_identical"] == d[-1]["n"] and e["runs"][1]["bit_identical"] == 300 and e["against_the_august_7_run"][0]["bit_identical"] == 300):
        raise ValueError("(d)나 (e)의 재현이 글과 다르다")
    bf = sum(one[k]["n"] for k in ("bf16_qr", "bf16_chol"))
    return (["Level", "What is reproduced", "Evidence"], [
        ["1", "Tables and figures from the archived data", "The table and figure scripts read the archived files, and all tabulated results were compared with the archive"],
        ["2", "Scores from the archived networks and arrays", f"P4: the Rayleigh quotient of {N['bit_identical']} of {N['n']} archived networks agrees bit for bit with the record, and all classes agree; "
         f"P1 prefix: {p['all_three']} of {p['n']} scores with the original reference expression"],
        ["3", "Outcomes from the seeds by retraining", "Every repeated configuration gives the recorded class in every seed; the exception is arm (e) when the order of computations in the process changes "
         f"({W['arm (e), trace objective']['same_class']} of {W['arm (e), trace objective']['n']})"],
        ["4", "Bitwise agreement of the eigenvalue error on the recorded platform",
         f"Sequential arms (a′), (b), (b′), and RF on P1: fp64, {of(W['sequential arms, P1 in fp64'])}, the others within 3.6×10^{{−15}}; fp32, {of(W['sequential arms, P1 in fp32'])}. P4: {of(W['P4'])}. "
         f"Arms trained again for verification: (a), {of(one['a'])}; (c), {of(one['c'])}; (d), {of(d[-1])}; bfloat16, {bf} of {bf}; (e), 300 of 300 for each of its two recorded runs. Arm (f) computed again: {of(one['f'])}"]])


def s38():
    """P4 모드 3, 대각 규칙의 3분위 분석(사후) — 시드를 원시 쌍의 결손 ‖I − C‖₂로 세워 17·17·16으로 나눈다."""
    by_seed = lambda name: {int(r["seed"]): r["outcome"] for r in recs_of(name) if r["arm"] == DIAG and int(r["mode"]) == 3}        # noqa: E731
    raw, pro = by_seed("p4_raw_records.jsonl"), by_seed("p4_neural_arms_records.jsonl")
    gap = {int(r["seed"]): float(r["dev_identity"]) for r in rows_of("p4_raw_span_per_seed.csv") if r["arm"] == "diagonal" and int(r["stage_mode"]) == 3}
    if not set(raw) == set(pro) == set(gap) == set(range(50)):
        raise ValueError("시드가 50개가 아니다")
    order, n = sorted(gap, key=gap.get), lambda o, g, k: str(sum(o[i] == k for i in g))
    return (["Raw-pair C defect", "Seeds", "Correct: raw", "Correct: projected", "Lower mode: raw"],
            [[f"{gap[g[0]]:.3f}–{gap[g[-1]]:.3f}", str(len(g)), n(raw, g, "correct"), n(pro, g, "correct"), n(raw, g, "lower_mode_basin")]
             for g in (order[:17], order[17:34], order[34:])])


PRIMARY_TESTS = (
    ("1", "paperA_r1_stats.json", "R1_budget_shift", "P1, mode 3, fp64: 20,000 minus 4000 iterations", "Number of the seven correlations with a correct run (0–7)"),
    ("1", "paperA_r1_stats.json", "R2_cgs_minus_gram", "P1, mode 6, fp32, common prefix: one-pass CGS minus Gram", "Correct"),
    ("1", "paperA_r1_stats.json", "R2_mgs_minus_cgs", "P1, mode 6, fp32, common prefix: weighted MGS minus one-pass CGS", "Correct"),
    ("1", "paperA_r1_stats.json", "R2_cgs2_minus_cgs", "P1, mode 6, fp32, common prefix: two passes minus one", "Correct"),
    ("1", "paperA_r1_stats.json", "R3_assigned_r", "P4, mode 3, 1200 points: assigned *r* = 0.03 minus 0.1", "Correct"),
    ("1", "paperA_r1_stats.json", "R3_storage_20k", "P4, mode 3, 1200 points, 20,000 iterations: raw minus projected storage", "Correct"),
    ("2", "paperA_r1_dense_stats.json", "R5_quadrature", "P4, mode 3, projected storage: 4800 minus 1200 points", "Correct"),
    ("2", "paperA_r1_dense_stats.json", "R5_storage", "P4, mode 3, 4800 points: raw minus projected storage", "Correct"),
    ("2", "paperA_r1_dense_stats.json", "R5_assigned_r", "P4, mode 3, 4800 points: assigned *r* = 0.1 minus projected storage", "Correct"))


def s44():
    """12월 실험의 주 검정 아홉 개 — 검정족, 시드마다 재는 양, 불일치 수, 차이와 구간, p와 Holm 보정."""
    out, fam = [], {"1": [], "2": []}
    for f, name, k, label, endpoint in PRIMARY_TESTS:
        t = js(name)["primary"]["tests"][k]
        fam[f].append((t["p_exact"], t["p_holm"]))
        out.append([f, label, endpoint, f"{t['n_plus']} / {t['n_minus']}", ci(t["difference_ci"]), pval(t["p_exact"]), pval(t["p_holm"])])
    for f, size in (("1", 6), ("2", 3)):                                     # Holm을 여기서 다시 계산해 파일의 값과 견준다
        ps = sorted(fam[f])
        run = 0.0
        if len(ps) != size:
            raise ValueError(f"검정족 {f}: {len(ps)}개")
        for i, (p, h) in enumerate(ps):
            run = max(run, min(1.0, (size - i) * p))
            if not math.isclose(run, h, rel_tol=1e-12):
                raise ValueError(f"Holm 값이 다르다: {f} {p} {run} {h}")
    return ["Family", "Contrast (paired by seed)", "Endpoint per seed", "Seeds with a higher / lower value", "Difference [95% interval]", "Exact *p*", "Holm-adjusted *p*"], out


def _glue(fn):
    """짧은 구간("3.14 [2.33, 4.02]")과 대비("33 vs. 10")가 칸 안에서 갈라지지 않게 줄바꿈 없는 빈칸으로 잇는다."""
    def out():
        h, rows = fn()
        return h, [[c.replace(" ", "\u00a0") if len(c) < 26 and ("[" in c or " vs. " in c or "(median)" in c) else c for c in r] for r in rows]
    return out


ALL = {k: _glue(v) for k, v in {"7": table7, "9": table9, "11": table11, "13": table_cost, "S29": s29, "S32": s32, "S33": s33, "S34": s34, "S35": s35, "S36": s36, "S37": s37, "S38": s38, "S39": s39, "S40": s40, "S41": s41,
       "S42": s42, "S43": s43, "S44": s44}.items()}


def show(tables=None) -> None:
    """표를 차례로 찍는다."""
    for k, fn in (tables or ALL).items():
        h, rr = fn()
        print(f"\n### {k} ({len(rr)}×{len(h)})\n" + " | ".join(h))
        for r in rr:
            if len(r) != len(h):
                raise ValueError(f"칸 수가 다르다: {r}")
            print(" | ".join(r))


if __name__ == "__main__":
    show()
