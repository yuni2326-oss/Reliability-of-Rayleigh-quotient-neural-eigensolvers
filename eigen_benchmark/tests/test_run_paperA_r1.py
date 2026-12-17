"""2026년 12월 실험의 드라이버 — 배선, 게이트, 판정 산술(사전규정 2026-12-15-mlst-r1-prespecification.md).

소형(quick) 설정으로 CPU에서 끝까지 돈다. 결과가 아니라 배선·파일·불변식을 본다.
"""
import itertools
import json
import math
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eigen_benchmark.drivers import manifest                     # noqa: E402
from eigen_benchmark.drivers import run_paperA_mlst as ml        # noqa: E402
from eigen_benchmark.drivers import run_paperA_r1 as r1          # noqa: E402
from eigen_benchmark.neural import deflation as df               # noqa: E402
from eigen_benchmark.neural import sequential as sq              # noqa: E402


def _jsonl(d, name):
    return [json.loads(x) for x in open(os.path.join(d, name), encoding="utf-8")]


# ── 판정 산술 ─────────────────────────────────────────────────────────────────────────

def _brute_signflip(d):
    t = abs(sum(d))
    vals = [abs(sum(s * abs(x) for s, x in zip(sg, d))) for sg in itertools.product((1, -1), repeat=len(d))]
    return sum(v >= t for v in vals) / len(vals)


def test_signflip_p_is_exact_and_reduces_to_mcnemar_for_binary_differences():
    from scipy.stats import binomtest
    for d in ([1, 1, 1, 0, -1], [2, -1, 0, 3, 1, 1], [0, 0, 0], [-2, -2, 1, -1, -3, 0, -1]):
        assert r1.signflip_p(d) == pytest.approx(_brute_signflip(d), abs=1e-14)
    d = [1] * 14 + [0] * 36
    assert r1.signflip_p(d) == pytest.approx(binomtest(14, 14, 0.5).pvalue, rel=1e-12)
    d = [1] * 14 + [-1] * 3 + [0] * 33
    assert r1.signflip_p(d) == pytest.approx(binomtest(3, 17, 0.5).pvalue, rel=1e-12)
    with pytest.raises(ValueError):
        r1.signflip_p([0.5, 1.0])                            # 정수 차이만 정확하게 센다


def test_holm_adjusts_in_order_and_stays_monotone():
    a = r1.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert a["x"] == pytest.approx(0.03) and a["z"] == pytest.approx(0.06) and a["y"] == pytest.approx(0.06)
    assert r1.holm({"x": 0.9, "y": 0.8})["y"] == 1.0


def test_transition_interpolates_the_half_success_crossing_in_log_r():
    r = [1e-4, 1e-3, 1e-2]
    assert r1.transition(r, [1.0, 0.75, 0.25]) == pytest.approx(10 ** -2.5, rel=1e-12)
    assert r1.transition(r, [1.0, 0.5, 0.0]) == pytest.approx(1e-3, rel=1e-12)
    assert r1.transition(r, [1.0, 1.0, 0.9]) == math.inf      # 격자 위에서 전이가 일어나지 않았다
    assert r1.transition(r, [0.2, 0.0, 0.0]) == 0.0           # 격자의 가장 작은 r보다 아래다
    # 단조가 아니면 먼저 단조 평활(PAVA) — 0.4, 0.6은 0.5, 0.5로 묶인다
    assert r1.transition(r, [1.0, 0.4, 0.6]) == pytest.approx(1e-3, rel=1e-12)


def test_auc_counts_pairs_and_halves_ties():
    assert r1.auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert r1.auc([1.0, 2.0], [1.0, 2.0]) == 0.5
    assert math.isnan(r1.auc([], [1.0]))


def test_tail_change_is_the_prespecified_convergence_quantity():
    rng = np.random.default_rng(0)
    R = np.abs(1.0 + np.cumsum(rng.normal(0, 4e-4, size=(161, 20)), axis=0))
    hist = [(i * 25, 0.0, R[i]) for i in range(161)]
    ch = r1.tail_change(R)
    np.testing.assert_array_equal(ch <= 1e-3, sq._converged(hist))
    np.testing.assert_array_equal(r1.tail_change(R, tail=0.2) <= 5e-4, sq._converged(hist, tol=5e-4, tail=0.2))
    assert 0 < (ch <= 1e-3).sum() < 20


def test_reclassify_changes_only_what_the_convergence_gate_decides():
    ok = {"mac": 0.95, "matched_mode": 3, "e_lam": 0.01, "mode": 3}
    low = {"mac": 0.95, "matched_mode": 1, "e_lam": 0.40, "mode": 3}
    off = {"mac": 0.95, "matched_mode": 3, "e_lam": 0.08, "mode": 3}
    mix = {"mac": 0.60, "matched_mode": 1, "e_lam": 0.40, "mode": 3}
    up = {"mac": 0.95, "matched_mode": 4, "e_lam": 0.01, "mode": 3}
    assert [r1.reclassify(x, True) for x in (ok, low, off, mix, up)] == [
        "correct", "lower_mode_basin", "spurious", "spurious", "spurious"]
    assert {r1.reclassify(x, False) for x in (ok, low, off, mix, up)} == {"non_converged"}


# ── 저장 스팬 점유율과 증폭 — 두 저장 모드의 대각 규칙에서 성립하는 항등식 ─────────────────────────

def test_stored_span_fraction_is_set_by_the_product_of_correlation_and_amplification():
    """f = (rA)²/(1 + (rA)²), A = ‖Pφ‖/‖φ − Pφ‖ — 실패(f ≥ 1/2)는 원시 출력의 증폭이 1/r를 넘는 것과 같은 말이다."""
    torch.manual_seed(1)
    n, w = 200, torch.rand(200, dtype=torch.float64) + 0.5
    Q, _, _ = df.w_orthonormalize(torch.randn(2, n, dtype=torch.float64), torch.randn(2, n, dtype=torch.float64), w)
    sw = torch.sqrt(w)
    for r in (1e-4, 1e-2, 0.3, 0.95):
        V = sq.mix_basis(Q, r / math.sqrt(1 - r * r))
        for scale in (0.1, 30.0, 4000.0):
            phi = torch.randn(n, dtype=torch.float64)
            phi = phi + scale * Q[0] - 0.5 * scale * Q[1]
            B = r1.span_basis((V * sw)[:, None])                 # (시드 1, 좌표, k)
            A, _ = r1.occupancy(B, (phi * sw)[None])
            _, f = r1.occupancy(B, ((phi - df.project_diagonal(phi, V, w) @ V) * sw)[None])
            x2 = (r * float(A[0])) ** 2
            assert float(f[0]) == pytest.approx(x2 / (1 + x2), rel=1e-8)


# ── E-R1: 작은 상관 × 예산 ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def p1_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("r1p1"))
    ml.p1_rf(outdir=d, quick=True, device="cpu")
    return d


def test_small_r_grid_scores_every_cell_and_records_the_amplification(p1_dir):
    out = r1.p1_small_r(outdir=p1_dir, quick=True, device="cpu")
    recs = _jsonl(p1_dir, "p1_r1_small_r_records.jsonl")
    cells = {(int(r["budget"]), float(r["alpha"])) for r in recs}
    assert cells == {(8, 0.0), (8, 0.01), (12, 0.0), (12, 0.01), (8, 0.05)}       # 격자 2 × 2와 보호 칸 하나
    assert len(recs) == 2 * len(cells) and {int(r["mode"]) for r in recs} == {3}
    for r in recs:
        x2 = (float(r["r"]) * float(r["amp_raw"])) ** 2
        assert float(r["frac_span"]) == pytest.approx(x2 / (1 + x2), rel=1e-6, abs=1e-20)
        assert int(r["iters"]) == int(r["budget"])
    z = np.load(os.path.join(p1_dir, "p1_r1_small_r_traj.npz"))
    last = {(int(r["budget"]), float(r["alpha"]), int(r["seed"])): r for r in recs}
    for b, a in cells:
        key = f"B{b}_a{a:g}"
        assert z[f"it_{key}"][-1] == b and z[f"amp_{key}"].shape == (len(z[f"it_{key}"]), 2)
        for s in (0, 1):                                      # 마지막 스냅숏 = 채점한 끝 상태(float32로 남긴다)
            assert z[f"amp_{key}"][-1, s] == pytest.approx(float(last[(b, a, s)]["amp_raw"]), rel=1e-6)
            assert z[f"frac_{key}"][-1, s] == pytest.approx(float(last[(b, a, s)]["frac_span"]), rel=1e-5, abs=1e-12)
    assert out["gate"]["checked"] is False
    man = json.load(open(os.path.join(p1_dir, "manifest_p1_r1_small_r.json"), encoding="utf-8"))
    assert man["prespecification"] == r1.PRESPEC and "launch" in man


def test_small_r_repeats_the_committed_basis_cell_bit_for_bit(tmp_path):
    """게이트의 근거 — 같은 접두부·같은 α·같은 예산이면 `p1_basis`의 모드 3과 같은 계산이다."""
    d = str(tmp_path)
    ml.p1_rf(outdir=d, quick=True, device="cpu")
    ml.p1_basis(outdir=d, quick=True, device="cpu")           # α = 0.01·0.05, 12회
    r1.p1_small_r(outdir=d, quick=True, device="cpu")
    old = {(float(r["alpha"]), int(r["seed"])): r["e_lam"] for r in _jsonl(d, "p1_basis_invariance_records.jsonl")}
    new = {(float(r["alpha"]), int(r["seed"])): r["e_lam"] for r in _jsonl(d, "p1_r1_small_r_records.jsonl")
           if int(r["budget"]) == 12}
    for s in (0, 1):
        assert new[(0.01, s)] == old[(0.01, s)]


def test_gate_compares_eigenvalue_errors_and_outcomes_bit_for_bit():
    old = [{"mode": 3, "seed": s, "e_lam": 0.1 + s, "outcome": "correct"} for s in range(3)]
    new = [dict(r) for r in old]
    assert r1.gate(new, old) == {"checked": True, "n": 3, "bit_identical": 3, "pass": True}
    new[1]["e_lam"] = float(np.nextafter(1.1, 2.0))
    assert r1.gate(new, old)["bit_identical"] == 2 and r1.gate(new, old)["pass"] is False
    assert r1.gate(new[:2], old)["pass"] is False             # 빠진 시드가 있으면 통과가 아니다
    assert r1.gate(new, [])["checked"] is False


# ── 수렴 허용오차 민감도의 입력 — 주 대비 셀의 이력 ──────────────────────────────────────────────

def test_p1_history_reruns_the_frozen_arms_and_keeps_the_rayleigh_histories(p1_dir):
    out = r1.p1_history(outdir=p1_dir, quick=True, device="cpu")
    z = np.load(os.path.join(p1_dir, "p1_r1_history_mode3.npz"))
    recs = _jsonl(p1_dir, "p1_r1_history_records.jsonl")
    assert {r["arm"] for r in recs} == set(ml.FROZEN.values()) and {int(r["mode"]) for r in recs} == {3}
    for a in ml.FROZEN.values():
        assert z[f"R_{a}"].shape == (len(z[f"it_{a}"]), 2) and z[f"it_{a}"][-1] == 12
    # quick 접두부 실행의 모드 3과 같은 계산이다 — 게이트가 비트 단위로 확인한다
    old = [r for r in _jsonl(p1_dir, "p1_rf_records.jsonl") if int(r["mode"]) == 3]
    assert r1.gate(recs, old, key=("arm", "mode", "seed")) == {"checked": True, "n": 6, "bit_identical": 6, "pass": True}
    assert out["gate"]["pass"] is True


# ── E-R2: 같은 검증 접두부의 fp32 세 실현과 2회 직교화 ────────────────────────────────────────────

def test_fp32_prefix_gives_every_arm_the_same_raw_set(tmp_path):
    d = str(tmp_path)
    out = r1.fp32_prefix(outdir=d, quick=True, device="cpu")
    recs = _jsonl(d, "p1_r1_fp32_prefix_records.jsonl")
    target = out["target"]
    assert {r["arm"] for r in recs} == {"prefix_mgs", "gram", "cgs", "cgs2", "mgs"}
    assert {int(r["mode"]) for r in recs if r["arm"] != "prefix_mgs"} == {target}
    assert {int(r["mode"]) for r in recs if r["arm"] == "prefix_mgs"} == set(range(1, target + 1))
    z = np.load(os.path.join(d, "p1_r1_fp32_prefix.npz"))
    assert z["raw_phi"].shape == (target - 1, 2, 256) and z["raw_phi"].dtype == np.float32
    diag = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix_diag.csv"))
    by = {(r["arm"], int(r["seed"])): r for r in diag}
    assert set(by) == {(a, s) for a in ("gram", "cgs", "cgs2", "mgs") for s in (0, 1)}
    for s in (0, 1):
        assert by[("gram", s)]["dev_identity"] == by[("mgs", s)]["dev_identity"]      # 둘 다 원시 집합을 받는다
        assert by[("cgs2", s)]["dev_identity"] < 1e-6
        assert by[("cgs", s)]["dev_identity"] <= by[("gram", s)]["dev_identity"]
        assert 0.0 <= by[("cgs", s)]["frac_span"] <= 1.0
    h = np.load(os.path.join(d, "p1_r1_fp32_prefix_hist.npz"))
    assert {k[2:] for k in h.files if k.startswith("R_")} == {"prefix_mgs", "gram", "cgs", "cgs2", "mgs"}
    ver = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix_fp64_check.csv"))
    assert {int(r["mode"]) for r in ver} == set(range(1, target)) and "e_lam_fp64" in ver[0]


def test_fp32_rf_rerun_keeps_per_seed_diagnostics_for_one_and_two_passes(tmp_path):
    d = str(tmp_path)
    ml.p1_rf_fp32(outdir=d, quick=True, device="cpu")
    out = r1.fp32_rf(outdir=d, quick=True, device="cpu")
    recs = _jsonl(d, "p1_r1_fp32_rf_records.jsonl")
    assert {r["arm"] for r in recs} == {"rf_fp32", "rf2_fp32"}
    assert {int(r["mode"]) for r in recs if r["arm"] == "rf_fp32"} == {1, 2, 3, 4}
    assert {int(r["mode"]) for r in recs if r["arm"] == "rf2_fp32"} == {3, 4}
    assert out["gate"] == {"checked": True, "n": 8, "bit_identical": 8, "pass": True}
    diag = manifest.read_csv(os.path.join(d, "p1_r1_fp32_rf_diag.csv"))
    assert {(r["arm"], int(r["stage_mode"]), int(r["seed"])) for r in diag} == {
        (a, m, s) for a in ("rf_fp32", "rf2_fp32") for m in (3, 4) for s in (0, 1)}
    for r in diag:
        for k in ("dev_identity", "kappa_gram_times_eps", "mgs_defect", "max_offdiag"):
            assert np.isfinite(float(r[k]))


def test_fp32_gram_history_is_gated_against_the_committed_arm(tmp_path):
    from eigen_benchmark.drivers import run_p1_qr as qr
    d = str(tmp_path)
    qr.run_precision_stress(outdir=d, quick=True, device="cpu", arms=[qr.ARM_EXACT])   # 커밋된 경로(소형)
    out = r1.fp32_gram_history(outdir=d, quick=True, device="cpu")
    assert out["gate"]["checked"] and out["gate"]["pass"]
    h = np.load(os.path.join(d, "p1_r1_fp32_gram_hist.npz"))
    assert h["R"].shape[1] == 4 and h["it"][-1] == 20


# ── E-R3: P4 — 정해 준 상관, 5배 예산, 이어 돌리기 ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def p4_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("r1p4"))
    ml.p4_raw(outdir=d, quick=True, device="cpu")
    ml.p4_projected_rerun(outdir=d, quick=True, device="cpu")
    r1.p4_cells(outdir=d, quick=True, device="cpu")
    return d


def test_p4_cells_start_from_the_archived_networks_and_reproduce_the_committed_stage(p4_dir):
    from eigen_benchmark.neural.p4_neural import ARM_NAME
    raw = {(r["arm"], int(r["seed"])): float(r["Lam"]) for r in _jsonl(p4_dir, "p4_raw_records.jsonl")
           if int(r["mode"]) == 3}
    pro = {(r["arm"], int(r["seed"])): float(r["Lam"]) for r in _jsonl(p4_dir, "p4_projected_rerun_records.jsonl")
           if int(r["mode"]) == 3}
    for cell, old, arm in (("raw_diag_cont", raw, "diagonal"), ("raw_exact_4k", raw, "exact"),
                           ("proj_diag_4k", pro, "diagonal")):
        recs = [r for r in _jsonl(p4_dir, f"p4_r1_{cell}_records.jsonl") if int(r["iters"]) == 6]
        assert len(recs) == 2 and {int(r["mode"]) for r in recs} == {3}
        for r in recs:
            assert float(r["Lam"]) == old[(ARM_NAME[arm], int(r["seed"]))]          # 비트 단위
        man = json.load(open(os.path.join(p4_dir, f"manifest_p4_r1_{cell}.json"), encoding="utf-8"))
        assert man["reproduction_gate"]["pass"] is True


def test_p4_continuation_is_scored_at_both_ends(p4_dir):
    recs = _jsonl(p4_dir, "p4_r1_raw_diag_cont_records.jsonl")
    assert sorted({int(r["iters"]) for r in recs}) == [6, 12] and len(recs) == 4
    z = np.load(os.path.join(p4_dir, "p4_r1_raw_diag_cont_traj.npz"))
    assert z["it"][-1] == 12 and 6 in z["it"] and z["R"].shape == z["amp"].shape == z["frac"].shape
    for r in recs:
        i = list(z["it"]).index(int(r["iters"]))
        assert z["frac"][i, int(r["seed"])] == pytest.approx(float(r["frac_span"]), rel=1e-5, abs=1e-12)


def test_p4_assigned_correlation_changes_the_basis_and_not_the_span(p4_dir):
    recs = _jsonl(p4_dir, "p4_r1_basis_0.1_records.jsonl")
    r = 0.1 / math.sqrt(1 + 0.01)
    for x in recs:
        assert float(x["r"]) == pytest.approx(r, rel=1e-9) and float(x["alpha"]) == 0.1
        x2 = (float(x["r"]) * float(x["amp_raw"])) ** 2
        assert float(x["frac_span"]) == pytest.approx(x2 / (1 + x2), rel=1e-6)
    # 자연 쌍의 셀은 시드마다 잰 상관을 싣는다 — 원시 저장 실행의 진단과 같은 양이다
    sp = {int(r_["seed"]): float(r_["max_offdiag"]) for r_ in
          manifest.read_csv(os.path.join(p4_dir, "p4_raw_span_per_seed.csv"))
          if r_["arm"] == "diagonal" and int(r_["stage_mode"]) == 3}
    for x in _jsonl(p4_dir, "p4_r1_raw_diag_cont_records.jsonl"):
        assert float(x["r"]) == pytest.approx(sp[int(x["seed"])], rel=1e-9)


def test_p4_relevel_uses_the_cells_own_stored_basis(p4_dir):
    out = r1.p4_relevel(outdir=p4_dir, quick=True, device="cpu")
    rows = {(r["cell"], int(r["seed"]), int(r["level"])): float(r["Lam"]) for r in out["rows"]}
    assert {k[2] for k in rows} == {0, 2}
    for cell in ("raw_diag_cont", "proj_diag_4k", "raw_exact_4k", "basis_0.1"):
        recs = _jsonl(p4_dir, f"p4_r1_{cell}_records.jsonl")
        last = max(int(r["iters"]) for r in recs)
        for r in recs:
            if int(r["iters"]) == last:                       # 등급 0겹 = 훈련 구적 → 기록한 Λ가 나온다
                assert rows[(cell, int(r["seed"]), 0)] == pytest.approx(float(r["Lam"]), rel=1e-9)


# ── E-R4: 같은 CPU에서 잰 시간 ────────────────────────────────────────────────────────────────

def test_cpu_times_measure_training_classical_solves_and_acceptance_checks(tmp_path):
    out = r1.cpu_times(outdir=str(tmp_path), quick=True)
    rows = manifest.read_csv(os.path.join(str(tmp_path), "r1_cpu_times.csv"))
    items = {(r["problem"], r["item"]) for r in rows}
    assert {("P1", "neural_stage"), ("P4", "neural_stage"), ("P1", "classical"), ("P4", "classical")} <= items
    assert {("P1", x) for x in ("check_field", "check_defect", "check_score", "check_second_rule")} <= items
    for r in rows:
        assert 0 < float(r["seconds_min"]) <= float(r["seconds_median"]) <= float(r["seconds_max"])
        assert int(r["threads"]) == 1
    assert out["threads"] == 1


# ── 판정 파일 ───────────────────────────────────────────────────────────────────────────

def test_stats_read_whatever_has_been_run(p1_dir, p4_dir, tmp_path):
    r1.p1_small_r(outdir=p1_dir, quick=True, device="cpu")
    a = r1.stats_from(p1_dir, B=200)
    assert set(a["small_r"]["counts"]) == {"8", "12"} and a["fp32_prefix"] is None and a["p4"] is None
    assert a["small_r"]["identity_max_abs"] < 1e-6
    b = r1.stats_from(p4_dir, B=200)
    assert b["small_r"] is None and set(b["p4"]["cells"]) >= {"raw_diag_cont", "proj_diag_4k", "basis_0.1"}
    r1.fp32_prefix(outdir=str(tmp_path), quick=True, device="cpu")
    c = r1.stats_from(str(tmp_path), B=200)
    assert set(c["fp32_prefix"]["correct"]) == {"gram", "cgs", "cgs2", "mgs"}
    r1.stats(outdir=str(tmp_path), B=200)
    js = json.load(open(os.path.join(str(tmp_path), "paperA_r1_stats.json"), encoding="utf-8"))
    assert js["prespecification"] == r1.PRESPEC and js["primary"]["family_size"] == 6
    assert set(js["primary"]["tests"]) <= set(r1.PRIMARY)


def test_tolerance_sensitivity_returns_the_committed_outcomes_at_the_prespecified_setting(p4_dir):
    s = r1.tolerance_from(p4_dir)
    recs = [r for r in _jsonl(p4_dir, "p4_r1_proj_diag_4k_records.jsonl")]
    n_ok = sum(r["outcome"] == "correct" for r in recs)
    cell = s["cells"]["p4_proj_diag_4k"]
    assert cell["0.001|0.1"]["correct"] == n_ok
    assert set(cell) == {f"{t:g}|{q:g}" for t in r1.TOLS for q in r1.TAILS} | {"none"}
    assert "p4_storage" in s["contrasts"]


# ── 보완 1(사전규정 2026-12-15-mlst-r1-prespecification-addendum.md): 정확 규칙 대조, fp64 접두부, 정밀 구적 MAC ──

def test_exact_rule_control_uses_the_same_mixed_basis_and_matches_the_committed_control(tmp_path):
    d = str(tmp_path)
    ml.p1_rf(outdir=d, quick=True, device="cpu")
    ml.p1_basis_exact(outdir=d, quick=True, device="cpu")            # α = 0.01, 12회, 정확 사영(커밋된 경로)
    r1.p1_small_r(outdir=d, quick=True, device="cpu")
    out = r1.p1_small_r_exact(outdir=d, quick=True, device="cpu")
    recs = _jsonl(d, "p1_r1_small_r_exact_records.jsonl")
    assert {(int(r["budget"]), float(r["alpha"])) for r in recs} == {(8, 0.001), (8, 0.01), (12, 0.001), (12, 0.01)}
    old = {int(r["seed"]): r["e_lam"] for r in _jsonl(d, "p1_basis_exact_records.jsonl")}
    for r in recs:
        assert float(r["frac_span"]) < 1e-12                          # 정확 규칙은 저장 스팬을 지운다
        if int(r["budget"]) == 12 and float(r["alpha"]) == 0.01:
            assert r["e_lam"] == old[int(r["seed"])]
    assert out["gate"]["checked"] is False                           # quick에는 4,000회 칸이 없다
    assert len(_jsonl(d, "p1_r1_small_r_records.jsonl")) == 10        # 대각 규칙의 산출물은 건드리지 않는다


def test_float64_prefix_feeds_raw_and_orthonormal_sets_to_the_float32_realizations(tmp_path):
    d = str(tmp_path)
    ml.p1_rf(outdir=d, quick=True, device="cpu")                      # 커밋된 b_frozen 경로(모드 3–4, 12회)
    out = r1.fp32_prefix64(outdir=d, quick=True, device="cpu")
    assert out["target"] == 4 and out["gate"] == {"checked": True, "n": 2, "bit_identical": 2, "pass": True}
    recs = _jsonl(d, "p1_r1_fp32_prefix64_records.jsonl")
    arms = {"A_gram", "A_cgs", "A_cgs2", "A_mgs", "B_gram", "B_diag", "B_mgs"}
    assert {r["arm"] for r in recs} == arms and {int(r["mode"]) for r in recs} == {4}
    by = {(r["arm"], int(r["seed"])): r for r in manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix64_diag.csv"))}
    for s in (0, 1):
        assert by[("A_gram", s)]["dev_identity"] == by[("A_mgs", s)]["dev_identity"]
        for a in ("B_gram", "B_diag", "B_mgs"):
            assert by[(a, s)]["dev_identity"] < 1e-6 and by[(a, s)]["kappa_gram"] < 1.001
    z = np.load(os.path.join(d, "p1_r1_fp32_prefix64.npz"))
    assert z["raw_phi"].shape == (3, 2, 256) and z["raw_phi"].dtype == np.float64
    assert z["cand_A_cgs"].shape == (2, 2, 256) and z["cand_A_cgs"].dtype == np.float32      # (φ·φ″, 시드, 절점)
    fx = manifest.read_csv(os.path.join(d, "p1_r1_fp32_prefix64_fixed.csv"))
    assert {(r["candidate"], int(r["seed"])) for r in fx} == {(a, s) for a in ("A_gram", "A_cgs", "A_cgs2", "A_mgs") for s in (0, 1)}
    for r in fx:
        for k in ("gram", "cgs", "mgs"):
            assert float(r[f"err_input_{k}"]) == pytest.approx(float(r["tau"]) * float(r[f"err_rem_{k}"]), rel=1e-9)


def test_refined_mac_reproduces_the_training_scores_at_level_zero(p4_dir):
    out = r1.p4_refined_mac(outdir=p4_dir, quick=True, device="cpu")
    rows = out["rows"]
    assert {r["level"] for r in rows} == {0, 2}
    from eigen_benchmark.neural.p4_neural import ARM_NAME
    for src, f in (("raw", "p4_raw_records.jsonl"), ("projected", "p4_projected_rerun_records.jsonl")):
        old = {(r["arm"], int(r["mode"]), int(r["seed"])): r for r in _jsonl(p4_dir, f)}
        mine = [r for r in rows if r["source"] == src and r["level"] == 0]
        assert len(mine) == len(old) == 18
        for r in mine:
            o = old[(ARM_NAME[r["rule"]], r["mode"], r["seed"])]
            assert r["mac"] == pytest.approx(o["mac"], rel=1e-8) and r["matched_mode"] == o["matched_mode"]
            assert r["e_lam"] == pytest.approx(o["e_lam"], rel=1e-8) and r["outcome"] == o["outcome"]
    assert {r["source"] for r in rows} >= {"raw_diag_cont", "basis_0.1"}


def test_fixed_input_audit_keeps_the_paired_contrast_under_either_normalization(tmp_path):
    d = str(tmp_path)
    ml.p1_fp32_fixed_span(outdir=d, quick=True, device="cpu")
    out = r1.fixed_input_audit(outdir=d, B=200)
    for m, st in out["by_stage"].items():
        for k in ("gram_minus_cgs", "cgs_minus_mgs"):
            assert st["log10_rem"][k] == pytest.approx(st["log10_input"][k], abs=1e-9)        # 분모는 상쇄된다
        assert 0 < st["tau_median"] <= 1.0 + 1e-12
    rows = manifest.read_csv(os.path.join(d, "p1_r1_fixed_input_audit.csv"))
    old = {(int(r["stage_mode"]), int(r["seed"])): r for r in manifest.read_csv(os.path.join(d, "p1_fp32_fixed_span.csv"))}
    for r in rows:
        assert float(r["err_rem_gram"]) == pytest.approx(float(old[(int(r["stage_mode"]), int(r["seed"]))]["err_gram"]), rel=1e-9)


def test_fixed_input_audit_uses_the_median_of_the_manuscript_table(tmp_path):
    """시드가 짝수면 가운데 두 값의 평균이다(표 S21과 같은 정의). 실패한 그람 풀이의 무한대는 큰 값으로 센다."""
    assert r1._median([1.0, 3.0]) == 2.0 and r1._median([1.0, 2.0, math.inf]) == 2.0
    assert r1._median([1.0, math.inf]) == math.inf and r1._median([math.inf, math.inf, 1.0]) == math.inf
    d = str(tmp_path)
    ml.p1_fp32_fixed_span(outdir=d, quick=True, device="cpu")
    out = r1.fixed_input_audit(outdir=d, B=200)
    for m, st in out["by_stage"].items():
        for n in ("rem", "input"):
            for q in ml.ROUTES:
                v = [r[f"err_{n}_{q}"] for r in out["rows"] if r["stage_mode"] == m]
                assert st[f"{n}_median"][q] == pytest.approx(float(np.median(v)), rel=1e-12)


def test_gate_grid_moves_every_threshold_and_returns_the_committed_cell(p4_dir):
    g = r1.gate_grid_from(p4_dir)
    c = g["p4_storage"]
    assert len(c) == len(r1.GRID_ELAM) * len(r1.GRID_MAC) * 2
    s = r1.tolerance_from(p4_dir)["contrasts"]["p4_storage"]
    assert c["0.05|0.9|gate"]["difference"] == s["0.001|0.1"]["difference"]
    assert c["0.05|0.9|none"]["difference"] == s["none"]["difference"]
    ok = {"mac": 0.95, "matched_mode": 3, "e_lam": 0.04, "mode": 3}
    assert r1.reclassify(ok, True, elam_max=0.02) == "spurious" and r1.reclassify(ok, True, mac_min=0.99) == "spurious"


def test_curriculum_times_use_the_arm_of_the_cost_table(tmp_path):
    r1.cpu_times_curriculum(outdir=str(tmp_path), quick=True)
    rows = manifest.read_csv(os.path.join(str(tmp_path), "r1_cpu_times_curriculum.csv"))
    assert [int(r["mode"]) for r in rows] == [1, 2, 3] and {r["item"] for r in rows} == {"neural_stage"}
    assert {r["solver"] for r in rows} == {"c_curriculum"}


def test_addendum_summaries_pair_the_controls_with_the_main_cells(tmp_path, p4_dir):
    d = str(tmp_path)
    ml.p1_rf(outdir=d, quick=True, device="cpu")
    r1.p1_small_r(outdir=d, quick=True, device="cpu")
    r1.p1_small_r_exact(outdir=d, quick=True, device="cpu")
    r1.fp32_prefix64(outdir=d, quick=True, device="cpu")
    a = r1.stats_from(d, B=200)["addendum"]
    ex = a["exact_control"]
    assert set(ex["correct"]) == {"8|0.001", "8|0.01", "12|0.001", "12|0.01"}
    assert set(ex["exact_minus_diagonal"]) == {"8|0.01", "12|0.01"}          # 대각 규칙 쪽에 있는 칸만 짝짓는다
    p = a["prefix64"]
    assert set(p["correct_all"]) == {"A_gram", "A_cgs", "A_cgs2", "A_mgs", "B_gram", "B_diag", "B_mgs"}
    assert p["n_verified"] == 0 and p["verified_seeds"] == []                # 12회로는 모드 3이 검증되지 않는다
    assert {"A_cgs_minus_A_gram", "A_mgs_minus_A_cgs", "A_cgs2_minus_A_cgs", "B_mgs_minus_B_gram"} <= set(p["contrasts"])
    assert a["refined_mac"] is None
    r1.p4_refined_mac(outdir=p4_dir, quick=True, device="cpu")
    m = r1.stats_from(p4_dir, B=200)["addendum"]["refined_mac"]
    assert m["level"] == 2 and set(m["correct"]["raw"]["diagonal"]) == {1, 2, 3}
    assert m["correct"]["raw"]["diagonal"][3] == [0, 0] and "diagonal" in m["raw_minus_projected_mode3"]


# ── 사후 분석(자료를 본 뒤 쓴 코드 — 판정 파일과 따로 둔다) ──────────────────────────────────────────

def test_failure_kind_separates_underintegrated_fields_from_fields_in_the_stored_span():
    k = r1.failure_kind
    assert k("correct", 10.0, 90.0, 0.0) == "correct"                        # 분류는 훈련 구적의 것을 그대로 둔다
    assert k("spurious", 8.5, 90.0, 0.0) == "under_integrated"               # 정밀 구적의 R이 훈련 구적의 R보다 크다
    assert k("non_converged", 4.0, 60.0, 1.0) == "under_integrated"          # 저장 공간 안이어도 적분 부족이 먼저다
    assert k("non_converged", 5.36, 5.37, 1.0) == "in_span"
    assert k("lower_mode_basin", 5.2, 5.2, 0.5) == "in_span"
    assert k("non_converged", 9.57, 9.57, 0.35) == "other"
    assert k("non_converged", 1.0, 1.05, 0.0) == "other" and k("non_converged", 1.0, 1.0501, 0.0) == "under_integrated"


def _p4_rec(seed, outcome, Lam, f, r, it=4000, mode=3, mac=0.99, tail=1e-4, **kw):
    return {"mode": 3, "seed": seed, "outcome": outcome, "Lam": Lam, "Lam_ref": 10.0, "e_lam": abs(Lam - 10.0) / 10.0,
            "mac": mac, "matched_mode": mode, "frac_span": f, "r": r, "iters": it, "tail_0.1": tail,
            "arm": "p4_neural_2d[diagonal projection]", **kw}


def test_p4_posthoc_splits_failures_and_follows_the_lost_seeds(tmp_path):
    d = str(tmp_path)
    proj = [_p4_rec(s, "correct", 10.0, 0.0, 0.0) for s in range(4)] + [_p4_rec(4, "spurious", 8.5, 0.0, 0.0, mac=0.4)]
    a = [_p4_rec(0, "correct", 10.0, 0.001, 0.01), _p4_rec(1, "correct", 10.0, 0.004, 0.04),
         _p4_rec(2, "non_converged", 5.4, 0.999, 0.06, mode=1, tail=1e-2),
         _p4_rec(3, "lower_mode_basin", 5.2, 1.0, 0.12, mode=1), _p4_rec(4, "spurious", 8.5, 0.0, 0.03, mac=0.4)]
    b = [_p4_rec(0, "correct", 10.0, 0.001, 0.01, it=20000),
         _p4_rec(1, "non_converged", 5.3, 0.99, 0.04, it=20000, mode=1, tail=1e-2),
         _p4_rec(2, "non_converged", 5.1, 0.998, 0.06, it=20000, mode=1, mac=0.997, tail=3e-3),
         _p4_rec(3, "non_converged", 0.1, 0.02, 0.12, it=20000, mode=6, mac=0.02, tail=1.0),
         _p4_rec(4, "non_converged", 0.2, 0.0, 0.03, it=20000, mode=6, mac=0.02, tail=1.0)]
    manifest.write_jsonl(os.path.join(d, "p4_r1_proj_diag_4k_records.jsonl"), proj)
    manifest.write_jsonl(os.path.join(d, "p4_r1_raw_diag_cont_records.jsonl"), a + b)
    manifest.write_jsonl(os.path.join(d, "p4_raw_records.jsonl"), [dict(x, mode=1, Lam_ref=5.0) for x in a])
    fine = {("proj_diag_4k", 4): 90.0, ("raw_diag_cont", 3): 500.0, ("raw_diag_cont", 4): 700.0}
    manifest.write_csv(os.path.join(d, "p4_r1_relevel.csv"), [
        {"cell": c, "seed": s, "level": L, "n_pts": 1, "Lam": fine.get((c, s), x["Lam"]) if L == 8 else x["Lam"]}
        for c, rr in (("proj_diag_4k", proj), ("raw_diag_cont", b)) for s, x in enumerate(rr) for L in (0, 8)])
    manifest.write_csv(os.path.join(d, "p4_adf_neural.csv"), [
        {"arm": "diagonal", "mode": 3, "seed": s, "level": L, "n_pts": 1, "Lam": 90.0 if (s == 4 and L == 8) else x["Lam"],
         "outcome": x["outcome"]} for s, x in enumerate(a) for L in (0, 8)])
    for f, big in (("p4_quadrature_check_records.jsonl", 9.0), ("p4_quadrature_check60_records.jsonl", 8.0)):      # 균일 구적 두 가지
        manifest.write_jsonl(os.path.join(d, f), [{"arm": "p4_neural_2d[diagonal projection]", "mode": m, "seed": s,
                                                   "quad_drift": big if s == 4 else 0.08 if s == 3 else 1e-4 * s} for m in (1, 3) for s in range(5)])
    p = r1.p4_posthoc_from(d)
    assert p["reference_seeds"] == [0, 1, 2, 3]                              # 사영 저장 4,000회에서 정답인 시드
    # 다른 종류의 구적으로 가른 시드 — 문턱을 넘은 시드, 기준 밖 시드의 최소 변화, 기준 시드의 큰 변화 두 개
    u = p["uniform_rules"]["40"]["p4_neural_2d[diagonal projection]"]
    assert u["seeds"] == [3, 4] and u["min_rest"] == 9.0 and u["top2_reference"] == pytest.approx([0.08, 2e-4])
    assert p["uniform_rules"]["60"]["p4_neural_2d[diagonal projection]"]["min_rest"] == 8.0
    assert p["kinds"]["proj_diag_4k"]["all"] == {"correct": 4, "under_integrated": 1, "in_span": 0, "other": 0}
    assert p["kinds"]["raw_diag_4k"]["reference"] == {"correct": 2, "under_integrated": 0, "in_span": 2, "other": 0}
    assert p["kinds"]["raw_diag_4k"]["rest"] == {"correct": 0, "under_integrated": 1, "in_span": 0, "other": 0}
    assert p["kinds"]["raw_diag_cont"]["reference"] == {"correct": 1, "under_integrated": 1, "in_span": 2, "other": 0}
    assert p["classes_reference"]["raw_diag_4k"]["lower_mode_basin"] == 1
    # 이어 돌린 시드 — 4,000회에 비수렴으로 잃은 시드의 끝 장이 모드 1인지(고유값은 모드 1 참조와 비교한다)
    c = p["continued_non_converged"]
    assert [x["seed"] for x in c] == [2] and c[0]["matched_mode"] == 1 and c[0]["e_lam_mode1"] == pytest.approx(0.02)
    assert c[0]["meets_mode1_criteria"] is True
    # r의 경계 — 적분 부족이 아닌 기준 시드에서 저장 공간 안(f ≥ 1/2)과 밖
    assert p["boundary"]["raw_diag_4k"] == {"n_in": 2, "n_out": 2, "max_r_out": 0.04, "min_r_in": 0.06, "auc": 1.0}
    assert p["boundary"]["raw_diag_cont"]["max_r_out"] == 0.01 and p["boundary"]["raw_diag_cont"]["min_r_in"] == 0.04
    # 정밀 구적의 R이 훈련 구적의 몇 배인가 — 실패 갈래별 범위
    assert p["refined_ratio"]["proj_diag_4k"]["failed"] == pytest.approx([90.0 / 8.5, 90.0 / 8.5])


def test_small_r_posthoc_locates_the_transition_without_the_convergence_gate(tmp_path):
    d = str(tmp_path)
    ok = {"matched_mode": 3, "mac": 0.99, "e_lam": 0.001}
    lost = {"matched_mode": 1, "mac": 0.99, "e_lam": 0.9}
    recs = []
    for B, n_in in ((4000, {1e-3: 0, 1e-2: 4}), (20000, {1e-3: 2, 1e-2: 4})):
        for a, k in n_in.items():
            for s in range(4):
                bad = s < k
                gate = not bad and B == 20000 and a == 1e-3 and s == 3       # 정확하지만 수렴 문에 걸린 실행 하나
                recs.append({"mode": 3, "seed": s, "alpha": a, "r": a, "budget": B, "frac_span": 0.9 if bad else 0.01,
                             "outcome": "lower_mode_basin" if bad else "non_converged" if gate else "correct",
                             **(lost if bad else ok)})
    manifest.write_jsonl(os.path.join(d, "p1_r1_small_r_records.jsonl"), recs)
    s = r1.small_r_posthoc_from(d, B=200)
    assert s["counts"]["20000"]["0.001"] == {"correct": 1, "accurate": 2, "outside": 2}
    assert s["counts"]["4000"]["0.01"] == {"correct": 0, "accurate": 0, "outside": 0}
    assert s["transition"]["accurate"]["20000"]["r50"] == pytest.approx(1e-3)
    assert s["transition"]["correct"]["20000"]["r50"] == 0.0 and s["transition"]["accurate"]["4000"]["r50"] > 1e-3
    assert s["contrasts"]["accurate"]["20000-4000"]["n_minus"] == 2 and s["contrasts"]["correct"]["20000-4000"]["n_minus"] == 3


def test_same_cpu_cost_ratios_pair_the_solvers_of_the_cost_table(tmp_path):
    d = str(tmp_path)
    row = lambda p, i, m, s, t: {"problem": p, "item": i, "mode": m, "iters": "", "solver": s, "reps": 3, "threads": 1,      # noqa: E731
                                 "seconds_median": t, "seconds_min": t, "seconds_max": t}
    manifest.write_csv(os.path.join(d, "r1_cpu_times.csv"), [
        row("P1", "neural_stage", 1, "exact projection", 20.0), row("P4", "neural_stage", 1, "exact projection", 120.0),
        row("P4", "neural_stage", 2, "exact projection", 121.0), row("P4", "neural_stage", 3, "exact projection", 122.0),
        row("P1", "classical", "", "monomial_raw, 8 dof", 2e-4), row("P4", "classical", "", "graded Q2 (beta=1.0), 322 dof", 0.01),
        row("P4", "classical", "", "graded Q2 (beta=3.0), 1410 dof", 0.04),
        *(row("P1", c, k, "", 0.001) for k in (1, 2, 3) for c in ("check_field", "check_defect", "check_score", "check_second_rule"))])
    manifest.write_csv(os.path.join(d, "r1_cpu_times_curriculum.csv"), [row("P1", "neural_stage", 1, "c_curriculum", 24.0)])
    c = r1.cpu_cost_from(d)
    assert c["P1_mode1"]["ratio"] == pytest.approx(24.0 / 2e-4) and c["P1_mode1"]["orders"] == pytest.approx(math.log10(1.2e5))
    assert c["P4_mode1"]["ratio"] == pytest.approx(3000.0) and c["P4_mode2"]["ratio"] == pytest.approx(12100.0)      # 비용표와 같은 짝: 1410, 322, 1410 자유도
    assert c["P4_mode3"]["ratio"] == pytest.approx(3050.0)
    assert c["acceptance_seconds_per_mode"] == {"1": pytest.approx(0.004), "2": pytest.approx(0.004), "3": pytest.approx(0.004)}


def test_posthoc_file_is_separate_from_the_decision_file(tmp_path):
    d = str(tmp_path)
    out = r1.posthoc(outdir=d, B=200)
    assert out["small_r"] is None and out["p4"] is None and out["cpu_cost"] is None
    js = json.load(open(os.path.join(d, "paperA_r1_posthoc.json"), encoding="utf-8"))
    assert js["status"].startswith("post hoc") and not os.path.exists(os.path.join(d, "paperA_r1_stats.json"))


# ── 보완 2(사전규정 2026-12-15-mlst-r1-prespecification-addendum2.md): 더 촘촘한 훈련 구적의 P4 ────────────────────

@pytest.fixture(scope="module")
def dense_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("r1dense"))
    for n in (40, 30):
        r1.p4_dense_prefix(n, outdir=d, quick=True, device="cpu")
    r1.p4_cells(outdir=d, cells=list(r1.P4_DENSE_CELLS), quick=True, device="cpu")
    return d


def test_dense_prefix_changes_only_the_training_rule(tmp_path, p4_dir):
    """훈련점 수가 같으면 10월 원시 저장 실행의 모드 1·2와 비트까지 같다 — 바뀌는 것은 구적뿐이다."""
    d = str(tmp_path)
    r1.p4_dense_prefix(6, outdir=d, quick=True, device="cpu")
    new = {(int(r["mode"]), int(r["seed"])): float(r["Lam"]) for r in _jsonl(d, "p4_r1_n6_prefix_records.jsonl")}
    old = {(int(r["mode"]), int(r["seed"])): float(r["Lam"]) for r in _jsonl(p4_dir, "p4_raw_records.jsonl")
           if r["arm"] == "p4_neural_2d[diagonal projection]" and int(r["mode"]) < 3}
    assert new == old and len(new) == 4
    z, o = np.load(os.path.join(d, "p4_params_r1_n6_prefix.npz")), np.load(os.path.join(p4_dir, "p4_params_raw.npz"))
    assert len(z.files) and all(np.array_equal(z[k], o[k]) for k in z.files) and {k.split("_")[1] for k in z.files} == {"m1", "m2"}


def test_dense_cells_share_one_prefix_and_the_denser_rule(dense_dir):
    r = {}
    for cell, spec in r1.P4_DENSE_CELLS.items():
        n = r1._dense_n(spec["n_per_block"], True)
        recs = _jsonl(dense_dir, f"p4_r1_{cell}_records.jsonl")
        assert {int(x["n_q"]) for x in recs} == {3 * n * n} and {int(x["mode"]) for x in recs} == {3} and len(recs) == 2
        man = json.load(open(os.path.join(dense_dir, f"manifest_p4_r1_{cell}.json"), encoding="utf-8"))
        assert man["n_per_block"] == n and man["prespecification"] == r1.ADDENDUM2 and man["reproduction_gate"]["checked"] is False
        r[cell] = [float(x["r"]) for x in sorted(recs, key=lambda x: int(x["seed"]))]
    assert r1._dense_n(40, True) > r1._dense_n(30, True) > r1._p4_dims(True)["n_per_block"] and r1._dense_n(40, False) == 40
    assert r["n40_raw_diag"] == r["n40_raw_exact"]                            # 같은 모드 1·2의 원시 쌍이다
    assert max(r["n40_proj_diag"]) < 1e-12 and r["n40_basis_0.1"] == pytest.approx([0.1 / math.sqrt(1.01)] * 2, rel=1e-9)


def test_dense_fine_scoring_returns_the_recorded_values_on_the_training_rule(dense_dir):
    out = r1.p4_dense_fine(outdir=dense_dir, quick=True, device="cpu")
    rows = {(r["cell"], int(r["mode"]), int(r["seed"]), r["rule"]): r for r in out["rows"]}
    assert {k[3] for k in rows} == {"train", "graded", "uniform"}
    for name in ("n40_prefix", "n30_prefix", *r1.P4_DENSE_CELLS):
        for x in _jsonl(dense_dir, f"p4_r1_{name}_records.jsonl"):
            t = rows[(name, int(x["mode"]), int(x["seed"]), "train")]
            assert float(t["Lam"]) == pytest.approx(float(x["Lam"]), rel=1e-9) and float(t["mac"]) == pytest.approx(float(x["mac"]), rel=1e-9)
            assert int(t["matched_mode"]) == int(x["matched_mode"])


def test_dense_stats_have_their_own_family_and_count_either_fine_rule(tmp_path):
    d = str(tmp_path)
    good = lambda s, **k: _p4_rec(s, "correct", 10.0, 0.0, 0.0, **k)                                    # noqa: E731
    bad = lambda s, **k: _p4_rec(s, "spurious", 8.5, 0.0, 0.0, mac=0.4, **k)                            # noqa: E731
    cells = {"proj_diag_4k": [good(0), bad(1), bad(2), bad(3)], "n30_proj_diag": [good(0), good(1), bad(2), bad(3)],
             "n40_proj_diag": [good(0), good(1), good(2), bad(3)], "n40_raw_exact": [good(0), good(1), good(2), bad(3)],
             "n40_raw_diag": [_p4_rec(0, "correct", 10.0, 0.001, 0.02), _p4_rec(1, "correct", 10.0, 0.004, 0.03),
                              _p4_rec(2, "lower_mode_basin", 5.2, 0.999, 0.08, mode=1), bad(3)],
             "n40_basis_0.1": [_p4_rec(s, "non_converged", 5.3, 0.99, 0.0995, mode=1, tail=1e-2) for s in range(3)] + [bad(3)]}
    for c, rr in cells.items():
        manifest.write_jsonl(os.path.join(d, f"p4_r1_{c}_records.jsonl"), rr)
    for n in (30, 40):
        manifest.write_jsonl(os.path.join(d, f"p4_r1_n{n}_prefix_records.jsonl"), [dict(good(s), mode=m) for m in (1, 2) for s in range(4)])
    # 시드 3은 균일 구적에서만, 나머지 실패는 어느 쪽에서도 적분 부족이 아니다
    manifest.write_csv(os.path.join(d, "p4_r1_dense_fine.csv"), [
        {"cell": c, "mode": 3, "seed": s, "rule": q, "n_pts": 1, "Lam": (90.0 if (s == 3 and q == "uniform") else x["Lam"]), "e_lam": 0.0, "mac": x["mac"],
         "matched_mode": x["matched_mode"], "mac_mode1": 0.0} for c, rr in cells.items() if c.startswith("n") for s, x in enumerate(rr) for q in ("train", "graded", "uniform")])
    s = r1.dense_stats_from(d, B=200)
    t = s["primary"]["tests"]
    assert s["primary"]["family_size"] == 3 and set(t) == {"R5_quadrature", "R5_storage", "R5_assigned_r"}
    assert (t["R5_quadrature"]["n_plus"], t["R5_quadrature"]["n_minus"]) == (2, 0) and t["R5_storage"]["n_minus"] == 1 and t["R5_assigned_r"]["n_minus"] == 3
    assert t["R5_assigned_r"]["p_holm"] == pytest.approx(r1.holm({k: v["p_exact"] for k, v in t.items()}, m=3)["R5_assigned_r"])
    assert s["ladder"] == {"20": 1, "30": 2, "40": 3}
    assert s["kinds"]["n40_raw_diag"] == {"correct": 2, "under_integrated": 1, "in_span": 1, "other": 0}
    assert s["order"]["auc"] == 1.0 and s["order"]["n_lost"] == 1
    assert s["prefix_correct"]["40"] == {"1": 4, "2": 4} and s["without_gate"]["R5_storage"]["difference"] == -1
    r1.dense_stats(outdir=d, B=200)
    assert os.path.exists(os.path.join(d, "paperA_r1_dense_stats.json")) and not os.path.exists(os.path.join(d, "paperA_r1_stats.json"))


def test_half_energy_area_is_the_smallest_share_of_the_domain_holding_half_the_energy():
    w = np.full(100, 0.03)                                                   # 넓이 3을 고르게 나눈 점 100개
    assert r1.half_energy_area(np.ones(100), w) == pytest.approx(0.5)        # 고르게 퍼지면 절반의 넓이가 필요하다
    e = np.zeros(100); e[7] = 1.0                                            # noqa: E702
    assert r1.half_energy_area(e, w) == pytest.approx(0.01)                  # 한 점에 몰리면 그 점의 넓이뿐이다
    e = np.r_[np.full(10, 9.0), np.ones(90)]                                 # 앞 10점이 정확히 절반을 갖는다
    assert r1.half_energy_area(e, w) == pytest.approx(0.1)


def test_energy_spread_covers_the_base_cell_and_the_dense_cells(tmp_path, p4_dir, dense_dir):
    import shutil
    d = str(tmp_path)
    for src in (p4_dir, dense_dir):
        for f in os.listdir(src):
            if f.startswith("p4_params"):
                shutil.copy(os.path.join(src, f), d)
    out = r1.p4_energy_spread(outdir=d, quick=True, device="cpu")
    cells = {r["cell"] for r in out["rows"]}
    assert cells == {"proj_diag_4k", *r1.P4_DENSE_CELLS} and len(out["rows"]) == 2 * len(cells)
    for r in out["rows"]:
        assert 0 < float(r["half_energy_area"]) <= 0.5 + 1e-9 and 0 <= float(r["peak_x"]) <= 2 and 0 <= float(r["peak_y"]) <= 2
