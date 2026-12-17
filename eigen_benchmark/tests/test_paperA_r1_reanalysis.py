"""커밋된 자료의 재집계 — 논문에 적은 값이 자료에서 그대로 나오는지 본다(새 학습 없음)."""
import os

import numpy as np
import pytest

from eigen_benchmark.drivers import manifest
from eigen_benchmark.drivers import paperA_r1_reanalysis as ra

D = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "_generated", "data", "paper2")


def test_removing_the_convergence_gate_leaves_the_p4_storage_contrast_unchanged():
    """판정에서 수렴 문만 빼고 다시 센다."""
    g = ra.p4_gate_free(D)
    for rule, raw in (("diagonal", 19), ("exact", 33), ("qr", 33)):
        assert g[rule]["projected"] == {"correct": 33, "accurate": 33} and g[rule]["raw"] == {"correct": raw, "accurate": raw}
    assert g["diagonal"]["discordant_without_gate"] == [14, 0] and g["diagonal"]["p_exact"] == pytest.approx(2 * 0.5 ** 14)
    n = g["lost_non_converged"]
    assert len(n["seeds"]) == 9 and n["meet_both_target_criteria"] == 0 and n["meet_eigenvalue_only"] == [10]
    assert n["mac_mode1_at_least_0.9"] == 7 and n["and_within_5_percent_of_mode1"] == 3
    assert g["raw_non_converged"] == {"n": 21, "meet_both_target_criteria": 0}


def test_complete_chain_costs_count_every_lower_mode():
    """한 시도는 모드 1..k를 모두 학습하고, 성공은 모든 하위 모드의 통과를 요구한다."""
    c = ra.chain_costs(D)
    a, b, z = c["2|0.0001"], c["3|0.0001"], c["2|1e-06"]
    assert (round(a["E_stage"]), round(a["E_chain"])) == (77, 118) and (round(b["E_stage"]), round(b["E_chain"])) == (128, 257)
    assert z["n_chain"] == 1 and z["E_stage"] == pytest.approx(4.31e3, rel=2e-3) and z["E_chain"] == pytest.approx(6.18e3, rel=2e-3)
    assert b["n_chain_all_modes_meet_eps"] == 46 and round(b["E_chain_all_modes_meet_eps"]) == 268
    assert c["3|1e-06"]["E_chain"] is None
    cur = "c_curriculum(stage1=0.5)"
    assert b["arm"] == z["arm"] == cur and b["chain_seconds"] == pytest.approx(sum(c[f"{m}|0.0001"]["by_arm"][cur]["stage_seconds"] for m in (1, 2, 3)))
    # 갈래의 선택과 단계 비용은 표 15의 자료와 같다
    for r in manifest.read_csv(os.path.join(D, "p1_cheapest_to_epsilon_target.csv")):
        if r["family"] == "neural_gradient":
            x = c[f"{r['mode']}|{float(r['eps']):g}"]
            assert x["arm"] == (r["solver"] if str(r["reached"]) == "True" else None)
            assert x["E_stage"] is None or x["E_stage"] == pytest.approx(float(r["E_T_target"]), rel=1e-12)


def test_holm_over_the_paired_tests_of_table_s24():
    """표 전체를 한 검정족으로 보면 fp32의 RF 대 가중 MGS만 0.05를 넘는다."""
    h = ra.holm_table_s24(D)
    assert len(h) == 12
    small = {k for k, v in h.items() if v["p_exact"] <= 0.05}
    assert {k for k in small if h[k]["p_holm"] > 0.05} == {"P1 fp32 mode 6: RF vs (b')"}
    assert h["P1 fp32 mode 6: RF vs (b')"]["p_holm"] == pytest.approx(0.0891, abs=1e-4)
    assert h["P4 mode 3, diagonal, eight-layer: projected vs raw"]["discordant"] == [13, 0]


def test_strict_basin_definition_changes_only_the_listed_cells():
    """고유값과 MAC을 모두 보는 정의를 적용하면 달라지는 셀 — 표 S41."""
    s = ra.strict_basins(D)
    assert s["S3/S19 (a')"] == {"6": [49, 48], "8": [8, 7], "9": [27, 9], "10": [30, 14]}
    assert s["S14 Gram"] == {"7": [29, 28]} and s["S14 MGS"] == {"7": [8, 7], "9": [23, 22], "10": [20, 19]}
    assert s["S14 RF"] == {"7": [15, 13], "8": [29, 26], "9": [33, 30], "10": [33, 29]} and s["S4 w=1e4"] == {"3": [2, 0]}
    assert s["Table 7 basis"] == {} and s["P4"] == {}


def test_neighbouring_reference_eigenvalues_are_farther_apart_than_the_gate():
    """5 % 구간은 비가 1.05/0.95보다 작을 때만 겹친다."""
    r = ra.neighbour_ratios(D)
    assert round(r["P1 modes 1-16"], 2) == 1.31 and round(r["P4 modes 1-4"], 2) == 1.21 and r["overlap_below"] == pytest.approx(1.05 / 0.95)
    assert min(r["P1 modes 1-16"], r["P4 modes 1-4"]) > r["overlap_below"] > r["P4 modes 4-6"]


def test_repeated_runs_agree_bit_for_bit_in_the_eigenvalue_error():
    """같은 설정을 되풀이한 실행의 고유값 오차."""
    a = ra.rerun_agreement(D)
    for k, n in (("fp64 (b) modes 1-16", 800), ("fp64 (b') modes 1-16", 800), ("fp32 (b) and (b') modes 1-10", 1000), ("fp32 (b) October rerun", 500),
                 ("frozen branches vs August arms, modes 3-10", 800), ("P4 projected storage rerun", 450)):
        assert a[k] == {"n": n, "bit_identical": n}, k


def test_prefix_mismatch_comes_from_the_reference_shape_used_in_scoring():
    """접두부 게이트 46/100의 원인 — 비트 수는 실행 환경에 달려 있으므로 여기서는 방향만 본다(기록은 원래 컨테이너에서 만든다)."""
    pytest.importorskip("torch")
    p = ra.prefix_rescore(D, device="cpu")
    old, new = p["August formula (cosh/sinh)"], p["current formula (exponential)"]
    assert old["n"] == new["n"] == 100 and old["max_mac_difference"] <= new["max_mac_difference"] < 2e-15
    x = np.linspace(0, 1, 7)
    from eigen_benchmark.problems import p1_beam as p1
    for k in (1, 2, 3):                                       # 저차 모드에서는 두 식이 같은 함수다
        assert ra.analytic_mode_august(x, k) == pytest.approx(p1.analytic_mode(x, k), abs=1e-12)


def test_untrained_leakage_at_small_correlations_continues_the_committed_operator_table():
    """표 7에 더한 작은 상관의 '학습 전 누설' — 커밋된 두 칸(0.01, 0.05)을 그대로 다시 내고, 상관과 함께 커진다."""
    pytest.importorskip("torch")
    s = ra.small_r_leakage(D, device="cpu")
    old = {}
    for r in manifest.read_csv(os.path.join(D, "p1_basis_operator.csv")):
        old.setdefault(float(r["alpha"]), []).append(float(r["leak_init_rel"]))
    for a in (0.01, 0.05):
        assert s[f"{a:g}"]["leakage_median"] == pytest.approx(float(np.median(old[a])), rel=1e-9)
    v = [s[k]["leakage_median"] for k in sorted(s, key=float)]
    assert all(x < y for x, y in zip(v, v[1:])) and all(x["operator_gap_max_error"] < 1e-12 for x in s.values())


def test_the_gram_regularization_is_far_below_every_decision_gate():
    """10⁻¹⁴ 정규화를 넣은 해와 뺀 해의 차이. 망 파일이 없으면 건너뛴다."""
    pytest.importorskip("torch")
    path = next((p for p in (os.environ.get("P4_PARAMS_RAW", ""), os.path.join(D, "p4_params_raw.npz")) if p and os.path.exists(p)), None)
    if path is None:
        pytest.skip("p4_params_raw.npz가 없는 배포본")
    g = ra.gram_regularization(D, path, device="cpu")
    assert g["n"] == 50 and 0 < g["field_vs_unregularized_max"] < 1e-10 and g["eigenvalue_max"] < 1e-11
    assert g["field_vs_weighted_mgs_max"] < 1e-10 and g["smallest_gram_eigenvalue_over_regularization"] > 1e9


def test_archived_p4_networks_give_the_recorded_scores_bit_for_bit():
    """재현성 수준 2 — 12월에 보관 망을 다시 평가한 훈련 구적의 R과 분류가 10월 기록과 같다."""
    assert ra.archived_network_scores(D) == {"n": 900, "bit_identical": 900, "same_class": 900}


def test_reproduction_gates_of_the_revision_runs():
    """재현성 수준 4 — 매니페스트에 남은 게이트의 합."""
    g = ra.revision_gates(D)
    assert g["n"] == g["bit_identical"] >= 1650


def test_trained_basis_ranks_are_those_of_the_mass_matrix_at_every_cutoff():
    """질량 행렬의 랭크를 세 문턱에서 센다 — 상관 행렬의 랭크와 섞지 않는다."""
    r = ra.trained_basis_ranks(D)
    old = {}
    for x in manifest.read_csv(os.path.join(D, "p1_neural_collinearity.csv")):
        if float(x["w_orth"]) == 0.0:
            old.setdefault(x["arm"], []).append((float(x["rank_1e12"]), float(x["corr_rank_1e12"])))
    for arm, v in old.items():
        assert r[arm]["n"] == len(v) == 16
        assert r[arm]["1e-12"] == np.median([q[0] for q in v]) and r[arm]["correlation_1e-12"] == np.median([q[1] for q in v])
        assert r[arm]["1e-10"] <= r[arm]["1e-12"] <= r[arm]["1e-16"] <= r[arm]["nominal"]


def _rank_50_digits(P, w, t: float) -> int:
    """50자리 산술로 만든 질량 행렬의 랭크 — 선형대수 라이브러리와 무관한 기준값."""
    import mpmath as mp
    with mp.workdps(50):
        A = [[mp.mpf(float(x)) for x in row] for row in P]
        W = [mp.mpf(float(x)) for x in w]
        n = len(A)
        B = mp.matrix(n, n)
        for i in range(n):
            for j in range(i, n):
                B[i, j] = B[j, i] = mp.fsum(W[k] * A[i][k] * A[j][k] for k in range(len(W)))
        e = mp.eigsy(B, eigvals_only=True)
        top = max(e)
        return sum(1 for x in e if x > mp.mpf(t) * top)


def test_the_tightest_cutoff_is_resolved_and_does_not_depend_on_the_library():
    """10⁻¹⁶은 배정밀도의 반올림보다 작다. 질량 행렬의 고유값으로 세면 numpy 판에 따라 6.5나 7이 나온다."""
    z = np.load(os.path.join(D, "p1_neural_collinearity_basis.npz"))
    key = next(k for k in z.files if k.startswith("d_") and k.endswith("|w_orth=0"))
    counts = ra.ranks_from_singular_values(z[key], z["wq"])["1e-16"]
    for s in (0, 1, 2, 9):
        assert counts[s] == _rank_50_digits(z[key][s], z["wq"], 1e-16)
    assert ra.trained_basis_ranks(D)["d_neural_basis_galerkin(M=9)"]["1e-16"] == 6.0


def test_random_feature_ranks_keep_the_archived_values_where_fp64_resolves_the_cutoff():
    """10⁻¹⁰·10⁻¹²는 보관된 값 그대로, 10⁻¹⁶만 반올림이 빠져 작아진다."""
    r = ra.random_feature_ranks(D)
    assert set(r) == {"20", "40", "80", "160"} and all(v["n"] == 50 for v in r.values())
    for nf, v in r.items():
        assert v["1e-10"] == v["archived"]["1e-10"] and v["1e-12"] == v["archived"]["1e-12"]
        assert v["1e-12"] <= v["1e-16"] <= v["archived"]["1e-16"]
    from eigen_benchmark.neural.pielm import _features
    from eigen_benchmark.quadrature import gauss_legendre
    x, w = gauss_legendre(64, 0.0, 1.0)
    rng = np.random.default_rng(3)
    a, b = rng.uniform(-3, 3, 12), rng.uniform(-3, 3, 12)
    phi = _features(x, a, b)[0]
    assert ra.ranks_from_singular_values(phi[None], w)["1e-16"][0] == _rank_50_digits(phi, w, 1e-16)


def test_the_denser_rule_contrasts_hold_over_the_threshold_grid():
    """표 S40 — 보완 2의 세 대비를 고유값 문턱 넷과 MAC 문턱 다섯에서 다시 센다. 등록한 문턱에서는 판정 파일과 같아야 한다."""
    import json
    with open(os.path.join(D, "paperA_r1_dense_stats.json"), encoding="utf-8") as f:
        tests = json.load(f)["primary"]["tests"]
    grid = ra.dense_threshold_grid(D)
    assert set(grid) == set(tests)
    for k, v in grid.items():
        ref = v["0.05|0.9"]
        assert len(v) == 20 and (ref["a"], ref["b"]) == (round(50 * tests[k]["mean_a"]), round(50 * tests[k]["mean_b"]))
        assert all(q["difference"] * ref["difference"] > 0 and q["p_exact"] < 0.05 for q in v.values())


def test_errors_of_earlier_modes_and_the_loss_of_orthogonality_in_fp32():
    """본문 5.2절 — 모드 1–5의 오차는 합격선에서 멀지만, 제 이력에서는 모드 5의 모양 오차가 모드 6의 실패와 이어져 있다. 고유값 오차는 아니다."""
    A = ra.mode_error_auc(D)
    own, common = A["own"], A["common"]
    assert own["modes_1_to_5"]["correct"] == 249 and own["modes_1_to_5"]["n"] == 250
    assert own["modes_1_to_5"]["max_e_lam"] < 0.004 and own["modes_1_to_5"]["max_one_minus_mac"] < 0.0025
    assert round(own["gate"]["mode5_one_minus_mac"]["value"], 2) == 0.79 and round(own["gate"]["mode5_e_lam"]["value"], 2) == 0.48
    assert round(common["gate"]["mode5_one_minus_mac"]["value"], 2) == 0.54
    import json
    with open(os.path.join(D, "paperA_r1_stats.json"), encoding="utf-8") as f:
        S = json.load(f)
    for k in ("dev_identity", "kappa_gram_times_eps", "mgs_defect"):                         # 판정 파일의 세 진단과 같은 값이어야 한다
        assert own["gate"][k]["value"] == pytest.approx(S["fp32_rf"]["auc_by_stage"]["6"]["auc"][k]["value"])
        assert common["gate"][k]["value"] == pytest.approx(S["fp32_prefix"]["cgs_auc"]["auc"][k]["value"])
        assert own["gate"][k]["ci"] == pytest.approx(S["fp32_rf"]["auc_by_stage"]["6"]["auc"][k]["ci"])
    for k in (own, common):
        for g in ("gate", "no_gate"):
            for v in k[g].values():
                assert v["ci"][0] <= v["value"] <= v["ci"][1]


def test_every_repeated_configuration_is_compared_including_the_one_that_differs():
    """순차 갈래는 비트까지 같고, 공유 줄기 (e)의 재실행은 다르다. 이 사실을 숨기지 않는다."""
    R = ra.repeated_runs(D)
    e = R["arm (e), trace objective"]
    assert e["n"] == 300 and e["bit_identical"] == 0 and e["same_class"] == 198
    s = R["sequential arms, P1 in fp64"]
    assert s["same_class"] == s["n"] and s["max_difference"] < 5e-15 and s["bit_identical"] < s["n"]
    assert s["seeds_per_differing_mode"] == 50                # 다르면 그 모드의 50시드가 모두 다르다 — 학습이 아니라 기준 고유값의 반올림이다
    for k in ("sequential arms, P1 in fp32", "P4"):
        assert R[k]["bit_identical"] == R[k]["n"] == R[k]["same_class"]


def test_the_seventeen_p4_failures_start_in_the_lower_modes():
    """본문 6.2절 — 1,200점에서 모드 3이 실패한 17시드는 모두 모드 1이나 2가 이미 적분 부족으로 실패했다."""
    for rule, v in ra.p4_lower_mode_origin(D).items():
        assert v["failed"] == {"n": 17, "lower_mode_failed": 17, "lower_mode_under_integrated": 17}, rule
        assert v["rest"]["n"] == 33 and v["rest"]["lower_mode_under_integrated"] <= 1
    c = ra.p4_rule_cells(D)
    for k in ("projected_exact", "projected_qr", "raw_exact", "raw_qr"):
        assert c[k]["correct"] == c[k]["accurate"] == 33 and c[k]["under_integrated"] == 17 == 50 - c[k]["correct"]
    assert ra.p4_rule_cells(D)["raw_cells_not_correct"] == {"n": 150, "under_integrated": 131}


def test_the_learning_rate_schedule_stretches_with_the_budget():
    """같은 4,000회라도 20,000회 일정에서는 넘어간 시드가 적다."""
    s = ra.schedule_effect(D)["0.003"]
    assert s == {"in_span_at_4000_of_20000": 14, "in_span_at_end_of_4000": 39, "in_span_at_end_of_20000": 49}


def test_strict_basins_cover_the_common_prefix_cells():
    b = ra.strict_basins(D)
    assert b["S34 Gram, fp64 prefix"] == {"6": [20, 19]}
