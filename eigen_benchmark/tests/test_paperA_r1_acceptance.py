"""승인 검사의 비용과 채점 — 계열마다 같은 검사를 재는지, MAC까지 보는 규칙이 분류를 바꾸는지."""
import os

import pytest

from eigen_benchmark.drivers import manifest
from eigen_benchmark.drivers import paperA_r1_acceptance as ac
from eigen_benchmark.drivers import paperA_r1_reanalysis as ra

D = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "_generated", "data", "paper2")
SHARED = {"check_field", "check_score", "check_second_rule"}


def test_every_family_gets_the_same_checks_and_only_a_stored_set_gets_the_defect_check(tmp_path):
    pytest.importorskip("torch")
    ac.times(outdir=str(tmp_path), quick=True)
    rows = manifest.read_csv(os.path.join(str(tmp_path), "r1_acceptance_times.csv"))
    items = {}
    for r in rows:
        items.setdefault((r["family"], int(r["mode"])), set()).add(r["item"])
        assert 0 < float(r["seconds_min"]) <= float(r["seconds_median"]) <= float(r["seconds_max"]) and int(r["threads"]) == 1
    families = {f for f, _ in items}
    assert families == {"sequential", "separate_nets", "monomial_8", "monomial_10", "random_features_20", "random_features_40", "random_features_80", "random_features_160"}
    for (fam, mode), got in items.items():
        assert mode in (1, 2, 3) and got == SHARED | ({"check_defect"} if fam == "sequential" else set())


def test_scoring_the_random_features_with_the_mac_keeps_every_recorded_class():
    """(f)는 고유값만으로 채점돼 있었다 — 같은 시드로 다시 풀어 MAC까지 본다. 앞의 시드 셋만 확인한다."""
    out = ac.rescore(D, seeds=range(3))
    f = out["random_features"]
    assert f["n"] == f["same_class"] == 36 and f["min_mac"] > 0.999
    assert f["max_relative_difference_in_lambda"] < 1e-6                       # 환경이 달라도 같은 해를 다시 푼 것이어야 한다
    for dof in ("8", "10"):
        assert out["monomial"][dof]["outcomes"] == ["correct"] * 3 and out["monomial"][dof]["min_mac"] > 0.999


def test_verified_costs_charge_the_checks_of_every_lower_mode_to_every_family(tmp_path):
    """사슬 비용 + 모드 1..k의 검사 — 성공 수는 하위 모드까지 모두 통과한 시드로 센다."""
    path = os.path.join(str(tmp_path), "t.csv")
    unit = {"sequential": 0.01, "separate_nets": 0.005, "monomial_8": 0.002, "monomial_10": 0.002, "random_features_20": 0.003, "random_features_40": 0.003,
            "random_features_80": 0.003, "random_features_160": 0.003}
    manifest.write_csv(path, [{"family": f, "item": i, "mode": m, "seconds_median": m * u / 2} for f, u in unit.items() for m in (1, 2, 3) for i in ("check_field", "check_score")])
    v, c = ra.verified_costs(D, times=path), ra.chain_costs(D)
    g = v["2|1e-06|neural_gradient"]
    assert (g["n_stage"], g["n_chain"], g["n"]) == (1, 1, 50) and g["check_seconds"] == pytest.approx(0.03)
    assert g["attempt_seconds"] == c["2|1e-06"]["chain_seconds"] and g["E_chain"] == pytest.approx(c["2|1e-06"]["E_chain"])
    assert g["E_verified"] == pytest.approx((g["attempt_seconds"] + 0.03) * 50)
    k = v["3|0.0001|classical"]
    assert k["n"] == k["n_chain"] == 1 and k["check_seconds"] == pytest.approx(0.012) and k["E_verified"] == pytest.approx(k["attempt_seconds"] + 0.012)
    f = v["3|1e-06|neural_randfeat"]
    assert (f["n_stage"], f["n_chain"]) == (9, 9) and f["E_verified"] == pytest.approx((f["attempt_seconds"] + 0.018) * 50 / 9)
    assert v["2|0.01|neural_gradient"]["n_stage"] == 36 and v["2|0.01|neural_gradient"]["n_chain"] == 35 and v["2|0.01|neural_gradient"]["check_seconds"] == pytest.approx(0.015)
    assert v["3|1e-06|neural_gradient"] is None
    r = ra.mode1_ratios(D, times=path)
    assert r["gradient / classical"]["with_checks"] == pytest.approx((v["1|0.0001|neural_gradient"]["attempt_seconds"] + 0.01) / (v["1|0.0001|classical"]["attempt_seconds"] + 0.002))
    assert r["gradient / classical"]["without_checks"] == pytest.approx(2.16e5, rel=5e-3)


def test_a_second_rule_does_not_move_the_p1_eigenvalues_at_the_modes_of_the_cost_table():
    """512점 재평가를 성공 기준으로 쓰지 않는 근거 — 9월의 1,024점 재평가 기록."""
    s = ac.second_rule_change(D)
    assert s["modes 1-3"]["n"] == 300 and s["modes 1-3"]["max_relative_change"] < 2e-14
    assert s["modes 1-10"]["n"] == 1000 and s["modes 1-10"]["max_relative_change"] < 6e-6


def test_the_cost_file_holds_the_estimates_of_the_manuscript_tables(tmp_path):
    """커밋된 검사 시간으로 만든 `paperA_r1_costs.json` — 비용표가 읽는 파일."""
    out = ac.costs(D, write_to=str(tmp_path))
    v = out["verified"]
    assert v == ra.verified_costs(D) and set(out["mode1_ratios"]) == {"gradient / classical", "random features / classical", "gradient / random features"}
    assert 6184 < v["2|1e-06|neural_gradient"]["E_verified"] < 6190                      # 검사 2 s 남짓이 더해진다
    assert 2000 < out["mode1_ratios"]["gradient / classical"]["with_checks"] < 4000
    assert os.path.exists(os.path.join(str(tmp_path), "paperA_r1_costs.json"))


def test_the_p4_baselines_meet_the_full_rule_on_a_finer_mesh_than_their_own():
    """비용 비교에 쓴 P4 고전 기준선도 고유값만으로 채점돼 있었다. 1410자유도 격자는 채점의 기준 모양 그 자체이므로 더 조밀한 격자와 견준다."""
    b = ac.p4_baselines(D)
    assert [(r["mode"], r["beta"], r["n_dof"]) for r in b["rows"]] == [(1, 3.0, 1410), (2, 1.0, 322), (3, 3.0, 1410)]
    assert b["reference_n_dof"] > 4 * 1410 and all(r["outcome"] == "correct" and 0.9 < r["mac"] < 1.0 for r in b["rows"])
    old = {(int(r["mode"]), r["solver"], int(r["size"])): float(r["e_lam"]) for r in manifest.read_csv(os.path.join(D, "p4_classical_vs_neural.csv")) if r["family"] == "classical"}
    for r in b["rows"]:
        assert r["e_lam"] == pytest.approx(old[(r["mode"], f"graded Q2 (beta={r['beta']})", r["n_dof"])], rel=1e-6)
    cert = {r["label"]: float(r["agreement"]) for r in manifest.read_csv(os.path.join(D, "reference_certification.csv")) if r["problem"] == "P4"}
    for r in (b["rows"][0], b["rows"][2]):                                   # 1410자유도의 두 값은 인증표에 이미 있다
        assert r["mac"] == pytest.approx(cert[f"mode {r['mode']}"], abs=1e-9)
