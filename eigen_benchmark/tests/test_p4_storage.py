"""P4 저장 규약·코너 계기(10월 실험, 사전규정 2026-10-14-mlst-prespecification.md).

커밋된 P4는 학습한 단계의 **사영된** 상태를 저장한다(그래서 세 규칙이 같은 사영이다). P1의 기전을 2차원에서
시험하려면 P1처럼 **원시** 출력을 저장해야 한다. 코너 계기는 재진입 코너 쪽으로 등급을 준 구적, FEM 참조 모드의
기울기, ADF의 코너 기울기다. CPU 소형 설정으로 돈다.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from eigen_benchmark.neural import p4_neural as pn        # noqa: E402
from eigen_benchmark.problems import p4_lshape as p4      # noqa: E402

KW = dict(n_seeds=2, iters=6, n_per_block=6, width=16, depth=2, device="cpu", snapshot_every=2)


def test_raw_storage_keeps_modes_one_and_two_and_changes_what_mode_three_is_deflated_against():
    """모드 1은 사영이 없고 모드 2는 저장 모드 하나(St₁ = u₁)에 사영하므로 두 규약에서 같다. 모드 3부터 원시 쌍과
    사영된 쌍이 갈린다 — 대각 규칙은 달라지고, 정확 사영은 같은 스팬이라 그대로다."""
    for proj in ("diagonal", "exact"):
        a = pn.solve_p4_neural(n_modes=3, projection=proj, **KW)
        b = pn.solve_p4_neural(n_modes=3, projection=proj, storage="raw", **KW)
        np.testing.assert_array_equal(a["lam"][:2], b["lam"][:2])
        np.testing.assert_array_equal(a["shapes"][:2], b["shapes"][:2])
        if proj == "diagonal":
            assert not np.allclose(a["lam"][2], b["lam"][2], rtol=1e-6)
        else:
            np.testing.assert_allclose(a["lam"][2], b["lam"][2], rtol=1e-8)
    assert a["storage"] == "projected" and b["storage"] == "raw"


def test_span_diagnostics_measure_what_was_stored():
    """사영 저장이면 모드 3에 넘겨지는 집합은 구성상 직교이고, 원시 저장이면 원시 쌍의 비직교가 보인다."""
    a = pn.solve_p4_neural(n_modes=3, projection="diagonal", **KW)
    b = pn.solve_p4_neural(n_modes=3, projection="diagonal", storage="raw", **KW)
    assert a["span_diagnostics"][2]["dev_identity"] < 1e-12
    assert b["span_diagnostics"][2]["dev_identity"] > 1e-6


def test_per_seed_span_rows_carry_the_raw_pair_and_the_applied_leakage():
    out = pn.solve_p4_neural(n_modes=3, projection="diagonal", storage="raw", per_seed_span=True, **KW)
    rows = out["span_per_seed"]
    assert {r["stage_mode"] for r in rows} == {2, 3} and {r["seed"] for r in rows} == {0, 1}
    r3 = [r for r in rows if r["stage_mode"] == 3]
    for r in r3:
        assert r["k"] == 2 and r["max_offdiag"] == pytest.approx(r["dev_identity"], rel=1e-9)
        assert r["leak_rel"] > 0 and np.isfinite(r["kappa_gram"])
    ex = pn.solve_p4_neural(n_modes=3, projection="exact", storage="raw", per_seed_span=True, **KW)
    assert max(r["leak_rel"] for r in ex["span_per_seed"] if r["stage_mode"] == 3) < 1e-10


def test_returned_parameters_rebuild_each_stage_network():
    out = pn.solve_p4_neural(n_modes=2, projection="exact", return_params=True, **KW)
    assert len(out["params"]) == 2
    ens = pn.EnsembleVecMLP(2, 16, 2, seed=0, device="cpu")
    for k_, v in out["params"][1].items():
        ens.params[k_] = torch.as_tensor(v)
    pts = torch.as_tensor(out["pts"])
    S = torch.func.vmap(lambda p: pn._state_one(p, ens.base, pts))(ens.params)
    np.testing.assert_allclose(S[:, :2].numpy(), out["raw_shapes"][1], rtol=1e-12, atol=1e-14)


def test_default_storage_is_the_committed_projected_path():
    a = pn.solve_p4_neural(n_modes=2, projection="diagonal", **KW)
    b = pn.solve_p4_neural(n_modes=2, projection="diagonal", storage="projected", **KW)
    np.testing.assert_array_equal(a["lam"], b["lam"])
    with pytest.raises(ValueError):
        pn.solve_p4_neural(n_modes=2, projection="diagonal", storage="orthogonal", **KW)


def test_corner_graded_quadrature_integrates_polynomials_and_refines_toward_the_corner():
    for layers in (0, 2, 4):
        pts, w = pn.quadrature_graded(6, layers, device="cpu")
        P, W = pts.numpy(), w.numpy()
        assert W.sum() == pytest.approx(3.0, rel=1e-13)
        # ∫ x² y dΩ = A 1/6 + B 7/6 + C 1/2 = 11/6 — 셀마다 6점 가우스면 정확하다.
        assert float((W * P[:, 0] ** 2 * P[:, 1]).sum()) == pytest.approx(11.0 / 6.0, rel=1e-12)
        assert (P[:, 0] > 0).all() and (P[:, 1] > 0).all()
        assert not ((P[:, 0] > 1) & (P[:, 1] > 1)).any()        # 정의역 밖(첫 사분면 쪽)은 없다
    d = [np.hypot(*(pn.quadrature_graded(6, L, device="cpu")[0].numpy() - 1.0).T).min() for L in (0, 2, 4)]
    assert d[0] > d[1] > d[2]


def test_fem_mode_gradient_matches_finite_differences():
    res = p4.solve(4, beta=3.0, n_modes=2)
    mesh, free = res["mesh"], res["free_dofs"]
    full = np.zeros(2 * len(mesh["nodes"]))
    full[free] = res["vec"][:, 0]
    pts = np.array([[0.3137, 0.4211], [1.6123, 0.2719], [0.5173, 1.7123]])
    g = p4.eval_mode_grad_at(mesh, full, pts)                   # (n, 2, 2): [성분, d/dx·d/dy]
    h = 1e-6
    for j, (dx, dy) in enumerate(((h, 0.0), (0.0, h))):
        fd = (p4.eval_mode_at(mesh, full, pts + [dx, dy]) - p4.eval_mode_at(mesh, full, pts - [dx, dy])) / (2 * h)
        np.testing.assert_allclose(g[:, :, j], fd, rtol=1e-5, atol=1e-7)


def test_adf_gradient_stays_bounded_toward_the_reentrant_corner():
    """ADF는 꼭짓점에서 매끄럽지 않지만 1차 미분은 유계다 — 평면응력 에너지는 1차 미분만 쓴다."""
    rows = pn.adf_corner_profile(radii=(1e-1, 1e-3, 1e-5), n_angles=7)
    g = np.array([r["grad_max"] for r in rows])
    assert np.isfinite(g).all() and g.max() < 10.0 and g.min() > 1e-3
    phi = np.array([r["phi_max"] for r in rows])
    assert phi[0] > phi[1] > phi[2]                             # 코너에서 0으로 간다


# ── 12월 실험(사전규정 2026-12-15-mlst-r1-prespecification.md): 저장 상태에서 시작, 훅, 이어 돌리기 ──

def _states(out, k):
    """`return_params=True`로 푼 단계 k의 원시 상태 (시드, 6, n_q)."""
    ens = pn.EnsembleVecMLP(2, KW["width"], KW["depth"], seed=0, device="cpu")
    for k_, v in out["params"][k].items():
        ens.params[k_] = torch.as_tensor(v)
    pts = torch.as_tensor(out["pts"])
    with torch.no_grad():
        return torch.func.vmap(lambda p: pn._state_one(p, ens.base, pts))(ens.params)


@pytest.mark.parametrize("storage", ["raw", "projected"])
def test_a_stage_started_from_stored_states_is_the_sequential_stage(storage):
    """보관된 모드 1·2 상태를 주고 모드 3만 풀면 처음부터 순차로 푼 모드 3과 비트 단위로 같다."""
    seq = pn.solve_p4_neural(n_modes=3, projection="diagonal", storage=storage, return_params=True, **KW)
    w = torch.as_tensor(seq["w"])
    S1, S2 = _states(seq, 0), _states(seq, 1)
    if storage == "projected":
        S2 = torch.func.vmap(lambda a, b: pn.PROJECTIONS["diagonal"](a, b[None], w))(S2, S1)
    st = pn.solve_p4_neural(n_modes=3, projection="diagonal", storage=storage, stored_states=[S1, S2], **KW)
    np.testing.assert_array_equal(st["lam"][2], seq["lam"][2])
    np.testing.assert_array_equal(st["shapes"][2], seq["shapes"][2])
    # 저장 단계의 λ는 준 상태의 Rayleigh 몫이다 — 사영 저장이면 보고값과 같고, 원시 저장의 모드 2는 사영 전 값이다.
    n_same = 2 if storage == "projected" else 1
    np.testing.assert_allclose(st["lam"][:n_same], seq["lam"][:n_same], rtol=1e-12)
    assert st["n_stored"] == 2 and seq["n_stored"] == 0
    assert st["history"][0] == [] and st["history"][1] == [] and len(st["history"][2]) > 0
    with pytest.raises(ValueError):                                  # 풀 단계가 남지 않는다
        pn.solve_p4_neural(n_modes=2, projection="diagonal", stored_states=[S1, S2], **KW)
    with pytest.raises(ValueError):                                  # 검사 격자는 망을 다시 재야 한다
        pn.solve_p4_neural(n_modes=3, projection="diagonal", stored_states=[S1, S2], check_n_per_block=8, **KW)


def test_p4_snapshot_hook_leaves_the_training_bitwise_unchanged():
    calls = []
    a = pn.solve_p4_neural(n_modes=2, projection="diagonal", **KW)
    b = pn.solve_p4_neural(n_modes=2, projection="diagonal", on_snapshot=lambda k, it, ens: calls.append((k, it)), **KW)
    np.testing.assert_array_equal(a["lam"], b["lam"])
    np.testing.assert_array_equal(a["shapes"], b["shapes"])
    assert calls == [(k, it) for k in (0, 1) for it in (0, 2, 4, 6)]


def test_continuation_runs_the_original_schedule_first_and_then_holds_the_rate():
    """이어 돌리기 — 원래 일정(iters)의 끝 상태를 비트 단위로 지나간 뒤 같은 최적화 상태로 고정 학습률을 쓴다."""
    base = pn.solve_p4_neural(n_modes=1, projection="diagonal", return_params=True, **KW)
    seen = {}

    def hook(k, it, ens):
        seen[it] = {k_: v.detach().clone() for k_, v in ens.params.items()}

    c = pn.solve_p4_neural(n_modes=1, projection="diagonal", continue_to=12, continue_lr=1e-3, on_snapshot=hook,
                           return_params=True, **KW)
    assert [h[0] for h in c["history"][0]] == [0, 2, 4, 6, 8, 10, 12] and sorted(seen) == [0, 2, 4, 6, 8, 10, 12]
    for k_, v in base["params"][0].items():
        np.testing.assert_array_equal(seen[6][k_].numpy(), v)        # 원래 예산의 끝 = 커밋된 경로의 끝
    for x, y in zip(base["history"][0], c["history"][0]):
        np.testing.assert_array_equal(x[2], y[2])
    assert any(not np.array_equal(c["params"][0][k_], v) for k_, v in base["params"][0].items())
    with pytest.raises(ValueError):
        pn.solve_p4_neural(n_modes=1, projection="diagonal", continue_to=4, continue_lr=1e-3, **KW)
    with pytest.raises(ValueError):
        pn.solve_p4_neural(n_modes=1, projection="diagonal", continue_to=12, **KW)      # 학습률을 안 정했다
