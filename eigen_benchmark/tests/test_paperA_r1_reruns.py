"""재현 확인 드라이버 — 다시 학습한 기록을 커밋된 기록과 어떻게 견주는가(학습은 시드 둘, 몇 번 반복으로 배선만 본다)."""
import json
import os

import pytest

from eigen_benchmark.drivers import paperA_r1_reruns as rr


def _rec(arm, mode, seed, e, outcome="correct"):
    return {"arm": arm, "mode": mode, "seed": seed, "e_lam": e, "outcome": outcome}


def test_compare_counts_bits_classes_and_the_largest_difference():
    old = [_rec("x", 1, 0, 0.1), _rec("x", 1, 1, 0.2), _rec("x", 2, 0, 0.3, "spurious")]
    new = [_rec("x", 1, 0, 0.1), _rec("x", 1, 1, 0.2000000001), _rec("x", 2, 0, 0.3, "correct")]
    c = rr.compare(new, old)
    assert (c["n"], c["bit_identical"], c["same_class"]) == (3, 2, 2)
    assert c["max_difference"] == pytest.approx(1e-10, rel=1e-3)
    assert c["correct_recorded"] == {"1": 2, "2": 0} and c["correct_rerun"] == {"1": 2, "2": 1}


def test_compare_treats_two_failed_solves_as_equal_and_refuses_missing_records():
    nan = float("nan")
    assert rr.compare([_rec("x", 1, 0, nan, "non_converged")], [_rec("x", 1, 0, nan, "non_converged")])["bit_identical"] == 1
    with pytest.raises(ValueError):
        rr.compare([_rec("x", 1, 0, 0.1)], [_rec("y", 1, 0, 0.1)])


def test_every_arm_names_its_committed_records():
    """커밋된 기록이 실제로 있고, 갈래마다 50시드가 모두 들어 있다."""
    d = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "_generated", "data", "paper2")
    n = {"a": 7 * 3 * 50, "c": 3 * 50, "d": 6 * 50, "e": 6 * 50, "f": 4 * 3 * 50, "bf16_qr": 500, "bf16_chol": 500}
    assert set(rr.ARMS) == set(n)
    for k, v in n.items():
        assert len(rr.recorded(d, k)) == v, k


def test_a_short_run_goes_through_and_writes_its_manifest(tmp_path, monkeypatch):
    """(c)를 시드 둘로 두 번 돌리면 CPU에서는 비트까지 같다 — 첫 실행을 '커밋된 기록'으로 넣어 본다."""
    pytest.importorskip("torch")
    made = []
    monkeypatch.setattr(rr, "recorded", lambda d, k: made[0] if made else (_ for _ in ()).throw(FileNotFoundError))
    made.append(rr.train("c", n_seeds=2, iters=12, device="cpu")[0])
    out = rr.main(arms=("c",), outdir=str(tmp_path), n_seeds=2, iters=12, device="cpu")
    assert out["c"]["runs"][0]["bit_identical"] == out["c"]["runs"][0]["n"] == 6
    m = json.load(open(tmp_path / "manifest_p1_r1_reruns_c.json", encoding="utf-8"))
    assert m["driver"] == "paperA_r1_reruns.main" and "launch" in m
    assert len([x for x in open(tmp_path / "p1_r1_reruns_c_records.jsonl", encoding="utf-8")]) == 6


def test_the_random_feature_arm_is_recomputed_without_touching_the_committed_files():
    """(f)의 원래 드라이버는 표 파일을 고쳐 쓴다 — 확인은 임시 폴더에서만 한다."""
    d = rr.manifest.DEFAULT_OUTDIR
    before = {f: os.path.getmtime(os.path.join(d, f)) for f in ("p1_neural_mode_sweep.csv", "p1_neural_pielm_records.jsonl")}
    c = rr.compare(rr.train("f")[0], rr.recorded(d, "f"))
    assert c["n"] == c["same_class"] == 600
    assert before == {f: os.path.getmtime(os.path.join(d, f)) for f in before}
