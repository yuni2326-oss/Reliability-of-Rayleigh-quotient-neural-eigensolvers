"""논문의 12월 실험 표 — 보관 자료만으로 모든 표가 만들어지고, 그 수가 원자료의 기록과 같은지."""
import json
import os
import subprocess
import sys

import pytest

from eigen_benchmark.drivers import manifest
from eigen_benchmark.render import tables_r1 as tr

D = os.path.normpath(manifest.DEFAULT_OUTDIR)


def _records(name, **kw):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if all(r.get(k) == v for k, v in kw.items())]


@pytest.mark.parametrize("name", sorted(tr.ALL))
def test_every_table_is_built_from_the_archived_data(name):
    head, rows = tr.ALL[name]()
    assert rows and all(len(r) == len(head) for r in rows)
    assert all(isinstance(c, str) for r in rows for c in r)


def test_small_correlation_table_counts_the_seed_records():
    """표 7의 한 칸을 시드 기록에서 직접 센다 — CSV를 거치지 않는다."""
    rr = _records("p1_r1_small_r_records.jsonl", iters=4000, alpha=1e-3)
    assert len(rr) == 50
    line = next(r for r in tr.ALL["7"]()[1] if r[0] == "Diagonal" and r[1] == "10^{−3}")
    assert int(line[5].split()[0]) == sum(r["outcome"] == "correct" for r in rr)


def test_the_tertile_table_is_computed_from_the_seed_records():
    """P4 모드 3, 대각 규칙 — 원시 쌍의 결손으로 나눈 17·17·16시드. 결손이 큰 묶음일수록 원시 저장의 정답이 적다."""
    head, rows = tr.ALL["S38"]()
    assert [r[1] for r in rows] == ["17", "17", "16"]
    raw = _records("p4_raw_records.jsonl", arm=tr.DIAG, mode=3)
    pro = _records("p4_neural_arms_records.jsonl", arm=tr.DIAG, mode=3)
    assert sum(int(r[2]) for r in rows) == sum(r["outcome"] == "correct" for r in raw) == 19
    assert sum(int(r[3]) for r in rows) == sum(r["outcome"] == "correct" for r in pro) == 33
    assert sum(int(r[4]) for r in rows) == sum(r["outcome"] == "lower_mode_basin" for r in raw)
    assert [int(r[2]) for r in rows] == sorted((int(r[2]) for r in rows), reverse=True)
    assert rows[0][0] == "0.002–0.035" and rows[2][0] == "0.110–0.976"


def test_the_command_line_prints_every_table():
    out = subprocess.run([sys.executable, "-m", "eigen_benchmark.render.tables_r1"], capture_output=True, text=True, encoding="utf-8",
                         cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert out.returncode == 0, out.stderr[-800:]
    assert out.stdout.count("### ") == len(tr.ALL)
