"""논문의 그림 — 판정 파일과 같은 수를 그리는지, 여섯 장이 모두 만들어지는지."""
import json
import os

import pytest

pytest.importorskip("matplotlib")
from eigen_benchmark.render import figures as fg          # noqa: E402
from eigen_benchmark.render import figures_r1 as f1       # noqa: E402

D = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "_generated", "data", "paper2")


def test_small_r_figure_draws_the_counts_of_the_decision_file():
    c = json.load(open(os.path.join(D, "paperA_r1_stats.json"), encoding="utf-8"))["small_r"]["counts"]
    s = f1.small_r_series(D)
    assert sorted(s) == [1000, 4000, 20000]
    for b, v in s.items():
        want = [c[str(b)][a]["correct"] for a in sorted(c[str(b)], key=float) if float(a) <= 0.01]
        assert [round(50 * q[1]) for q in v] == want and all(q[2] <= q[1] <= q[3] for q in v)


def test_the_estimated_half_success_points_are_those_of_table_s33():
    """관측한 비율과 구별해 그리는 추정값 — 사후 분석 파일의 값과 같아야 하고, 격자의 성공률 0.5를 사이에 둔다."""
    t = json.load(open(os.path.join(D, "paperA_r1_posthoc.json"), encoding="utf-8"))["small_r"]["transition"]["correct"]
    h, s = f1.half_success_points(D), f1.small_r_series(D)
    assert h == {int(b): (v["r50"], *v["ci"]) for b, v in t.items()}
    for b, (r50, lo, hi) in h.items():
        assert lo < r50 < hi and min(q[1] for q in s[b] if q[0] < r50) >= 0.5 >= max(q[1] for q in s[b] if q[0] > r50)
    assert all("," not in lab for _, _, lab in (f1.BUDGET_STYLE[1000], f1.BUDGET_STYLE[4000]))          # 본문 표기: 네 자리 수에는 쉼표가 없다


def test_no_log_ticks_are_drawn_left_of_the_break(monkeypatch):
    """r = 0은 로그 축 밖에 따로 둔 점이다 — 점선 왼쪽에 로그 보조 눈금이 있으면 0이 10⁻⁵ 바로 아래 값처럼 읽힌다."""
    got = []
    monkeypatch.setattr(fg, "_save", lambda fig, outdir, name: got.append(fig) or name)
    f1.fig4_small_r(D)
    ax = got[0].axes[0]
    assert min(ax.xaxis.get_minorticklocs()) > 1e-5 and len(ax.xaxis.get_minorticklocs()) == 24


def test_revision_figures_render_and_leave_the_default_resolution_alone(tmp_path):
    before = fg.DPI
    out = f1.main(outdir=str(tmp_path), data_dir=D, dpi=60)
    assert set(out) == {f"fig{k}" for k in (2, 3, 4, 5, 6, 7)} and all(os.path.getsize(p) > 2000 for p in out.values())
    assert fg.DPI == before and sorted(os.listdir(tmp_path)) == sorted(os.path.basename(p) for p in out.values())
