"""논문의 그림을 투고 해상도로 — CSV·npz → PNG. 계산은 하지 않는다.

새 그림은 4번(저장 상관과 예산) 하나다. 나머지(2, 3, 5–7)는 `figures`와 같은 자료를 투고 해상도로 다시 그린 것으로, 코드 이름을 읽을 수
있는 이름으로 바꾸고 그림 안 제목은 캡션으로 옮겼다. 파일과 함수의 번호는 초안의 번호다 — 논문에서는 3번이 그림 2, 4번이 그림 3이고,
2·5·6·7번은 보충 그림 S4·S1·S3·S2다.

    python -m eigen_benchmark.render.figures_r1
"""
from __future__ import annotations

import os

import numpy as np

from .. import metrics as mt
from ..drivers import manifest
from . import figures as fg
from .figures import DATA_DIR, FIG_DIR, plt

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BUDGET_STYLE = {1000: ("#84b9f3", "o", "1000 iterations"), 4000: ("#257de0", "s", "4000"), 20000: ("#0e3d7e", "^", "20,000")}   # 예산은 순서가 있는 값 — 한 색의 단계
R_STYLE = {0.0003: ("#f5a070", "3 × 10$^{-4}$", (15.4, 0.035)), 0.001: ("#f47230", "10$^{-3}$", (14.9, 0.31)),           # 색(순서), 이름, 이름표 자리
           0.003: ("#b84a12", "3 × 10$^{-3}$", (9.4, 0.60)), 0.01: ("#6f2c0a", "10$^{-2}$", (1.2, 0.94))}
ARM = {"(a′)": ("(a′) Diagonal subtraction", "#257de0", "o"), "(b)": ("(b) Gram-based projection", "#f47230", "s"),
       "(b′)": ("(b′) Weighted MGS", "#00b894", "^"), "(c)": ("(c) Curriculum", "#f2a600", "D"),
       "(d)": ("(d) Separate networks + Galerkin", "#ee7fac", "v"), "(e)": ("(e) Shared-trunk trace", "#008a17", "P")}


def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def small_r_series(data_dir: str = DATA_DIR) -> dict:
    """예산 → [(r, 성공 비율, Wilson 하한, 상한)] — 표 7과 같은 CSV에서 읽는다."""
    out = {}
    for r in manifest.read_csv(os.path.join(data_dir, "p1_r1_small_r.csv")):
        b, k, n = int(r["budget"]), int(r["correct"]), int(r["n"])
        if float(r["alpha"]) <= 0.01:
            out.setdefault(b, []).append((float(r["r"]), k / n, *mt.wilson(k, n)))
    return {b: sorted(v) for b, v in out.items()}


def half_success_points(data_dir: str = DATA_DIR) -> dict:
    """예산 → (성공률이 절반인 상관의 추정값, 95 % 부트스트랩 하한, 상한) — 표 S33의 첫 줄."""
    import json
    with open(os.path.join(data_dir, "paperA_r1_posthoc.json"), encoding="utf-8") as f:
        t = json.load(f)["small_r"]["transition"]["correct"]
    return {int(b): (float(v["r50"]), *map(float, v["ci"])) for b, v in t.items()}


def fig4_small_r(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """(a) 저장 상관에 따른 모드 3 성공률, 예산별 — 빈 마름모는 절반 성공점의 추정값. (b) 20,000회 학습 중 저장 공간에 든 실행(f ≥ 1/2)의 비율.

    (a)에서 한 예산의 기호는 모두 같은 비율(±9 %)만큼 옆으로 옮겨 겹치지 않게 한다 — 추정값도 같이 옮긴다."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.25), gridspec_kw={"wspace": 0.3})
    half = half_success_points(data_dir)
    zero = 3.2e-6                                                    # r = 0은 로그 축에 없으므로 왼쪽 끝에 따로 둔다
    for j, (b, v) in enumerate(sorted(small_r_series(data_dir).items())):
        col, mk, lab = BUDGET_STYLE[b]
        x = np.array([zero if q[0] == 0 else q[0] for q in v]) * 1.09 ** (j - 1)
        p, lo, hi = (np.array([q[i] for q in v]) for i in (1, 2, 3))
        ax.errorbar(x[1:], p[1:], yerr=[p[1:] - lo[1:], hi[1:] - p[1:]], color=col, marker=mk, ms=5, lw=1.6, capsize=2, elinewidth=1, label=lab, zorder=3 + j)
        ax.errorbar(x[:1], p[:1], yerr=[p[:1] - lo[:1], hi[:1] - p[:1]], color=col, marker=mk, ms=5, lw=0, capsize=2, elinewidth=1, zorder=3 + j)
        m, a, b_ = (q * 1.09 ** (j - 1) for q in half[b])
        ax.errorbar([m], [0.5], xerr=[[m - a], [b_ - m]], color=col, marker="D", ms=5, mfc="white", mew=1.2, lw=0, capsize=2.5, elinewidth=1.3, zorder=8 + j)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.plot([], [], color=INK2, marker="D", ms=5, mfc="white", mew=1.2, lw=0, label="Estimated 50% point")
    ax.set_xscale("log")
    ax.set_xlim(2e-6, 1.7e-2)
    ax.set_xticks([zero, 1e-5, 1e-4, 1e-3, 1e-2])
    ax.set_xticklabels(["0", "10$^{-5}$", "10$^{-4}$", "10$^{-3}$", "10$^{-2}$"])
    ax.set_xticks([m * 10.0 ** e for e in (-5, -4, -3) for m in range(2, 10)], minor=True)       # 점선 왼쪽은 로그 축이 아니다
    ax.axvline(5.6e-6, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("Stored-mode correlation $r$", color=INK, fontsize=9)
    ax.set_ylabel("Fraction of correct mode-3 runs", color=INK, fontsize=9)
    h, lab = ax.get_legend_handles_labels()
    k = lab.index("Estimated 50% point")
    ax.legend([*h[:k], *h[k + 1:], h[k]], [*lab[:k], *lab[k + 1:], lab[k]], fontsize=7.5, loc="lower left", bbox_to_anchor=(0.115, 0.0), handlelength=1.6, frameon=False,
              labelcolor=INK)
    ax.set_title("(a)", loc="left", fontsize=9, color=INK)
    _axes(ax)

    z = np.load(os.path.join(data_dir, "p1_r1_small_r_traj.npz"))
    for a, (col, lab, (tx, ty)) in R_STYLE.items():
        it, frac = z[f"it_B20000_a{a:g}"], z[f"frac_B20000_a{a:g}"]
        bx.plot(it / 1000, (frac >= 0.5).mean(axis=1), color=col, lw=1.8)                 # f ≥ 1/2는 rA ≥ 1과 같은 말이다
        bx.annotate(f"$r$ = {lab}", xy=(tx, ty), fontsize=7.5, color=INK, va="center")
    bx.set_xlim(0, 20)
    bx.set_ylim(-0.04, 1.04)
    bx.set_xticks(range(0, 21, 5))
    bx.set_xlabel("Iterations (thousands)", color=INK, fontsize=9)
    bx.set_ylabel("Fraction of runs in the stored span", color=INK, fontsize=9)
    bx.set_title("(b)", loc="left", fontsize=9, color=INK)
    _axes(bx)
    return fg._save(fig, outdir, "r1_fig4_small_r.png")


def fig3_mode_reliability(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """그림 3 — 자료는 `figures.fig2_mode_reliability`와 같고, 범례를 축 아래로 옮겨 0 근처의 점을 가리지 않는다."""
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    series = fg._reliability_series(data_dir)
    deepest = max(max(v["mode"]) for v in series.values())
    ax.axvspan(fg.PRESPECIFIED_MODES + 0.5, deepest + 0.5, color="#f3f3f3", zorder=0, lw=0)
    for j, (label, v) in enumerate(series.items()):
        name, col, mk = ARM[label.split(" ")[0]]
        x = np.array(v["mode"], float) + 0.05 * (j - 2.5)
        p, lo, hi = (np.array(v[k]) for k in ("p", "lo", "hi"))
        ax.errorbar(x, p, yerr=[p - lo, hi - p], marker=mk, capsize=2, lw=1.6, ms=5, elinewidth=0.9, color=col, label=name)
    ax.annotate("Primary grid", xy=(fg.PRESPECIFIED_MODES + 0.35, 1.045), ha="right", fontsize=7.5, color=INK2)
    ax.annotate("Post hoc extension", xy=(fg.PRESPECIFIED_MODES + 0.65, 1.045), ha="left", fontsize=7.5, color=INK2)
    ax.set_xlabel("Target mode", color=INK, fontsize=9)
    ax.set_ylabel("Fraction of correct runs", color=INK, fontsize=9)
    ax.set_ylim(-0.04, 1.09)
    ax.set_xlim(0.5, deepest + 0.5)
    ax.set_xticks(range(1, deepest + 1))
    _axes(ax)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, labelcolor=INK)
    return fg._save(fig, outdir, "r1_fig3_mode_reliability.png")


SMOOTH = ("monomial_raw", "monomial_orthonormalized", "shifted_legendre", "integrated_legendre", "chebyshev")


def _series(rows, basis, y, x="n_dof"):
    v = sorted((int(r[x]), float(r[y])) for r in rows if str(r["basis"]) == basis and r.get(y) not in (None, "") and np.isfinite(float(r[y])))
    return np.array([q[0] for q in v]), np.array([q[1] for q in v])


def fig2_error_vs_dof(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """P3(k̂ = 100)의 기저별 모드 1 오차. 매끄러운 다항 기저 다섯은 같은 바닥에 겹치므로 한 선으로 그린다."""
    rows = [r for r in manifest.read_csv(os.path.join(data_dir, "p3_basis_study.csv")) if float(r["k_hat"]) == 100.0]
    floor = np.concatenate([_series(rows, b, "e_lam_mode1")[1] for b in SMOOTH])
    if np.ptp(floor) > 1e-3 * floor.max():
        raise ValueError("매끄러운 기저들이 겹치지 않는다 — 따로 그려야 한다")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.loglog(*_series(rows, "shifted_legendre", "e_lam_mode1"), color="#8c8c8c", marker="D", ms=5, lw=1.8, label="Globally smooth polynomials (five bases)")
    for b, lab, col, mk in (("bspline_C0", "$C^0$ cubic B-splines", "#257de0", "o"), ("enriched_split", "Enriched split-domain basis", "#f47230", "s"),
                            ("enriched_split_orthonormalized", "Enriched split-domain basis, orthonormalized", "#00b894", "^")):
        ax.loglog(*_series(rows, b, "e_lam_mode1"), color=col, marker=mk, ms=5.5, lw=1.8, label=lab)
    x, y = _series(rows, "hermite_fem_split_rotation", "e_lam_mode1")
    ax.loglog(x[:1], y[:1], color="#ee7fac", marker="P", ms=8, lw=0, label="Split-rotation Hermite FEM")
    ax.set_xticks([8, 12, 16, 24, 40, 80])
    ax.set_xticklabels(["8", "12", "16", "24", "40", "80"])
    ax.minorticks_off()
    ax.set_ylim(3e-13, 0.3)
    ax.set_xlabel("Degrees of freedom", color=INK, fontsize=9)
    ax.set_ylabel(r"Relative eigenvalue error $e_\lambda$ of mode 1", color=INK, fontsize=9)
    _axes(ax)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, labelcolor=INK)
    return fg._save(fig, outdir, "r1_fig2_error_vs_dof.png")


def fig5_conditioning(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """P1의 변환 연산자 조건수. Cholesky가 실패한 원시 단항식은 κ₂(M) 자리에 ×로 적는다."""
    rows = manifest.read_csv(os.path.join(data_dir, "p1_conditioning.csv"))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for b, lab, col, mk, ms in (("chebyshev", "Chebyshev", "#f2a600", "D", 8), ("integrated_legendre", "Integrated Legendre", "#ee7fac", "v", 6.5),
                                ("shifted_legendre", "Shifted Legendre", "#00b894", "^", 5), ("monomial_orthonormalized", "Monomials, orthonormalized", "#f47230", "s", 3.5),
                                ("bspline_p3", "Cubic B-splines", "#257de0", "o", 5.5), ("monomial_raw", "Raw monomials", INK, "P", 4)):
        x, y = _series(rows, b, "kappa_A_transformed")
        ax.semilogy(x, y, color=col, marker=mk, ms=ms, lw=1.6, label=lab)
    bad = [(int(r["n_dof"]), float(r["kappa_M_raw"])) for r in rows if str(r["cholesky_ok"]) != "True"]
    ax.scatter(*zip(*bad), marker="x", s=45, color=INK, lw=1.8, zorder=5, label=r"Cholesky failure, at $\kappa_2(M)$")
    ax.set_xticks(range(4, 25, 4))
    ax.set_xlabel("Degrees of freedom", color=INK, fontsize=9)
    ax.set_ylabel(r"$\kappa_2$ of the transformed operator", color=INK, fontsize=9)
    _axes(ax)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, labelcolor=INK)
    return fg._save(fig, outdir, "r1_fig5_conditioning.png")


def fig6_rank(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """(a) 학습 기저의 수치 랭크와 명목 크기, (b) 쌍 상관의 크기 — 벌점 없는 16시드."""
    rows = [r for r in manifest.read_csv(os.path.join(data_dir, "p1_neural_collinearity.csv")) if float(r["w_orth"]) == 0.0]
    arms = (("d_neural_basis_galerkin(M=9)", "(d) Separate networks", "#257de0"), ("e_simultaneous_subspace", "(e) Shared trunk", "#f47230"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.28})
    for j, (arm, lab, col) in enumerate(arms):
        g = [r for r in rows if r["arm"] == arm]
        v = [np.mean([float(r[k]) for r in g]) for k in ("corr_rank_1e12", "rank_1e12")]
        ax.bar(np.arange(2) + 0.36 * (j - 0.5), v, width=0.33, color=col, label=lab)
        nb = int(g[0]["n_basis"])
        ax.axhline(nb, color=col, lw=1.2, ls=":")
        ax.annotate(f"Nominal size {nb}", xy=(1.42, nb + 0.12), ha="right", fontsize=7.5, color=INK2)
        bx.hist([float(r["offdiag_ratio"]) for r in g], bins=np.linspace(0.6, 1.0, 17), color=col, alpha=0.75, edgecolor="white", lw=0.8, label=lab)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Correlation matrix", "Mass matrix"])
    ax.set_ylim(0, 10)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Numerical rank at $10^{-12}$ (mean)", color=INK, fontsize=9)
    ax.set_title("(a)", loc="left", fontsize=9, color=INK)
    bx.set_xlabel(r"Off-diagonal correlation ratio $\Sigma\rho^2/(M^2-M)$", color=INK, fontsize=9)
    bx.set_ylabel("Number of seeds", color=INK, fontsize=9)
    bx.set_title("(b)", loc="left", fontsize=9, color=INK)
    bx.legend(fontsize=7.5, loc="upper left", frameon=False, labelcolor=INK)
    for q in (ax, bx):
        _axes(q)
    ax.grid(axis="x", visible=False)
    return fg._save(fig, outdir, "r1_fig6_rank.png")


def fig7_accuracy_cost(data_dir: str = DATA_DIR, outdir: str = FIG_DIR) -> str:
    """P1 모드 1의 정확도와 시도당 시간 — 세 계열과 Pareto 전선."""
    rows = [r for r in manifest.read_csv(os.path.join(data_dir, "p1_classical_vs_neural.csv"))
            if int(r["mode"]) == 1 and float(r["p_correct"]) > 0 and np.isfinite(float(r["e_lam"])) and float(r["e_lam"]) > 0]
    front = sorted((float(r["seconds_per_attempt"]), float(r["e_lam"])) for r in manifest.read_csv(os.path.join(data_dir, "p1_pareto.csv")) if int(r["pareto_mode"]) == 1)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(*zip(*front), color=INK2, lw=1.2, ls="--", label="Pareto front", zorder=2)
    for fam, lab, col, mk in (("classical", "Classical bases", "#257de0", "o"), ("neural_randfeat", "Random features, no training", "#f47230", "s"),
                              ("neural_gradient", "Gradient-trained networks", "#00b894", "^")):
        g = [(float(r["seconds_per_attempt"]), float(r["e_lam"])) for r in rows if r["family"] == fam]
        ax.scatter(*zip(*g), marker=mk, s=34, color=col, edgecolor="white", lw=0.6, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wall-clock time per attempt [s]", color=INK, fontsize=9)
    ax.set_ylabel(r"Relative eigenvalue error $e_\lambda$ of mode 1", color=INK, fontsize=9)
    _axes(ax)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, labelcolor=INK)
    return fg._save(fig, outdir, "r1_fig7_accuracy_cost.png")


def main(outdir: str = FIG_DIR, data_dir: str = DATA_DIR, dpi: int = 600) -> dict:
    """그림 2–7을 투고 해상도로 만든다(그림 1은 자료에서 나오지 않는 개념도라 여기서 만들지 않는다)."""
    old, fg.DPI = fg.DPI, int(dpi)
    try:
        return {f"fig{n}": fn(data_dir, outdir) for n, fn in ((2, fig2_error_vs_dof), (3, fig3_mode_reliability), (4, fig4_small_r), (5, fig5_conditioning),
                                                             (6, fig6_rank), (7, fig7_accuracy_cost))}
    finally:
        fg.DPI = old


if __name__ == "__main__":
    print(main())
