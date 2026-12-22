"""Run after report_data.py. Set REPORT_FONT to a Chinese font family if needed."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "Outputs"
assets = ROOT / "Assets"
bg, fg, grid, lime, mint = "#092924", "#edfaf4", "#315448", "#d4fa61", "#89d8bd"
from matplotlib import font_manager

for path in Path("/System/Library/AssetsV2").glob("com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"):
    font_manager.fontManager.addfont(path)
plt.rcParams.update(
    {
        "font.family": os.getenv("REPORT_FONT", "PingFang HK"),
        "font.size": 13,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": fg,
        "ytick.color": fg,
        "figure.facecolor": bg,
        "axes.facecolor": bg,
        "axes.edgecolor": grid,
        "axes.unicode_minus": False,
    }
)


def canvas(title, subtitle, left=0.09, bottom=0.13):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.subplots_adjust(left=left, bottom=bottom, top=0.78, right=0.95)
    fig.text(0.045, 0.89, title, fontsize=23)
    fig.text(0.045, 0.815, subtitle, color=mint, fontsize=14)
    fig.text(0.95, 0.9, "TENNIS LAB", color=lime, ha="right", fontsize=15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid)
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    return fig, ax


def save(fig, name):
    fig.savefig(assets / (name + ".png"), dpi=170)
    plt.close(fig)


def seasons():
    dates = pd.concat(
        pd.read_csv(f, usecols=["tourney_date"])
        for directory in ("history", "raw")
        for f in (ROOT / "Data" / directory).glob("atp_matches_????.csv")
    )
    counts = (dates.tourney_date // 10000).value_counts().sort_index()
    fig, ax = canvas("每年有多少场比赛？", f"按赛事开始年份统计  /  共 {counts.sum():,} 场主表比赛，亮色为近期三个赛季")
    bars = ax.bar(counts.index, counts, color=[lime if y >= 2024 else mint for y in counts.index], width=0.63)
    ax.bar_label(bars, padding=5, fontsize=11)
    ax.set(ylim=(0, 3550), xticks=counts.index, xlim=(2009.4, 2026.6))
    ax.tick_params(axis="x", labelsize=11)
    save(fig, "annual-matches")


def models():
    table = pd.concat([pd.read_csv(out / "current_metrics.csv"), pd.read_csv(ROOT / "Data/style_backtest.csv")])
    t = table.pivot(index="模型", columns="年份", values="准确率").sort_values(2026)
    fig, ax = canvas(
        "八种方法的全场胜负准确率",
        "2025 年评估 2,862 场，2026 年评估 2,875 场。每一行对比同一方法在两个赛季的表现。",
        0.26,
    )
    for y, c, off in [(2025, mint, -0.15), (2026, lime, 0.15)]:
        for i, v in enumerate(t[y]):
            ax.scatter(
                v, i + off, color=c, s=58, marker="o" if y == 2026 else "s", label=str(y) + " 年" if not i else None
            )
            ax.text(v + 0.0012, i + off, f"{v:.2%}", va="center", color=c, fontsize=11)
    ax.set(yticks=range(len(t)), yticklabels=t.index, xlim=(0.62, 0.689), ylim=(-0.5, 7.6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(False)
    ax.grid(axis="x", color=grid)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    save(fig, "model-accuracy")


def calibration():
    data = pd.read_csv(out / "calibration.csv")
    fig, ax = canvas(
        "预测胜率与实际命中率有多接近？",
        "每个点代表一个信心区间。落在虚线下方，表示该组实际命中率低于模型给出的平均胜率。",
        0.12,
        0.18,
    )
    ax.plot([0.5, 1], [0.5, 1], ls="--", color=fg, lw=1.3, label="完全校准")
    for y, part in data.groupby("year"):
        ax.plot(
            part.confidence,
            part.accuracy,
            "o-" if y == 2026 else "s-",
            color=lime if y == 2026 else mint,
            label=f"{y} 年",
            ms=8,
        )
    ax.set(xlim=(0.5, 1), ylim=(0.5, 1), xlabel="组内平均预测胜率", ylabel="实际命中率")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(frameon=False)
    save(fig, "calibration")


def impact():
    t = pd.read_csv(out / "zverev_sinner_hard.csv").head(5).iloc[::-1]
    fig, ax = canvas(
        "哪些差异影响了兹维列夫的预计胜率？",
        f"硬地对阵辛纳  /  原胜率 {t.original.iloc[0]:.2%}  /  每次只消除一项差异，显示变化幅度最大的五项",
        0.15,
        0.19,
    )
    ax.axvline(0, color=fg, lw=1)
    for i, v in enumerate(t.delta_pp):
        c = lime if v > 0 else mint
        ax.barh(i, v, height=0.48, color=c)
        ax.text(v + np.sign(v) * 0.3, i, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", color=c)
    ax.set(yticks=range(5), yticklabels=t.feature, xlim=(-12, 12), xlabel="原胜率减去消除差异后的胜率（百分点）")
    ax.grid(False)
    save(fig, "feature-impact")


def prizes():
    values = np.sort(pd.read_csv(ROOT / "Data/prizes_20261214.csv")["合计"])
    y = np.r_[0, values.cumsum() / values.sum()]
    x = np.linspace(0, 1, len(y))
    gini = 1 - (y[1:] + y[:-1]).mean()
    fig, ax = canvas(
        "球员奖金如何分布？",
        f"按单打与双打合计奖金从低到高排序  /  {len(values):,} 条记录  /  基尼系数 {gini:.3f}",
        0.12,
        0.18,
    )
    ax.plot(x, x, ls="--", color=fg, label="完全平均分配")
    ax.fill_between(x, y, x, color=mint, alpha=0.1)
    ax.plot(x, y, color=lime, lw=3, label="奖金洛伦兹曲线")
    k = int(0.9 * len(values))
    ax.scatter(x[k], y[k], color=lime, s=65)
    ax.annotate(
        f"奖金最低的约 90% 合计占 {y[k]:.2%}",
        (x[k], y[k]),
        (0.44, 0.25),
        color=lime,
        arrowprops=dict(arrowstyle="->", color=lime),
    )
    ax.set(xlim=(0, 1.01), ylim=(-0.02, 1.02), xlabel="累计人数占比（从低到高）", ylabel="累计奖金占比")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(frameon=False)
    save(fig, "prize-lorenz")


if __name__ == "__main__":
    seasons()
    models()
    calibration()
    impact()
    prizes()
