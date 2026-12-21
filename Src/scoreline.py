"""Absorbing game probabilities and simulated matches, with alternating servers."""

from math import comb
import streamlit as st
import numpy as np
import pandas as pd


def hold(p):
    q = 1 - p
    return p**4 * (1 + 4 * q + 10 * q * q) + 20 * p**3 * q**3 * p * p / (p * p + q * q)


def point_rates(a, b, c):
    def rate(x, y):
        return float(np.clip(x[c + "S"] - y[c + "R"] + 1 - x[c + "P"], 0.42, 0.82))

    return rate(a, b), rate(b, a)


def breaker(pa, pb, target):
    # Before a tie at target-1 both players have served target-1 points.
    n = target - 1
    x = np.arange(n + 1)
    coeff = np.array([comb(n, int(k)) for k in x])
    dist = np.convolve(
        coeff * pa**x * (1 - pa) ** (n - x), coeff * (1 - pb) ** x * pb ** (n - x)
    )
    sweep = pa * (1 - pb)
    return dist[target:].sum() + dist[n] * sweep / (sweep + (1 - pa) * pb)


@st.cache_data(show_spinner=False, max_entries=128)
def simulate(pa, pb, best, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    needed = best // 2 + 1
    arrays = np.zeros((7, n), dtype=int)
    a, b, g, h, total, breaks, ties = arrays
    server = rng.random(n) < 0.5
    ha, hb = hold(pa), hold(pb)
    t7, t10 = breaker(pa, pb, 7), breaker(pa, pb, 10)
    for _ in range(13 * best):
        active = (a < needed) & (b < needed)
        if not active.any():
            break
        tb = (g == 6) & (h == 6) & active
        win = np.where(server, ha, 1 - hb)
        win[tb] = np.where((a + b)[tb] == best - 1, t10, t7) if best == 5 else t7
        first = rng.random(n) < win
        breaks += active & ~tb & (first != server)
        ties += tb
        g += active & first
        h += active & ~first
        total += active
        server[active] = ~server[active]
        done = active & (((np.maximum(g, h) >= 6) & (abs(g - h) >= 2)) | tb)
        a += done & (g > h)
        b += done & (h > g)
        g[done] = h[done] = 0
    assert np.all(np.maximum(a, b) == needed)
    scores = {
        f"{i}–{j}": float(np.mean((a == i) & (b == j)))
        for k in range(needed)
        for i, j in [(needed, k), (k, needed)]
    }
    return (
        scores,
        float((a > b).mean()),
        float(total.mean()),
        float((ties > 0).mean()),
        float(breaks.mean()),
        float((a + b == best).mean()),
    )


def show_score(ctx, a, b, c, p):
    sa, sb = ctx["states"][a], ctx["states"][b]
    st.markdown("#### 盘分推演")
    fmt = st.radio("赛制", ["三盘两胜", "五盘三胜"], horizontal=True)
    pa, pb = point_rates(sa["skill"], sb["skill"], c)
    scores, win, games, tie, breaks, full = simulate(
        pa, pb, 3 if fmt == "三盘两胜" else 5
    )
    st.caption(
        f"比分按 {sa['name']} 在前、{sb['name']} 在后排列。独立推演给前者 {win:.1%}，与主预测相差 {100 * (win - p):+.1f} 个百分点。"
    )
    for k, v in sorted(scores.items(), key=lambda x: -x[1]):
        color = "#d7fc49" if k[0] > k[-1] else "#69e7d6"
        st.markdown(
            f'<div style="display:grid;grid-template-columns:50px 1fr 64px;align-items:center;gap:10px;font:bold 16px monospace"><span>{k}</span><div style="background:#214343;border-radius:8px"><div style="background:{color};height:10px;border-radius:8px;width:{100 * v}%"></div></div><span style="text-align:right">{v:.1%}</span></div>',
            unsafe_allow_html=True,
        )
    cols = st.columns(4)
    for col, key, value in zip(
        cols,
        ["预计总局数", "出现抢七", "打满全场", "预计破发"],
        [f"{games:.1f}", f"{tie:.1%}", f"{full:.1%}", f"{breaks:.1f}"],
    ):
        col.metric(key, value)
    with st.expander("从单分到比赛 · 模型假设"):
        st.write(
            f"按场地及整体发接球表现估计，双方发球得分率为 {pa:.1%} 和 {pb:.1%}，对应保发率 {hold(pa):.1%} 和 {hold(pb):.1%}。"
        )
        st.write(
            "用马尔可夫链计算含平分的保发概率，再随机决定首发方并模拟 10,000 场。6 比 6 抢七，五盘制决胜盘抢十。固定得分能力，不模拟退赛。该推演独立于主模型，历史验证见下表。"
        )
        from core import ROOT

        check = pd.read_csv(ROOT / "Data/score_validation.csv")
        st.dataframe(
            check.style.format({"盘分命中率": "{:.2%}", "胜负命中率": "{:.2%}"}),
            hide_index=True,
        )
        st.caption(
            "2026 年验证只使用 2024–2025 年统计。双方均须有历史记录，排除退赛、弃权及非标准比分，保留 2,520 / 2,875 场。每场模拟 2,000 次，取最常见盘分。"
        )
    return f"{fmt}，双方发球得分率估计 {pa:.1%} 和 {pb:.1%}，最常见模拟盘分 {max(scores, key=scores.get)}，抢七概率 {tie:.1%}。"
