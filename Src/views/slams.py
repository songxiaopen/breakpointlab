from html import escape
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scoreline import simulate, point_rates
from core import ROOT

AWARDS = {
    "澳网": (
        "AUD",
        [150000, 225000, 327750, 480000, 750000, 1250000, 2150000, 4150000],
        "https://ausopen.com/articles/news/australian-open-announces-record-1115-million-prize-pool",
    ),
    "法网": (
        "EUR",
        [87000, 130000, 187000, 285000, 470000, 750000, 1400000, 2800000],
        "https://www.atptour.com/en/news/roland-garros-2026-prize-money",
    ),
    "温网": (
        "GBP",
        [80000, 126000, 185000, 300000, 480000, 900000, 1800000, 3600000],
        "https://content.wimbledon.com/is/content/AELTC/aeltc/wimbledon/live-site/guest/pdfs/The%20Championships%202026_Prize%20Money.pdf",
    ),
    "美网": (
        "USD",
        [140000, 190000, 290000, 480000, 780000, 1450000, 2800000, 5500000],
        "https://www.usopen.org/en_US/visit/prize_money.html",
    ),
}
SURFACES = {"澳网": "Hard", "法网": "Clay", "温网": "Grass", "美网": "Hard"}
STAGES = ["128 强", "64 强", "32 强", "16 强", "八强", "四强", "亚军", "冠军"]


def payout(event, odds):
    code, amounts, _ = AWARDS[event]
    weights = -np.diff(np.r_[1.0, odds, 0.0])
    assert np.min(weights) >= -1e-9 and np.isclose(weights.sum(), 1)
    amounts = np.array(amounts[-len(weights) :])
    mean = float(sum(weights * amounts))
    sd = float(np.sqrt(sum(weights * (amounts - mean) ** 2)))
    median = amounts[np.searchsorted(weights.cumsum(), 0.5)]
    return (
        code,
        mean,
        sd,
        int(median),
        pd.DataFrame(
            {
                "最终成绩": STAGES[-len(weights) :],
                "概率": weights,
                "奖金": amounts,
                "期望贡献": weights * amounts,
            }
        ),
    )


def tree(ctx, event, order, path, matrix):
    names = [ctx["states"][i]["name"] for i in order]
    st.subheader("晋级树 · 第一次模拟")
    st.caption(
        "亮色标记本次模拟晋级者。点选任意对阵查看双模胜率、综合评分与独立五盘模拟。窄屏可左右滑动。"
    )
    starts = list(range(len(path) - 4, -1, -1))
    start = st.selectbox(
        "从哪轮开始",
        starts,
        format_func=lambda x: (
            f"{len(path[x])} 强 → {len(path[x]) // 8} 强"
            if len(path[x]) > 8
            else "八强 → 冠军"
        ),
    )
    groups = len(path[start]) // 8
    group = 0
    if groups > 1:
        group = st.selectbox(
            "签表分区",
            range(groups),
            format_func=lambda x: (
                f"第 {x + 1} 区 · {names[path[start][x * 8]]} 等 8 人"
            ),
        )
    cells = []
    details = []
    for col in range(3):
        rd = start + col
        size = 4 >> col
        step = 344 / size
        cells.append(
            f'<b style="left:{col * 218}px">{len(path[rd])} 进 {len(path[rd]) // 2}</b>'
        )
        for k in range(size):
            pos = group * size + k
            a, b = map(int, path[rd][2 * pos : 2 * pos + 2])
            winner = int(path[rd + 1][pos])
            x, y = col * 218, 26 + step * (k + 0.5) - 32

            def line(j):
                name = escape(names[j])
                return f'<span class="{"won" if j == winner else ""}">{name}</span>'

            cells.append(
                f'<button data-i="{len(details)}" style="left:{x}px;top:{y}px">{line(a)}{line(b)}</button>'
            )
            if col < 2 and k % 2 == 0:
                cells.append(
                    f'<i style="left:{x + 190}px;top:{y + 32}px;height:{step}px"></i>'
                )
            sa, sb = [ctx["states"][order[j]]["skill"] for j in (a, b)]
            scores = simulate(*point_rates(sa, sb, SURFACES[event]), 5)[0]
            best = max(scores, key=scores.get)
            details.append(
                f"<section><strong>{escape(names[a])}　{matrix[a, b]:.1%}　 /　{escape(names[b])}　{matrix[b, a]:.1%}</strong><p>OVR　{sa['ovr']} vs {sb['ovr']}　 ·　最常见盘分 {best}（{scores[best]:.1%}）</p></section>"
            )
    components.html(
        """<style>*{box-sizing:border-box}body{margin:0;font:14px system-ui;color:#dcf5f1}main{overflow:auto}article{position:relative;height:380px;min-width:628px}b,i,button{position:absolute}b{color:#91bbb3;top:3px}button{width:190px;height:64px;border:1px solid #41605e;background:#122e32;color:#acbeba;text-align:left;border-radius:9px;cursor:pointer;padding:4px 10px}button.active,button:hover{border-color:#d7fc49;background:#21483e}span{display:block;line-height:25px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.won,strong{color:#d7fc49;font-weight:750}i{border:1px solid #649486;border-left:none;width:14px}i:after{content:'';position:absolute;border-top:1px solid #649486;left:13px;top:50%;width:15px}section{padding:12px;background:#143633;border-radius:10px;line-height:1.5}p{margin:5px 0}</style><main><article>"""
        + "".join(cells)
        + "</article></main>"
        + "".join(details)
        + """<script>const buttons=document.querySelectorAll('button'),sections=document.querySelectorAll('section');function pick(i){buttons.forEach((b,k)=>{b.classList.toggle('active',k==i);b.setAttribute('aria-pressed',k==i)});sections.forEach((s,k)=>s.hidden=k!=i)}buttons.forEach(b=>b.onclick=()=>pick(b.dataset.i));pick(6)</script>""",
        height=525,
        scrolling=True,
    )


def result_panel(ctx, event, focus, order, odds, path, matrix):
    names = [ctx["states"][i]["name"] for i in order]
    table = pd.DataFrame(
        odds[:, -4:], columns=["八强", "四强", "决赛", "夺冠"], index=names
    )
    st.subheader(f"{event} · {names[order.index(focus)]}")
    f = order.index(focus)
    for col, (k, v) in zip(st.columns(4), table.iloc[f].items()):
        col.metric(k, f"{v:.1%}")
    st.caption(
        "每轮使用双模融合胜率，未调整赛中疲劳、伤病和赛制。树状图仅展示一次抽样路径。"
    )
    tab1, tab2, tab3 = st.tabs(["晋级签表", "预期奖金", "夺冠全榜"])
    with tab1:
        tree(ctx, event, order, path, matrix)
    with tab2:
        view = st.selectbox(
            "查看签表内的球员",
            order,
            index=f,
            format_func=lambda i: ctx["states"][i]["name"],
        )
        code, mean, sd, median, dist = payout(event, odds[order.index(view)])
        st.subheader(f"奖金分布 · {code}")
        for col, k, v in zip(
            st.columns(3), ["期望奖金", "中位数", "标准差"], [mean, median, sd]
        ):
            col.metric(k, f"{v:,.0f}")
        st.bar_chart(
            dist.set_index("最终成绩")["概率"].mul(100).rename("概率 %"),
            horizontal=True,
            sort=False,
            color="#9dda68",
        )
        st.dataframe(
            dist.style.format(
                {"概率": "{:.2%}", "奖金": "{:,.0f}", "期望贡献": "{:,.0f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"[2026 {event}奖金来源]({AWARDS[event][2]}) · 条件为已经进入 {len(order)} 强。各轮止步概率乘对应奖金再求和，不重复累加。未扣税费与参赛成本。"
        )
        st.download_button(
            "下载奖金分布",
            dist.to_csv(index=False).encode("utf-8-sig"),
            f"{event}_{view}_{code}.csv",
        )
    with tab3:
        table["预期奖金 " + AWARDS[event][0]] = [
            round(payout(event, row)[1]) for row in odds
        ]
        st.dataframe(
            table.sort_values("夺冠", ascending=False).style.format(
                {k: "{:.2%}" for k in table.columns[:4]}
            ),
            width="stretch",
        )
