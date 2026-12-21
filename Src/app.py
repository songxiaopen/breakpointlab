"""TENNIS LAB — Streamlit 应用入口。

运行：
    ./.venv/bin/python -m streamlit run Src/app.py
"""

import sys
from pathlib import Path

import streamlit as st

# streamlit run 时脚本目录不一定在 sys.path 里，手动加上
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (
    CSS,
    FEATS,
    SURFACES,
    SURF_CN,
    build,
    flag,
    h2h_rate,
    load_matches,
    train,
    train_baseline,
)
from court_theme import masthead, style
from skills_tennis import attach, rankings
from views.extras import tournament, challenge, feedback
from views.landing import render_landing
from views.match import page_match
from views.players import page_players
from views.compare import page_compare
from views.odds import page_odds
from views.practice import page_practice
from views.landscape import page_landscape
from views.model import page_model
from views.advanced import diagnostics, panel

NAV = [
    "Match Lab",
    "Slam Lab",
    "AI Coach",
    "Players",
    "Compare",
    "Odds Board",
    "Practice",
    "Landscape",
    "Model & Backtest",
]


def main():
    st.set_page_config(
        page_title="TENNIS LAB · ATP 比赛预测", page_icon="🎾", layout="wide"
    )
    st.markdown(CSS, unsafe_allow_html=True)

    style()
    df = load_matches()

    qp = st.query_params
    in_app = st.session_state.get("entered") or qp.get("app") == "1" or "player" in qp
    if not in_app:
        render_landing(df)
        return

    st.sidebar.markdown(
        '<div class="club">TENNIS LAB<small>ATP　 /　 COURT GUIDE</small></div>',
        unsafe_allow_html=True,
    )

    feats, states, h2h = build(df)
    model, scaler = train(feats)
    model_b, scaler_b = train_baseline(feats)
    ctx = {
        "df": df,
        "feats": feats,
        "states": states,
        "h2h": h2h,
        "model": model,
        "scaler": scaler,
        "model_b": model_b,
        "scaler_b": scaler_b,
    }

    ids = rankings(states)
    label = {
        p: f"{flag(states[p]['ioc'])} {states[p]['name']}  (#{states[p]['listed'] or '—'})"
        for p in ids
    }

    want = qp.get("page")
    page = st.sidebar.radio(
        "导航",
        NAV,
        index=NAV.index(want) if want in NAV else 0,
        label_visibility="collapsed",
    )
    masthead(page)
    st.sidebar.caption(f"{len(df):,} 场近期比赛 · 2024–2026 | 长期预测自 2010 年起")
    st.sidebar.caption(
        "排名 · ESPN 2026-12-17 前 150 名快照，未匹配显示 —。预测特征仍按比赛记录计算。"
    )
    feedback()
    with st.sidebar.expander("AI 设置（可选）"):
        base = st.text_input(
            "API Base",
            value="https://api.openai.com/v1",
            help="智谱填 https://open.bigmodel.cn/api/paas/v4",
        )
        model_name = st.text_input(
            "模型", value="gpt-4o-mini", help="智谱可用 glm-4-flash"
        )
        key = st.text_input("API Key", type="password")
        import os

        st.session_state.pop("llm", None)
        if key:
            st.session_state["llm"] = {"base": base, "model": model_name, "key": key}
            st.success("已启用，Match Lab 里点「用 AI 重新生成」")
        elif os.getenv("OPENAI_API_KEY"):
            st.session_state["llm"] = {
                "base": "https://api.openai.com/v1",
                "model": "gpt-4o-mini",
                "key": os.environ["OPENAI_API_KEY"],
            }
            st.caption("已配置服务端解读。")
        else:
            st.caption("留空则使用内置离线解读。Key 只存在当前会话，不写入文件。")

    if st.sidebar.button("← 返回封面", use_container_width=True):
        st.session_state["entered"] = False
        st.query_params.clear()
        st.rerun()

    court = "Hard"
    if page in ("Players", "Match Lab", "Slam Lab", "AI Coach"):
        attach(ctx)
    if page == "AI Coach":
        from views.coach import coach

        coach(ctx, ids, label)
        return
    if page == "Slam Lab":
        tournament(ctx, ids, label)
        return
    if page == "Practice":
        if st.radio("练习模式", ["挑战 AI", "原版模拟"], horizontal=True) == "挑战 AI":
            challenge()
        else:
            page_practice(ctx)
        return
    if page == "Players":
        page_players(ctx, ids, label)
        return
    if page in ("Match Lab", "Compare"):
        if page == "Match Lab":
            c1, c2, c3 = st.columns([1.2, 1.2, 0.7])
        else:
            c1, c2 = st.columns(2)
        a = c1.selectbox("球员 A", ids, index=0, format_func=lambda p: label[p])
        b = c2.selectbox(
            "球员 B",
            ids,
            index=1 if len(ids) > 1 else 0,
            format_func=lambda p: label[p],
        )
        if page == "Match Lab":
            court = c3.radio(
                "场地", SURFACES, format_func=lambda s: SURF_CN[s], horizontal=False
            )
    else:
        a = ids[0]
        b = ids[1] if len(ids) > 1 else ids[0]

    if a == b:
        st.warning("请选择两名不同的球员。")
        st.stop()

    form_a = form_b = fat_a = None
    even = False
    if page == "Match Lab":
        mode = st.radio(
            "预测方案", ["长期模型 · 2010–2026", "原有模型与情景模拟"], horizontal=True
        )
        if mode.startswith("长期"):
            panel(ctx, a, b, court)
            return
        with st.expander("What-if 情景模拟 · 改条件看概率怎么变", expanded=True):
            w1, w2 = st.columns(2)
            sname_a = states[a]["name"].split()[-1]
            sname_b = states[b]["name"].split()[-1]
            form_a = w1.radio(
                f"{sname_a} 的状态",
                ["实际", "Hot (80%)", "Cold (20%)"],
                horizontal=True,
            )
            form_b = w2.radio(
                f"{sname_b} 的状态",
                ["实际", "Hot (80%)", "Cold (20%)"],
                horizontal=True,
            )
            fat_a = w1.radio(
                f"{sname_a} 近 14 天场次",
                ["实际", "少 4 场", "多 4 场"],
                horizontal=True,
            )
            even = w2.checkbox("拉平排名积分")
            st.caption("近 14 天场次按赛事起始日估算，场次与胜率的关联不能解释为因果。")

    if page == "Match Lab":
        page_match(ctx, a, b, court, form_a, form_b, fat_a, even)
    elif page == "Compare":
        page_compare(ctx, a, b)
    elif page == "Odds Board":
        page_odds(ctx)
    elif page == "Landscape":
        page_landscape(ctx)
    else:
        diagnostics()
        page_model(ctx)

    rate, wa, wb = h2h_rate(h2h, a, b)
    st.caption(
        f"两人历史交手 {wa + wb} 次：{states[a]['name']} {wa} 胜、{states[b]['name']} {wb} 胜。"
        f"数据区间 {df['tourney_date'].min():%Y-%m-%d} ~ {df['tourney_date'].max():%Y-%m-%d}。"
    )


if __name__ == "__main__":
    main()
