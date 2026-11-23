"""TENNIS LAB — Streamlit 应用入口。

运行：
    ./.venv/bin/python -m streamlit run Src/app.py
"""
import sys
from pathlib import Path

import streamlit as st

# streamlit run 时脚本目录不一定在 sys.path 里，手动加上
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (CSS, FEATS, SURFACES, SURF_CN, build, flag, h2h_rate,
                  load_matches, train)
from views.landing import render_landing
from views.match import page_match
from views.players import page_players
from views.compare import page_compare
from views.odds import page_odds
from views.practice import page_practice
from views.landscape import page_landscape
from views.model import page_model

NAV = ["Match Lab", "Players", "Compare", "Odds Board", "Practice", "Landscape", "Model & Backtest"]


def main():
    st.set_page_config(page_title="ATP 比赛预测", page_icon="🎾", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    df = load_matches()

    qp = st.query_params
    in_app = (st.session_state.get("entered")
              or qp.get("app") == "1"
              or "player" in qp)
    if not in_app:
        render_landing(df)
        return

    st.markdown("""
    <div class="brandbar">
      <span class="mark">🎾</span>
      <span class="name">TENNIS<em>LAB</em></span>
      <span class="sub">ATP MATCH INTELLIGENCE</span>
    </div>
    """, unsafe_allow_html=True)

    feats, states, h2h = build(df)
    model, scaler = train(feats)
    ctx = {"df": df, "feats": feats, "states": states, "h2h": h2h,
           "model": model, "scaler": scaler}

    ids = sorted(states, key=lambda p: -states[p]["pts"])
    label = {p: f'{flag(states[p]["ioc"])} {states[p]["name"]}  (#{states[p]["rank"] or "—"})' for p in ids}

    want = qp.get("page")
    page = st.sidebar.radio("导航", NAV,
                            index=NAV.index(want) if want in NAV else 0,
                            label_visibility="collapsed")
    st.sidebar.caption(f"{len(df):,} 场 ATP · 2024–2026")
    with st.sidebar.expander("AI 设置（可选）"):
        base = st.text_input("API Base", value="https://api.openai.com/v1",
                             help="智谱填 https://open.bigmodel.cn/api/paas/v4")
        model_name = st.text_input("模型", value="gpt-4o-mini",
                                   help="智谱可用 glm-4-flash")
        key = st.text_input("API Key", type="password")
        if key:
            st.session_state["llm"] = {"base": base, "model": model_name, "key": key}
            st.success("已启用，Match Lab 里点「用 AI 重新生成」")
        else:
            st.caption("留空则使用内置离线解读。Key 只存在当前会话，不写入文件。")

    if st.sidebar.button("← 返回封面", use_container_width=True):
        st.session_state["entered"] = False
        st.query_params.clear()
        st.rerun()

    court = "Hard"
    if page in ("Match Lab", "Players"):
        c1, c2, c3 = st.columns([1.2, 1.2, 0.7])
        a = c1.selectbox("球员 A", ids, index=0, format_func=lambda p: label[p])
        b = c2.selectbox("球员 B", ids, index=1 if len(ids) > 1 else 0, format_func=lambda p: label[p])
        if page == "Match Lab":
            court = c3.radio("场地", SURFACES, format_func=lambda s: SURF_CN[s], horizontal=False)
    else:
        # 其他页面不需要顶部选择条：Compare 默认用当前排名最高的两人
        a = ids[0]
        b = ids[1] if len(ids) > 1 else ids[0]

    if a == b:
        st.warning("请选择两名不同的球员。")
        st.stop()

    form_a = form_b = fat_a = None
    even = False
    if page == "Match Lab":
        with st.expander("What-if 情景模拟 · 改条件看概率怎么变", expanded=True):
            w1, w2 = st.columns(2)
            sname_a = states[a]["name"].split()[-1]
            sname_b = states[b]["name"].split()[-1]
            form_a = w1.radio(f"{sname_a} 的状态", ["实际", "Hot (80%)", "Cold (20%)"], horizontal=True)
            form_b = w2.radio(f"{sname_b} 的状态", ["实际", "Hot (80%)", "Cold (20%)"], horizontal=True)
            fat_a = w1.radio(f"{sname_a} 的疲劳", ["实际", "Rested", "Tired (+4)"], horizontal=True)
            even = w2.checkbox("拉平排名积分")

    if page == "Match Lab":
        page_match(ctx, a, b, court, form_a, form_b, fat_a, even)
    elif page == "Players":
        page_players(ctx, a, b)
    elif page == "Compare":
        page_compare(ctx, a, b)
    elif page == "Odds Board":
        page_odds(ctx)
    elif page == "Practice":
        page_practice(ctx)
    elif page == "Landscape":
        page_landscape(ctx)
    else:
        page_model(ctx)

    rate, wa, wb = h2h_rate(h2h, a, b)
    st.caption(
        f"两人历史交手 {wa + wb} 次：{states[a]['name']} {wa} 胜、{states[b]['name']} {wb} 胜。"
        f"数据区间 {df['tourney_date'].min():%Y-%m-%d} ~ {df['tourney_date'].max():%Y-%m-%d}。"
    )


if __name__ == "__main__":
    main()
