import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_practice(ctx):
    feats, model, scaler = ctx["feats"], ctx["model"], ctx["scaler"]
    pool = feats[feats["split"].isin(["back", "oos"])].reset_index(drop=True)

    ss = st.session_state
    ss.setdefault("quiz_total", 0)
    ss.setdefault("quiz_hit", 0)
    ss.setdefault("quiz_picked", None)
    ss.setdefault("quiz_i", None)
    ss.setdefault("bank", 1000.0)
    ss.setdefault("pnl", 0.0)
    ss.setdefault("quiz_odds", None)
    ss.setdefault("quiz_pnl", None)
    ss.setdefault("quiz_hist", [])

    if ss["quiz_i"] is None:
        ss["quiz_i"] = int(np.random.randint(0, len(pool)))

    m = pool.iloc[ss["quiz_i"]]

    st.subheader("练习场")
    st.caption("随机抽一场 2025–2026 的真实比赛。你只看到赛前数据——下注金额自己定，赔率是模型给的（已扣 5% 抽水）。")

    top = st.columns([1.1, 1, 1, 1])
    top[0].metric("本金", f"¥{ss['bank']:,.0f}")
    top[1].metric("累计盈亏", f"{ss['pnl']:+,.0f}")
    top[2].metric("已答", ss["quiz_total"])
    top[3].metric("猜对", f'{ss["quiz_hit"]} / {ss["quiz_total"]}')

    stake = st.slider("下注金额（¥）", 10, 300, 50, step=10,
                      disabled=ss["quiz_picked"] is not None)

    def card(name, ioc, form, surf, pts, fat, h2h, odds, color):
        return f"""
        <div class="pcard2" style="padding:18px 20px;border-color:{color}">
          <div class="pname2" style="font-size:19px">{flag(ioc)} {name}</div>
          <div class="pmeta2" style="margin:2px 0 12px">赛前数据 · 截至 {m['date']:%Y-%m-%d}</div>
          <div style="display:grid;grid-template-columns:1fr auto;gap:6px 12px;font-size:13px">
            <span class="pmeta2">排名积分</span><b>{int(pts):,}</b>
            <span class="pmeta2">近 10 场状态</span><b>{form*100:.0f}%</b>
            <span class="pmeta2">{SURF_CN[m['court']]}胜率</span><b>{surf*100:.0f}%</b>
            <span class="pmeta2">过去 14 天场次</span><b>{int(fat)}</b>
            <span class="pmeta2">交手胜率</span><b>{h2h*100:.0f}%</b>
          </div>
          <div style="margin-top:12px;padding-top:10px;border-top:1px dashed #22304d;
                      display:flex;justify-content:space-between;align-items:baseline">
            <span class="pmeta2">盘口赔率</span>
            <b style="font-size:22px;color:{color if color != '#22304d' else '#e6edf7'}">{odds:.2f}</b>
          </div>
        </div>
        """

    st.markdown(
        f'<div style="text-align:center;color:#8fb3e0;font-size:13px;margin:8px 0 14px">'
        f'{m["date"]:%Y-%m-%d} · {m["tourney"]} · {m["round"]} · {SURF_CN.get(m["court"], m["court"])}</div>',
        unsafe_allow_html=True)

    p_model = float(model.predict_proba(scaler.transform(pd.DataFrame([[m[k] for k in FEATS]], columns=FEATS)))[0, 1])
    margin = 0.95
    odds_a = round((1 / max(p_model, 0.02)) * margin, 2)
    odds_b = round((1 / max(1 - p_model, 0.02)) * margin, 2)

    left, right = st.columns(2)
    left.markdown(card(m["a_name"], m["a_ioc"], m["form_a"], m["surf_a"], m["pts_a"],
                       m["fat_a"], m["h2h_a"], odds_a, "#3b82f6"), unsafe_allow_html=True)
    right.markdown(card(m["b_name"], m["b_ioc"], m["form_b"], m["surf_b"], m["pts_b"],
                        m["fat_b"], m["h2h_b"], odds_b, "#34d399"), unsafe_allow_html=True)

    st.caption(f"押中的话：押 ¥{stake} 可拿回 **¥{stake * odds_a:,.0f}**（押 {m['a_name']}） 或 "
               f"**¥{stake * odds_b:,.0f}**（押 {m['b_name']}）；押错则亏 ¥{stake}。")

    if ss["quiz_picked"] is None:
        b1, b2 = st.columns(2)
        if b1.button(f"我押 {m['a_name']}（赔率 {odds_a}）", use_container_width=True):
            ss["quiz_picked"] = "A"
            ss["quiz_total"] += 1
            correct = m["y"] == 1.0
            ss["quiz_hit"] += int(correct)
            ss["quiz_odds"] = odds_a
            ss["quiz_hist"].append({"round": len(ss["quiz_hist"]) + 1, "hit": int(correct),
                                    "pick": m["a_name"], "win": m["a_name"] if m["y"] == 1.0 else m["b_name"]})
            delta = stake * (odds_a - 1) if correct else -stake
            ss["quiz_pnl"] = delta
            ss["bank"] += delta
            ss["pnl"] += delta
            st.rerun()
        if b2.button(f"我押 {m['b_name']}（赔率 {odds_b}）", use_container_width=True):
            ss["quiz_picked"] = "B"
            ss["quiz_total"] += 1
            correct = m["y"] == 0.0
            ss["quiz_hit"] += int(correct)
            ss["quiz_odds"] = odds_b
            ss["quiz_hist"].append({"round": len(ss["quiz_hist"]) + 1, "hit": int(correct),
                                    "pick": m["b_name"], "win": m["a_name"] if m["y"] == 1.0 else m["b_name"]})
            delta = stake * (odds_b - 1) if correct else -stake
            ss["quiz_pnl"] = delta
            ss["bank"] += delta
            ss["pnl"] += delta
            st.rerun()
    else:
        picked = ss["quiz_picked"]
        winner = m["a_name"] if m["y"] == 1.0 else m["b_name"]
        winner_ioc = m["a_ioc"] if m["y"] == 1.0 else m["b_ioc"]
        right_pick = (picked == "A") == (m["y"] == 1.0)
        model_pick = m["a_name"] if p_model >= 0.5 else m["b_name"]
        delta = ss["quiz_pnl"] or 0.0

        st.markdown(f"""
        <div class="bcard" style="background:linear-gradient(180deg,#131c31,#0e1626);
             border:1px solid {'#22c55e' if right_pick else '#ef4444'};border-radius:14px;
             padding:18px 20px;margin-top:12px">
          <div style="display:flex;justify-content:space-between;align-items:baseline">
            <div style="font-size:15px;font-weight:700;color:{'#34d399' if right_pick else '#f87171'}">
              {'✓ 押中了' if right_pick else '✗ 押错了'}
            </div>
            <div style="font-size:26px;font-weight:800;color:{'#34d399' if delta >= 0 else '#f87171'}">
              {delta:+,.0f}
            </div>
          </div>
          <div style="margin-top:8px;color:#c8d6ec;font-size:14px">
            实际获胜：<b>{flag(winner_ioc)} {winner}</b> · 赔率 {ss['quiz_odds']} · 下注 ¥{stake}
          </div>
          <div style="margin-top:6px;color:#8fb3e0;font-size:13px">
            模型给 {m['a_name']} 的概率 <b>{p_model*100:.1f}%</b>，它看好 <b>{model_pick}</b>
            {'——和你一致' if model_pick == winner else '——和你都错了'}
          </div>
          <div style="margin-top:6px;color:#8fb3e0;font-size:13px">
            当前本金 <b>¥{ss['bank']:,.0f}</b>（累计 {ss['pnl']:+,.0f}）
          </div>
        </div>
        """, unsafe_allow_html=True)

        hist = ss["quiz_hist"]
        if hist:
            rounds = [h["round"] for h in hist]
            cum, acc = 0, []
            for i, h in enumerate(hist, 1):
                cum += h["hit"]
                acc.append(cum / i * 100)

            fig = go.Figure()
            fig.add_hline(y=50, line=dict(color="#f87171", dash="dash", width=1))
            fig.add_hline(y=65, line=dict(color="#22d3ee", dash="dot", width=1))
            fig.add_scatter(
                x=rounds, y=acc, mode="lines+markers", name="累计命中率",
                line=dict(color="#22d3ee", width=2.5, shape="spline"),
                marker=dict(size=7, color="#22d3ee",
                            line=dict(width=1.5, color="#0b1220")),
                fill="tozeroy", fillcolor="rgba(34,211,238,.07)",
            )
            fig.update_layout(
                title="累计命中率 · 每答一场往前走一格",
                height=280, hovermode="x unified",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                showlegend=False, margin=dict(l=10, r=10, t=50, b=30),
                transition=dict(duration=600, easing="cubic-in-out"),
                yaxis=dict(title="命中率 %", range=[0, 100], gridcolor="rgba(34,48,77,.6)"),
                xaxis=dict(title="第几场", dtick=1, gridcolor="rgba(34,48,77,.35)"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        c_btn1, c_btn2 = st.columns([3, 1])
        if c_btn1.button("下一场 →", use_container_width=True):
            ss["quiz_i"] = int(np.random.randint(0, len(pool)))
            ss["quiz_picked"] = None
            ss["quiz_odds"] = None
            ss["quiz_pnl"] = None
            st.rerun()
        if c_btn2.button("重置本金", use_container_width=True):
            ss["bank"] = 1000.0
            ss["pnl"] = 0.0
            ss["quiz_total"] = 0
            ss["quiz_hit"] = 0
            ss["quiz_hist"] = []
            st.rerun()

    st.caption("赔率已扣 5% 抽水，所以长期期望是负的——这正是博彩公司稳赚的原因。"
               "想赢，你必须在某场比赛上比这个模型更懂。")

