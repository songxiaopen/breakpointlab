import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_match(ctx, a, b, court, form_a, form_b, fat_a, even):
    states, h2h, model, scaler = ctx["states"], ctx["h2h"], ctx["model"], ctx["scaler"]
    df = ctx["df"]

    st.markdown(f"""
    <div class="hero">
      <span class="badge">ATP TOUR</span>
      <span class="badge">2024–2026</span>
      <span class="badge">{len(df):,} MATCHES</span>
      <span class="badge">LOGISTIC MODEL</span>
      <h1>{flag(states[a]['ioc'])} {states[a]['name']} <span>vs</span> {states[b]['name']} {flag(states[b]['ioc'])}</h1>
      <div class="sub">{SURF_CN[court]} · 世界第 {states[a]['rank']} 位 对 第 {states[b]['rank']} 位 · {states[a]['ioc']} 对 {states[b]['ioc']}</div>
    </div>
    """, unsafe_allow_html=True)

    f = make_features(states, h2h, a, b, court)

    def override(ff):
        ff = dict(ff)
        if form_a != "实际":
            ff["form"] = (0.8 if form_a.startswith("Hot") else 0.2) - states[b]["form"]
        if form_b != "实际":
            ff["form"] = states[a]["form"] - (0.8 if form_b.startswith("Hot") else 0.2)
        if fat_a == "Rested":
            ff["fatigue"] = states[b]["fat"] - 0
        elif fat_a.startswith("Tired"):
            ff["fatigue"] = states[b]["fat"] - 4
        if even:
            ff["ranking"] = 0.0
        return ff

    p_base = prob(model, scaler, f)
    full = override(f)
    p = prob(model, scaler, full)

    pa, pb = p * 100, (1 - p) * 100
    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;align-items:flex-end">
      <div>
        <div class="pmeta2">{flag(states[a]['ioc'])} {states[a]['name']}</div>
        <div class="bignum" style="color:#60a5fa">{pa:.1f}%</div>
      </div>
      <div style="text-align:right">
        <div class="pmeta2">{states[b]['name']} {flag(states[b]['ioc'])}</div>
        <div class="bignum" style="color:#34d399">{pb:.1f}%</div>
      </div>
    </div>
    <div class="pbar">
      <div class="a" style="width:{pa:.1f}%"></div>
      <div class="b" style="width:{pb:.1f}%"></div>
    </div>
    """, unsafe_allow_html=True)

    if abs(p - p_base) > 0.0005:
        st.info(f"情景相对基准变化：{(p - p_base) * 100:+.1f} 个百分点（基准 {p_base*100:.1f}%）")

    st.subheader("因素贡献分解")
    st.caption("把某个因素设成双方持平后，概率变化多少，就是它值多少（单位：百分点）")
    xr = {}
    for k in FEATS:
        g = dict(full)
        g[k] = 0.0
        xr[k] = (p - prob(model, scaler, g)) * 100

    mx = max(abs(v) for v in xr.values()) or 1
    body = ""
    for k, v in sorted(xr.items(), key=lambda kv: -abs(kv[1])):
        w = abs(v) / mx * 50
        color = "#3b82f6" if v >= 0 else "#f97316"
        side = "left:50%" if v >= 0 else "right:50%"
        body += (
            f'<div style="display:grid;grid-template-columns:130px 1fr 60px;gap:12px;'
            f'align-items:center;margin-bottom:10px">'
            f'<div style="font-size:13px;color:#c8d6ec">{FCN[k]}</div>'
            f'<div style="position:relative;height:14px;background:#0d1627;'
            f'border:1px solid #22304d;border-radius:7px">'
            f'<div class="xbar" style="{side};width:{w:.1f}%;background:{color};'
            f'position:absolute;top:2px;bottom:2px;border-radius:5px"></div></div>'
            f'<div style="text-align:right;font-family:ui-monospace,Menlo,monospace;'
            f'color:{color};font-weight:700;font-size:13px">{v:+.1f}</div></div>'
        )
    st.markdown(f'<div class="xcard" style="background:linear-gradient(180deg,#131c31,#0e1626);'
                f'border:1px solid #22304d;border-radius:14px;padding:18px 20px">{body}</div>',
                unsafe_allow_html=True)

    st.subheader("AI 解读")
    cfg = st.session_state.get("llm")
    sig = f"{a}-{b}-{court}"

    btn_col, note_col = st.columns([1, 3])
    if btn_col.button("用 AI 重新生成", use_container_width=True):
        if not cfg or not cfg.get("key"):
            st.warning("先在左侧「AI 设置」里填 API Key；不填也可以用离线版。")
        else:
            with st.spinner("AI 正在分析这场比赛…"):
                try:
                    text = call_llm(build_prompt(states, h2h, a, b, court, p, xr), cfg)
                    st.session_state["ai_text"] = {"sig": sig, "text": text}
                except Exception as exc:
                    st.error(f"调用失败：{exc}")

    cached = st.session_state.get("ai_text")
    use_llm = bool(cached and cached["sig"] == sig)

    if use_llm:
        note_col.caption(f"由 {cfg['model']} 生成 · 可重新生成")
        st.markdown(
            f'<div style="background:linear-gradient(180deg,#131c31,#0e1626);'
            f'border:1px solid #22d3ee44;border-radius:14px;padding:18px 20px;'
            f'color:#c8d6ec;font-size:14px;line-height:1.85">{cached["text"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        note_col.caption("离线引擎生成 · 规则 + 真实数字，不联网")
        paragraphs = ai_commentary(states, h2h, a, b, court, p, xr)
        body = "".join(f'<p style="margin:0 0 10px">{t}</p>' for t in paragraphs)
        st.markdown(
            f'<div style="background:linear-gradient(180deg,#131c31,#0e1626);'
            f'border:1px solid #22304d;border-radius:14px;padding:18px 20px;'
            f'color:#c8d6ec;font-size:14px;line-height:1.85">{body}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("场地表现")
    vals = {c: prob(model, scaler, override(make_features(states, h2h, a, b, c))) * 100 for c in SURFACES}
    fig = go.Figure()
    fig.add_bar(name=f"{flag(states[a]['ioc'])} {states[a]['name']}",
                x=[SURF_CN[c] for c in SURFACES], y=[round(vals[c], 1) for c in SURFACES],
                marker_color="#3b82f6", text=[f"{vals[c]:.0f}%" for c in SURFACES],
                textposition="outside", textfont=dict(color="#93c5fd", size=13))
    fig.add_bar(name=f"{flag(states[b]['ioc'])} {states[b]['name']}",
                x=[SURF_CN[c] for c in SURFACES], y=[round(100 - vals[c], 1) for c in SURFACES],
                marker_color="#34d399", text=[f"{100 - vals[c]:.0f}%" for c in SURFACES],
                textposition="outside", textfont=dict(color="#6ee7b7", size=13))
    fig.update_layout(
        barmode="group", height=300,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(range=[0, 112], gridcolor="rgba(34,48,77,.6)", zeroline=False, ticksuffix="%"),
        xaxis=dict(showgrid=False),
        hoverlabel=dict(bgcolor="#131c31", bordercolor="#22304d", font_color="#e6edf7"),
        transition=dict(duration=500, easing="cubic-in-out"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

