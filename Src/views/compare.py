import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_compare(ctx, a, b):
    df, states, h2h = ctx["df"], ctx["states"], ctx["h2h"]
    sa, sb = states[a], states[b]
    year = df["tourney_date"].dt.year

    def rec(pid, mask=None):
        sub = df if mask is None else df[mask]
        return int((sub["winner_id"] == pid).sum()), int((sub["loser_id"] == pid).sum())

    def fmt(pid, mask=None):
        w, l = rec(pid, mask)
        tot = w + l
        return f"{w / tot * 100:.0f}% ({w}-{l})" if tot else "—"

    rate, wa, wb = h2h_rate(h2h, a, b)

    rows = [
        ("排名 Ranking", f"#{sa['listed'] or '—'}", f"#{sb['listed'] or '—'}"),
        ("积分 Points", f"{sa['points_display']}", f"{sb['points_display']}"),
        ("总胜率 2024-26", fmt(a), fmt(b)),
    ]
    for y in (2024, 2025, 2026):
        rows.append((f"{y}", fmt(a, year == y), fmt(b, year == y)))
    for surf, cn in (("Hard", "硬地"), ("Clay", "红土"), ("Grass", "草地")):
        rows.append((cn, fmt(a, df["surface"] == surf), fmt(b, df["surface"] == surf)))
    rows.append(("近 10 场 Form", f"{sa['form'] * 100:.0f}%", f"{sb['form'] * 100:.0f}%"))
    rows.append(("交手 H2H", f"{wa} 胜", f"{wb} 胜"))

    body = ""
    for k, va, vb in rows:
        body += (
            f'<tr><td style="padding:11px 12px;color:#a9bad4;border-bottom:1px solid rgba(30,44,70,.6)">{k}</td>'
            f'<td style="padding:11px 12px;text-align:center;color:#60a5fa;font-weight:700;'
            f'border-bottom:1px solid rgba(30,44,70,.6);font-variant-numeric:tabular-nums">{va}</td>'
            f'<td style="padding:11px 12px;text-align:center;color:#34d399;font-weight:700;'
            f'border-bottom:1px solid rgba(30,44,70,.6);font-variant-numeric:tabular-nums">{vb}</td></tr>'
        )

    st.subheader("指标对照")
    st.markdown(f"""
    <div style="background:linear-gradient(180deg,#131c31,#0e1626);border:1px solid #22304d;
                border-radius:14px;padding:6px 8px">
      <table style="width:100%;border-collapse:collapse">
        <thead><tr>
          <th style="padding:12px;text-align:left;font-size:11px;letter-spacing:.1em;color:#8fb3e0">METRIC</th>
          <th style="padding:12px;font-size:11px;letter-spacing:.1em;color:#60a5fa">{flag(sa['ioc'])} {sa['name']}</th>
          <th style="padding:12px;font-size:11px;letter-spacing:.1em;color:#34d399">{flag(sb['ioc'])} {sb['name']}</th>
        </tr></thead>
        <tbody>{body}</tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("年度胜率趋势")
    years = [2024, 2025, 2026]
    fig = go.Figure()
    for stt, pid, color in ((sa, a, "#3b82f6"), (sb, b, "#34d399")):
        ys = []
        for y in years:
            w, l = rec(pid, year == y)
            ys.append(w / (w + l) * 100 if (w + l) else 0)
        fig.add_scatter(x=[str(y) for y in years], y=ys, mode="lines+markers",
                        name=f"{flag(stt['ioc'])} {stt['name']}",
                        line=dict(color=color, width=2), marker=dict(size=8))
    fig.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                      legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=10, r=10, t=40, b=10),
                      yaxis=dict(title="胜率 %", range=[0, 100], gridcolor="rgba(34,48,77,.6)"),
                      xaxis=dict(gridcolor="rgba(34,48,77,.4)"))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

