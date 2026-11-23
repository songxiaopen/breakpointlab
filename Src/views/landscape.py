import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_landscape(ctx):
    df = ctx["df"]
    st.subheader("三年全景")
    st.caption("比赛数量、球员规模、场地结构")

    rows = []
    for year, g in df.groupby(df["tourney_date"].dt.year):
        pl = set(g["winner_id"]) | set(g["loser_id"])
        rows.append({"年份": year, "比赛场次": len(g), "球员人数": len(pl),
                     "月均场次": round(len(g) / g["tourney_date"].dt.month.nunique(), 1),
                     "硬地": int((g["surface"] == "Hard").sum()),
                     "红土": int((g["surface"] == "Clay").sum()),
                     "草地": int((g["surface"] == "Grass").sum())})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=160)

    tmp = df[["tourney_date", "surface"]].copy()
    tmp["year"] = tmp["tourney_date"].dt.year
    tmp["month"] = tmp["tourney_date"].dt.month

    c1, c2 = st.columns(2)
    monthly = tmp.groupby(["year", "month"]).size().reset_index(name="n")
    fig = go.Figure()
    for year, color in zip(sorted(monthly["year"].unique()), ["#3b82f6", "#22d3ee", "#a78bfa"]):
        sub = monthly[monthly["year"] == year]
        fig.add_bar(x=sub["month"], y=sub["n"], name=str(year), marker_color=color, opacity=.9)
    fig.update_layout(barmode="group", height=320, title="每月比赛场次",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                      legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(title="月份", gridcolor="rgba(34,48,77,.4)"),
                      yaxis=dict(title="场次", gridcolor="rgba(34,48,77,.6)"))
    c1.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    mix = tmp.groupby(["year", "surface"]).size().reset_index(name="n")
    mix["share"] = mix.groupby("year")["n"].transform(lambda x: x / x.sum() * 100)
    fig2 = go.Figure()
    for surf, color in (("Hard", "#22d3ee"), ("Clay", "#fb923c"), ("Grass", "#4ade80")):
        sub = mix[mix["surface"] == surf]
        fig2.add_bar(x=sub["year"].astype(str), y=sub["share"], name=surf,
                     marker_color=color, text=[f"{v:.1f}%" for v in sub["share"]],
                     textposition="inside", textfont=dict(size=11, color="#08131f"))
    fig2.update_layout(barmode="stack", height=320, title="场地结构占比",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                       legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                       margin=dict(l=10, r=10, t=50, b=10),
                       yaxis=dict(title="占比 %", gridcolor="rgba(34,48,77,.6)"))
    c2.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

