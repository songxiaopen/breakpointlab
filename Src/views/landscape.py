import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (
    FEATS,
    SURFACES,
    SURF_CN,
    FCN,
    ROOT,
    RAW,
    OUT,
    flag,
    shrink,
    pts_of,
    load_matches,
    load_players,
    build,
    train,
    h2h_rate,
    make_features,
    prob,
)
from ai import ai_commentary, build_prompt, call_llm


def page_landscape(ctx):
    df = ctx["df"]
    economy(df)
    st.caption("比赛数量、球员规模、场地结构")

    rows = []
    for year, g in df.groupby(df["tourney_date"].dt.year):
        pl = set(g["winner_id"]) | set(g["loser_id"])
        rows.append(
            {
                "年份": year,
                "比赛场次": len(g),
                "球员人数": len(pl),
                "月均场次": round(len(g) / g["tourney_date"].dt.month.nunique(), 1),
                "硬地": int((g["surface"] == "Hard").sum()),
                "红土": int((g["surface"] == "Clay").sum()),
                "草地": int((g["surface"] == "Grass").sum()),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=160)

    tmp = df[["tourney_date", "surface"]].copy()
    tmp["year"] = tmp["tourney_date"].dt.year
    tmp["month"] = tmp["tourney_date"].dt.month

    c1, c2 = st.columns(2)
    monthly = tmp.groupby(["year", "month"]).size().reset_index(name="n")
    fig = go.Figure()
    for year, color in zip(
        sorted(monthly["year"].unique()), ["#3b82f6", "#22d3ee", "#a78bfa"]
    ):
        sub = monthly[monthly["year"] == year]
        fig.add_bar(
            x=sub["month"], y=sub["n"], name=str(year), marker_color=color, opacity=0.9
        )
    fig.update_layout(
        barmode="group",
        height=320,
        title="每月比赛场次",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
        legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(title="月份", gridcolor="rgba(34,48,77,.4)"),
        yaxis=dict(title="场次", gridcolor="rgba(34,48,77,.6)"),
    )
    c1.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    mix = tmp.groupby(["year", "surface"]).size().reset_index(name="n")
    mix["share"] = mix.groupby("year")["n"].transform(lambda x: x / x.sum() * 100)
    fig2 = go.Figure()
    for surf, color in (("Hard", "#22d3ee"), ("Clay", "#fb923c"), ("Grass", "#4ade80")):
        sub = mix[mix["surface"] == surf]
        fig2.add_bar(
            x=sub["year"].astype(str),
            y=sub["share"],
            name=surf,
            marker_color=color,
            text=[f"{v:.1f}%" for v in sub["share"]],
            textposition="inside",
            textfont=dict(size=11, color="#08131f"),
        )
    fig2.update_layout(
        barmode="stack",
        height=320,
        title="场地结构占比",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
        legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis=dict(title="占比 %", gridcolor="rgba(34,48,77,.6)"),
    )
    c2.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})


def economy(df):
    st.subheader("奖金集中在谁手中？")
    money = pd.read_csv(ROOT / "Data/prizes_20261214.csv")
    kind = st.radio("奖金口径", ["合计", "单打", "双打"], horizontal=True)
    x = np.sort(money[kind].to_numpy(dtype=float))
    n = len(x)
    y = np.r_[0, x.cumsum() / x.sum()]
    share = np.linspace(0, 1, n + 1)
    gini = 1 - (y[1:] + y[:-1]).sum() / n
    top = st.slider("查看奖金最高的前 N 位", 10, 500, 100, 10)
    a, b, c = st.columns(3)
    a.metric("基尼系数", f"{gini:.3f}")
    b.metric(f"前 {top} 位占比", f"{1 - y[-1 - top]:.1%}")
    c.metric("中位数", f"${np.median(x):,.0f}")
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line=dict(color="#729a9a", dash="dash"),
        name="完全均等",
    )
    fig.add_scatter(
        x=share,
        y=y,
        line=dict(color="#d7fc49", width=3),
        fill="tonexty",
        fillcolor="rgba(215,252,73,.08)",
        name="洛伦兹曲线",
        hovertemplate="累计人数 %{x:.2%} · 奖金 %{y:.2%}<extra></extra>",
    )
    fig.update_layout(
        height=360,
        xaxis=dict(title="从低到高累计人数占比", tickformat=".0%"),
        yaxis=dict(title="累计奖金占比", tickformat=".0%"),
        legend=dict(orientation="h"),
        margin=dict(t=10, b=15),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"[ATP 奖金榜](https://www.protennislive.com/posting/ramr/current_prize.pdf) · 2026-12-14 快照 · {n:,} 条。固定使用全榜样本，单项含零值。金额为美元，含业余选手按职业标准计算的应得额，不含赞助、税费与参赛成本，不能视为净收入。基尼越接近 1 表示越集中。"
    )
    st.subheader("巡回赛球员分布")
    season = st.radio("查看赛季", [2026, 2025, 2024], horizontal=True)
    events = df[df.tourney_date.dt.year == season]
    co = pd.concat(
        [
            events[[k + "_id", k + "_ioc"]]
            .set_axis(["id", "country"], axis=1)
            .assign(wins=int(k == "winner"))
            for k in ["winner", "loser"]
        ]
    )
    co["country"] = co.country.replace(
        dict(
            GER="DEU",
            SUI="CHE",
            NED="NLD",
            ESP="ESP",
            POR="PRT",
            CRO="HRV",
            CHI="CHL",
            TPE="TWN",
            GRE="GRC",
            DEN="DNK",
            RSA="ZAF",
            SLO="SVN",
            LAT="LVA",
            MON="MCO",
            URU="URY",
            BUL="BGR",
            NGR="NGA",
            BER="BMU",
            PAR="PRY",
            PUR="PRI",
            INA="IDN",
            LIB="LBN",
            BAR="BRB",
            ESA="SLV",
            TOG="TGO",
        )
    )
    geo = (
        co.groupby("country")
        .agg(人数=("id", "nunique"), 胜率=("wins", "mean"), 出场=("id", "size"))
        .reset_index()
    )
    fig = go.Figure(
        go.Choropleth(
            locations=geo.country,
            z=geo["人数"],
            customdata=geo[["出场", "胜率"]].values,
            colorscale=["#124047", "#22ab96", "#d7fc49"],
            marker_line_width=0.3,
            hovertemplate="%{location} · %{z} 人<br>%{customdata[0]} 次出场 · 胜率 %{customdata[1]:.1%}<extra></extra>",
        )
    )
    fig.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=False,
        showland=True,
        landcolor="#263e46",
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(height=370, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("各地区参与人数及胜率"):
        st.dataframe(
            geo.sort_values("人数", ascending=False).style.format({"胜率": "{:.1%}"}),
            hide_index=True,
        )
