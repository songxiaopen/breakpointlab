import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_odds(ctx):
    df, feats = ctx["df"], ctx["feats"]
    model, scaler = ctx["model"], ctx["scaler"]

    ordered = df.sort_values(["tourney_date", "match_num"]).reset_index(drop=True)
    prob_all = model.predict_proba(scaler.transform(feats[FEATS]))[:, 1]

    a_won = (ordered["winner_id"] < ordered["loser_id"]).values
    name_a = np.where(a_won, ordered["winner_name"], ordered["loser_name"])
    name_b = np.where(a_won, ordered["loser_name"], ordered["winner_name"])
    ioc_a = np.where(a_won, ordered["winner_ioc"], ordered["loser_ioc"])
    ioc_b = np.where(a_won, ordered["loser_ioc"], ordered["winner_ioc"])

    pa = np.clip(prob_all, 0.02, 0.98)
    tbl = pd.DataFrame({
        "日期": ordered["tourney_date"].dt.strftime("%Y-%m-%d"),
        "赛事": ordered["tourney_name"],
        "轮次": ordered["round"],
        "场地": ordered["surface"],
        "球员 A": [f"{flag(i)} {n}" for i, n in zip(ioc_a, name_a)],
        "P(A)": (pa * 100).round(1),
        "赔率 A": (1 / pa).round(2),
        "球员 B": [f"{flag(i)} {n}" for i, n in zip(ioc_b, name_b)],
        "P(B)": ((1 - pa) * 100).round(1),
        "赔率 B": (1 / (1 - pa)).round(2),
        "结果": np.where((pa >= 0.5) == a_won, "✓", "✗"),
        "年": ordered["tourney_date"].dt.year,
    })

    st.caption("小数赔率 = 1 ÷ 模型概率。公平赔率，不含博彩公司抽水；这不是真实盘口数据。"
               "2025 为回测、2026 为样本外；2024 是训练期（样本内），不在此展示。")

    c1, c2, c3 = st.columns([0.8, 1.2, 1.2])
    years = sorted([int(y) for y in tbl["年"].unique() if int(y) >= 2025], reverse=True)
    year = c1.selectbox("年份", years)
    tour = c2.selectbox("赛事", ["全部"] + sorted(tbl[tbl["年"] == year]["赛事"].unique()))
    conf = c3.radio("信心档位", ["全部", "0.7 以上", "0.5–0.7", "冷门"], horizontal=True)

    view = tbl[tbl["年"] == year]
    if tour != "全部":
        view = view[view["赛事"] == tour]
    hi = view[["P(A)", "P(B)"]].max(axis=1)
    if conf == "0.7 以上":
        view = view[hi >= 70]
    elif conf == "0.5–0.7":
        view = view[(hi >= 50) & (hi < 70)]
    elif conf == "冷门":
        view = view[view["结果"] == "✗"]

    view = view.sort_values("日期", ascending=False)

    if len(view):
        hit = (view["结果"] == "✓").mean() * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("场次", len(view))
        if conf == "冷门":
            m2.metric("模型命中率", "—")
        else:
            m2.metric("模型命中率", f"{hit:.1f}%")
        m3.metric("平均信心", f"{hi.loc[view.index].mean():.0f}%")

    st.dataframe(
        view.drop(columns=["年"]),
        hide_index=True, width="stretch", height=420,
        column_config={
            "P(A)": st.column_config.ProgressColumn("P(A)", min_value=0, max_value=100, format="%.1f%%"),
            "P(B)": st.column_config.ProgressColumn("P(B)", min_value=0, max_value=100, format="%.1f%%"),
            "赔率 A": st.column_config.NumberColumn("赔率 A", format="%.2f"),
            "赔率 B": st.column_config.NumberColumn("赔率 B", format="%.2f"),
        },
    )

    st.caption("提示：把「赔率 A × 实际胜率」和 1 比较，就能判断模型在这个价位上是否值得下注（凯利判据的简化版）。")

