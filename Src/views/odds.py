import numpy as np
import pandas as pd
import streamlit as st

from core import FEATS, flag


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
        "理论赔率 A": (1 / pa).round(2),
        "球员 B": [f"{flag(i)} {n}" for i, n in zip(ioc_b, name_b)],
        "P(B)": ((1 - pa) * 100).round(1),
        "理论赔率 B": (1 / (1 - pa)).round(2),
        "结果": np.where((pa >= 0.5) == a_won, "✓", "✗"),
        "年": ordered["tourney_date"].dt.year,
    })

    st.caption("这里展示原版逻辑回归的历史估计。理论公平赔率 = 1 ÷ 模型胜率。没有接入真实体彩报价。"
               "模型使用 2024 年的训练样本，以下仅展示 2025 和 2026 年比赛。")

    c1, c2, c3 = st.columns([0.8, 1.2, 1.2])
    years = sorted([int(y) for y in tbl["年"].unique() if int(y) >= 2025], reverse=True)
    year = c1.selectbox("年份", years)
    tour = c2.selectbox("赛事", ["全部"] + sorted(tbl[tbl["年"] == year]["赛事"].unique()))
    conf = c3.radio("信心档位", ["全部", "至少 70%", "50% 至不足 70%", "冷门"], horizontal=True)

    view = tbl[tbl["年"] == year]
    if tour != "全部":
        view = view[view["赛事"] == tour]
    hi = pd.Series(np.maximum(pa, 1 - pa) * 100, index=tbl.index).loc[view.index]
    if conf == "至少 70%":
        view = view[hi >= 70]
    elif conf == "50% 至不足 70%":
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
            "理论赔率 A": st.column_config.NumberColumn("理论赔率 A", format="%.2f"),
            "理论赔率 B": st.column_config.NumberColumn("理论赔率 B", format="%.2f"),
        },
    )

    st.caption(
        "例如，60% 的模型胜率对应约 1.67 的理论赔率。两列来自同一个估计，不能当作两份独立证据。"
        "计算时概率限制在 2% 至 98%，按未四舍五入的数值分档。✓ 表示模型选对胜者，✗ 表示选错。"
    )
