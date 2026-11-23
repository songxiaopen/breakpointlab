import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_model(ctx):
    feats, model, scaler = ctx["feats"], ctx["model"], ctx["scaler"]

    st.subheader("模型诊断")
    c1, c2 = st.columns(2)

    coefs = pd.Series(model.coef_[0], index=FEATS).sort_values()
    fig = go.Figure(go.Bar(
        x=coefs.values, y=[FCN[k] for k in coefs.index], orientation="h",
        marker_color=["#f97316" if v < 0 else "#3b82f6" for v in coefs.values],
        text=[f"{v:+.3f}" for v in coefs.values], textposition="outside",
        textfont=dict(color="#c8d6ec"),
    ))
    fig.update_layout(title="因素权重（标准化）", height=320, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                      margin=dict(l=10, r=40, t=50, b=10),
                      xaxis=dict(gridcolor="rgba(34,48,77,.6)", zeroline=True, zerolinecolor="#3b4a68"))
    c1.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    from sklearn.calibration import calibration_curve
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                              line=dict(color="#3b4a68", dash="dash"), hoverinfo="skip"))
    for split, label, color in (("back", "2025 回测", "#22d3ee"), ("oos", "2026 样本外", "#a78bfa")):
        sub = feats[feats["split"] == split]
        if len(sub) == 0:
            continue
        pv = model.predict_proba(scaler.transform(sub[FEATS]))[:, 1]
        frac, mean = calibration_curve(sub["y"], pv, n_bins=8, strategy="quantile")
        fig2.add_trace(go.Scatter(x=mean, y=frac, mode="lines+markers", name=label,
                                  line=dict(color=color, width=2), marker=dict(size=7)))
    fig2.update_layout(title="概率校准", height=320,
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                       legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                       margin=dict(l=10, r=10, t=50, b=10),
                       xaxis=dict(title="预测概率", range=[0, 1], gridcolor="rgba(34,48,77,.6)"),
                       yaxis=dict(title="实际命中率", range=[0, 1], gridcolor="rgba(34,48,77,.6)"))
    c2.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    pr = feats[feats["split"].isin(["back", "oos"])].copy()
    pr["p"] = model.predict_proba(scaler.transform(pr[FEATS]))[:, 1]
    pr["hit"] = ((pr["p"] >= 0.5).astype(int) == pr["y"]).astype(int)
    pr["ym"] = pr["date"].dt.to_period("M").astype(str)
    mo = pr.groupby("ym").agg(n=("hit", "size"), acc=("hit", "mean")).reset_index()
    mo["acc"] = mo["acc"] * 100

    fig3 = go.Figure()
    fig3.add_bar(x=mo["ym"], y=mo["n"], name="场次", marker_color="rgba(34,211,238,.25)", yaxis="y2")
    fig3.add_scatter(x=mo["ym"], y=mo["acc"], name="命中率", mode="lines+markers",
                     line=dict(color="#fbbf24", width=2), marker=dict(size=6), yaxis="y")
    fig3.add_hline(y=50, line=dict(color="#f87171", dash="dash", width=1))
    fig3.update_layout(title="月度命中率", height=330, hovermode="x unified",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
                       legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                       margin=dict(l=10, r=10, t=50, b=40),
                       yaxis=dict(title="命中率 %", range=[35, 80], gridcolor="rgba(34,48,77,.6)"),
                       yaxis2=dict(overlaying="y", side="right", showgrid=False),
                       xaxis=dict(tickangle=-45))
    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    st.subheader("回测指标")
    mp = OUT / "model_metrics.csv"
    if mp.exists():
        mt = pd.read_csv(mp)
        row = mt[mt["period"] == "oos 2026"].iloc[0]
        st.markdown(f"""
        <div class="bcard" style="background:linear-gradient(180deg,#131c31,#0e1626);
             border:1px solid #22304d;border-radius:14px;padding:16px 18px">
          <div class="pmeta2" style="letter-spacing:.1em">HISTORICAL BACKTEST · 2026 OUT-OF-SAMPLE · {int(row['n'])} MATCHES</div>
          <div style="display:flex;gap:44px;margin-top:10px">
            <div><div style="font-size:30px;font-weight:800">{row['roc_auc']:.3f}</div><div class="pmeta2">ROC-AUC</div></div>
            <div><div style="font-size:30px;font-weight:800">{row['brier']:.3f}</div><div class="pmeta2">BRIER（越低越好）</div></div>
            <div><div style="font-size:30px;font-weight:800">{row['accuracy']*100:.1f}%</div><div class="pmeta2">ACCURACY</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(mt, hide_index=True, width="stretch")

    fp = OUT / "backtest_2026_finals.csv"
    if fp.exists():
        st.subheader("2026 决赛复盘")
        st.dataframe(pd.read_csv(fp).head(12), hide_index=True, width="stretch")
