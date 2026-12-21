from rally import evaluate
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def page_model(ctx):
    feats, model, scaler = ctx["feats"], ctx["model"], ctx["scaler"]

    _, _, results = evaluate(ctx["df"], feats)
    st.subheader("模型实验室 · 跨年回测")
    st.caption("原版固定使用 2024 年 4–12 月训练。其余版本每年初用此前数据重新拟合，并约束交换双方后概率互补。比较新增特征时，请以五项重训为参照。")
    st.dataframe(results, hide_index=True, width="stretch")
    st.caption("准确率看胜负，AUC 看排序，Brier 衡量概率误差。2026 年已用于方案比较，仍需未来比赛独立验证。")
    with st.expander("评分与回测口径"):
        st.write("双 Elo 分别追踪综合与同场地战绩，按胜负与预期之差更新（K=32）。综合增强同时加入双 Elo 与发接球效率。")
        st.write("沿用原始赛事起始日和比赛编号排序，无法确认全部实际开赛顺序。回测包含退赛及弃权，新增统计跳过 W/O，缺失发接球数据时保留此前统计。")
    st.divider()
    st.subheader("原版五特征模型 · 诊断与历史记录")
    st.caption("下方图表、练习场及赔率页沿用原版模型。")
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

    st.subheader("与基线对比")
    mb, sb = ctx.get("model_b"), ctx.get("scaler_b")
    if mb is not None:
        def _m(sub, model_, scaler_, cols):
            p = model_.predict_proba(scaler_.transform(sub[cols]))[:, 1]
            return (accuracy_score(sub["y"], p >= 0.5),
                    roc_auc_score(sub["y"], p),
                    brier_score_loss(sub["y"], p))

        rows = []
        for sp, label in (("back", "2025 回测"), ("oos", "2026 样本外")):
            sub = feats[feats["split"] == sp]
            a1, auc1, b1 = _m(sub, model, scaler, FEATS)
            a0, auc0, b0 = _m(sub, mb, sb, ["ranking"])
            base = accuracy_score(sub["y"], (sub["pts_a"] > sub["pts_b"]).astype(int))
            rows.append({"区间": label, "场次": len(sub), "模型 Acc%": round(a1 * 100, 1),
                         "积分高者%": round(base * 100, 1), "仅排名 Acc%": round(a0 * 100, 1),
                         "模型 AUC": round(auc1, 3), "仅排名 AUC": round(auc0, 3),
                         "模型 Brier": round(b1, 3), "仅排名 Brier": round(b0, 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("2026 可靠性（按模型信心分档）")
    oos = feats[feats["split"] == "oos"].copy()
    pv = model.predict_proba(scaler.transform(oos[FEATS]))[:, 1]
    oos["conf"] = np.maximum(pv, 1 - pv)
    oos["hit"] = ((pv >= 0.5).astype(int) == oos["y"]).astype(int)
    rows = []
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 1.01)):
        m = (oos["conf"] >= lo) & (oos["conf"] < hi)
        if m.sum():
            rows.append({"模型信心": f"{lo:.1f}–{hi:.1f}", "场次": int(m.sum()),
                         "平均信心": round(oos.loc[m, "conf"].mean(), 3),
                         "实际命中率%": round(oos.loc[m, "hit"].mean() * 100, 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
