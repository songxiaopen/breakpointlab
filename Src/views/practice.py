import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import FEATS, SURF_CN, flag


def review(picked, model_side, winning_side):
    if picked == model_side:
        return "你和模型都判断正确" if picked == winning_side else "你和模型都判断错误"
    return "你判断正确，模型判断错误" if picked == winning_side else "你判断错误，模型判断正确"


def next_game(ss, size):
    ss["quiz_i"] = (ss["quiz_i"] + int(np.random.randint(1, size))) % size if size > 1 else 0
    ss["quiz_picked"] = None
    ss["quiz_odds"] = None
    ss["quiz_pnl"] = None
    ss["quiz_stake"] = None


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

    st.caption("根据赛前数据判断 2025–2026 年的一场历史比赛。积分只在本次练习中使用，无真实资金交易。")

    top = st.columns([1.1, 1, 1, 1])
    top[0].metric("虚拟积分", f"{ss['bank']:,.1f}")
    top[1].metric("累计变化", f"{ss['pnl']:+,.1f}")
    top[2].metric("已答", ss["quiz_total"])
    top[3].metric("猜对", f'{ss["quiz_hit"]} / {ss["quiz_total"]}')

    stake = st.slider("本场使用的虚拟积分", 10, 300, 50, step=10,
                      disabled=ss["quiz_picked"] is not None)

    def card(name, ioc, form, surf, pts, fat, h2h, odds, color):
        return f"""
        <div class="pcard2" style="padding:18px 20px;border-color:{color}">
          <div class="pname2" style="font-size:19px">{flag(ioc)} {name}</div>
          <div class="pmeta2" style="margin:2px 0 12px">赛前数据 · 截至 {m['date']:%Y-%m-%d}</div>
          <div style="display:grid;grid-template-columns:1fr auto;gap:6px 12px;font-size:13px">
            <span class="pmeta2">排名积分</span><b>{int(pts):,}</b>
            <span class="pmeta2">近 10 场状态</span><b>{form*100:.0f}%</b>
            <span class="pmeta2">{SURF_CN.get(m['court'], m['court'])}胜率</span><b>{surf*100:.0f}%</b>
            <span class="pmeta2">过去 14 天场次</span><b>{int(fat)}</b>
            <span class="pmeta2">交手胜率</span><b>{h2h*100:.0f}%</b>
          </div>
          <div style="margin-top:12px;padding-top:10px;border-top:1px dashed #22304d;
                      display:flex;justify-content:space-between;align-items:baseline">
            <span class="pmeta2">模拟倍数</span>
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
    odds_a = max(1.0, round(margin / max(p_model, 0.02), 2))
    odds_b = max(1.0, round(margin / max(1 - p_model, 0.02), 2))

    left, right = st.columns(2)
    left.markdown(card(m["a_name"], m["a_ioc"], m["form_a"], m["surf_a"], m["pts_a"],
                       m["fat_a"], m["h2h_a"], odds_a, "#3b82f6"), unsafe_allow_html=True)
    right.markdown(card(m["b_name"], m["b_ioc"], m["form_b"], m["surf_b"], m["pts_b"],
                        m["fat_b"], m["h2h_b"], odds_b, "#34d399"), unsafe_allow_html=True)

    winning_side = "A" if m["y"] == 1 else "B"
    winner = m[f"{winning_side.lower()}_name"]
    if ss["quiz_picked"] is None:
        st.caption(f"选对按模拟倍数返还积分（含本场使用的 {stake} 分），选错扣 {stake} 分。")
        for col, side, odds in zip(st.columns(2), ("A", "B"), (odds_a, odds_b)):
            name = m[f"{side.lower()}_name"]
            if col.button(f"选 {name} · {odds:.2f} 倍", key=f"quiz_{side}", use_container_width=True):
                correct = side == winning_side
                delta = round(stake * (odds - 1), 2) if correct else -stake
                ss["quiz_picked"] = side
                ss["quiz_total"] += 1
                ss["quiz_hit"] += int(correct)
                ss["quiz_odds"] = odds
                ss["quiz_stake"] = stake
                ss["quiz_hist"].append({"round": ss["quiz_total"], "hit": int(correct),
                                        "pick": name, "win": winner})
                ss["quiz_pnl"] = delta
                ss["bank"] += delta
                ss["pnl"] += delta
                st.rerun()
    else:
        picked = ss["quiz_picked"]
        winner_ioc = m[f"{winning_side.lower()}_ioc"]
        right_pick = picked == winning_side
        model_side = "A" if p_model >= 0.5 else "B"
        model_pick = m[f"{model_side.lower()}_name"]
        delta = ss["quiz_pnl"]
        verdict = review(picked, model_side, winning_side)

        st.markdown(f"""
        <div class="bcard" style="background:linear-gradient(180deg,#131c31,#0e1626);
             border:1px solid {'#22c55e' if right_pick else '#ef4444'};border-radius:14px;
             padding:18px 20px;margin-top:12px">
          <div style="display:flex;justify-content:space-between;align-items:baseline">
            <div style="font-size:15px;font-weight:700;color:{'#34d399' if right_pick else '#f87171'}">
              {'✓ 你选对了' if right_pick else '✗ 你选错了'}
            </div>
            <div style="font-size:26px;font-weight:800;color:{'#34d399' if delta >= 0 else '#f87171'}">
              {delta:+,.1f}
            </div>
          </div>
          <div style="margin-top:8px;color:#c8d6ec;font-size:14px">
            实际获胜：<b>{flag(winner_ioc)} {winner}</b> · 你选了 {m[picked.lower() + '_name']} · 使用 {ss['quiz_stake']} 分
          </div>
          <div style="margin-top:6px;color:#8fb3e0;font-size:13px">
            模型看好 <b>{model_pick}</b>（{max(p_model, 1 - p_model):.1%}）
             · {verdict}
          </div>
          <div style="margin-top:6px;color:#8fb3e0;font-size:13px">
            虚拟积分 <b>{ss['bank']:,.1f}</b>（累计 {ss['pnl']:+,.1f}）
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
            next_game(ss, len(pool))
            st.rerun()
        if c_btn2.button("重置练习", use_container_width=True):
            ss.update(bank=1000.0, pnl=0.0, quiz_total=0, quiz_hit=0, quiz_hist=[])
            next_game(ss, len(pool))
            st.rerun()

    st.caption("模拟倍数 = 0.95 ÷ 原版模型胜率，限制在 1.00 至 47.50 之间。仅用于历史回放，与实际体彩报价无关。")
