import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


def player_detail(ctx, pid):
    df, states = ctx["df"], ctx["states"]
    meta = load_players().get(pid, {})
    stt = states[pid]
    w = int((df["winner_id"] == pid).sum())
    l = int((df["loser_id"] == pid).sum())
    wr = w / (w + l) * 100 if (w + l) else 0

    dob = meta.get("dob", "")
    age = None
    if len(dob) == 8 and dob.isdigit():
        try:
            born = pd.Timestamp(f"{dob[:4]}-{dob[4:6]}-{dob[6:]}")
            end = df["tourney_date"].max()
            age = round((end - born).days / 365.25, 1)
        except Exception:
            age = None

    ht = meta.get("ht")
    hand = {"R": "右手", "L": "左手"}.get(meta.get("hand", ""), "—")

    if st.button("← 返回球员库"):
        if "player" in st.query_params:
            del st.query_params["player"]
        st.rerun()

    st.markdown(f"""
    <div style="background:radial-gradient(900px 300px at 15% -60%, #1b2c4a, #101a2c);
                border:1px solid #22304d;border-radius:18px;padding:24px 28px;margin-bottom:18px">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px">
        <div>
          <div style="font-size:30px;font-weight:900">{flag(stt['ioc'])} {stt['name']}</div>
          <div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:18px;font-size:13px;color:#c8d6ec">
            <div><span class="pmeta2">国籍：</span><b>{stt['ioc']}</b></div>
            <div><span class="pmeta2">年龄：</span><b>{f"{age:.1f}" if age else "—"} 岁</b></div>
            <div><span class="pmeta2">身高：</span><b>{f"{ht}cm" if ht else "—"}</b></div>
            <div><span class="pmeta2">持拍：</span><b>{hand}</b></div>
          </div>
        </div>
        <div style="text-align:right">
          <div style="font-size:34px;font-weight:900;color:#22d3ee">#{stt['rank'] or '—'}</div>
          <div class="pmeta2">{int(stt['pts']):,} 积分</div>
        </div>
      </div>
      <div style="display:flex;gap:44px;margin-top:20px">
        <div><div class="pmeta2">生涯战绩</div><b style="font-size:20px">{w}-{l}</b></div>
        <div><div class="pmeta2">胜率</div><b style="font-size:20px">{wr:.1f}%</b></div>
        <div><div class="pmeta2">近 10 场状态</div><b style="font-size:20px">{stt['form']*100:.0f}%</b></div>
        <div><div class="pmeta2">硬地 / 红土 / 草地</div><b style="font-size:20px">{stt['surf']['Hard']*100:.0f}% / {stt['surf']['Clay']*100:.0f}% / {stt['surf']['Grass']*100:.0f}%</b></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("六维雷达")
    dims = ["近 10 场", "硬地", "红土", "草地", "总胜率", "参赛量"]
    vals = [stt["form"], stt["surf"]["Hard"], stt["surf"]["Clay"], stt["surf"]["Grass"],
            wr / 100, min(1.0, (w + l) / 220)]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]], theta=dims + [dims[0]], fill="toself",
        fillcolor="rgba(34,211,238,.22)", line=dict(color="#22d3ee", width=2),
        marker=dict(size=6, color="#22d3ee"), name=stt["name"],
    ))
    fig.update_layout(
        polar=dict(bgcolor="rgba(0,0,0,0)",
                   radialaxis=dict(visible=True, range=[0, 1], showticklabels=False,
                                   gridcolor="rgba(34,48,77,.8)"),
                   angularaxis=dict(gridcolor="rgba(34,48,77,.8)",
                                    tickfont=dict(color="#9fb3d1", size=12))),
        showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
        margin=dict(l=40, r=40, t=20, b=20), height=380,
        hoverlabel=dict(bgcolor="#131c31", bordercolor="#22304d", font_color="#e6edf7"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def page_players(ctx, a, b):
    df, states = ctx["df"], ctx["states"]
    wins_all = df.groupby("winner_id").size()
    loss_all = df.groupby("loser_id").size()

    q = st.query_params.get("player")
    if q and str(q).isdigit() and int(q) in states:
        player_detail(ctx, int(q))
        return

    def profile(pid):
        stt = states[pid]
        w = int(wins_all.get(pid, 0))
        l = int(loss_all.get(pid, 0))
        tot = w + l
        return stt, w, l, tot, (w / tot if tot else 0.0)

    st.subheader("球员档案")
    d1, d2 = st.columns(2)
    for col, pid in ((d1, a), (d2, b)):
        stt, w, l, tot, wr = profile(pid)
        col.markdown(f"""
        <div class="pcard2" style="padding:18px 20px">
          <div class="prank">#{stt['rank'] or '—'}</div>
          <div class="pname2" style="font-size:18px">{flag(stt['ioc'])} {stt['name']}</div>
          <div class="pmeta2" style="margin:4px 0 12px">{stt['ioc']} · {int(stt['pts']):,} pts</div>
          <div style="display:flex;gap:26px;font-size:13px;color:#c8d6ec">
            <div><div class="pmeta2">战绩</div><b>{w}-{l}</b></div>
            <div><div class="pmeta2">胜率</div><b>{wr*100:.1f}%</b></div>
            <div><div class="pmeta2">近 10 场</div><b>{stt['form']*100:.0f}%</b></div>
          </div>
          <div class="pbar2" style="margin-top:12px"><div style="width:{wr*100:.0f}%"></div></div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("六维雷达")
    a_stt, a_w, a_l, a_tot, a_wr = profile(a)
    b_stt, b_w, b_l, b_tot, b_wr = profile(b)
    dims = ["近 10 场", "硬地", "红土", "草地", "总胜率", "参赛量"]

    fig = go.Figure()
    for stt, wr, tot, color, fill in (
        (a_stt, a_wr, a_tot, "#3b82f6", "rgba(59,130,246,.22)"),
        (b_stt, b_wr, b_tot, "#34d399", "rgba(52,211,153,.20)"),
    ):
        vals = [stt["form"], stt["surf"]["Hard"], stt["surf"]["Clay"],
                stt["surf"]["Grass"], wr, min(1.0, tot / 220)]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=dims + [dims[0]], fill="toself", fillcolor=fill,
            line=dict(color=color, width=2), marker=dict(size=5, color=color),
            name=f"{flag(stt['ioc'])} {stt['name']}",
        ))
    fig.update_layout(
        polar=dict(bgcolor="rgba(0,0,0,0)",
                   radialaxis=dict(visible=True, range=[0, 1], showticklabels=False,
                                   gridcolor="rgba(34,48,77,.8)", linecolor="rgba(34,48,77,.8)"),
                   angularaxis=dict(gridcolor="rgba(34,48,77,.8)", linecolor="rgba(34,48,77,.8)",
                                    tickfont=dict(color="#9fb3d1", size=12))),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(color="#c8d6ec")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c8d6ec", family="-apple-system, PingFang SC"),
        margin=dict(l=40, r=40, t=20, b=40), height=380,
        hoverlabel=dict(bgcolor="#131c31", bordercolor="#22304d", font_color="#e6edf7"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.subheader("球员数据库")
    st.caption("点任意球员卡片，进入他的专属档案（基本信息 + 六维雷达）")
    qtext = st.text_input("搜索球员名字", "")
    sort_by = st.radio("排序", ["排名", "积分", "胜率", "场次"], horizontal=True)

    pdb = []
    for pid, stt in states.items():
        w = int(wins_all.get(pid, 0))
        l = int(loss_all.get(pid, 0))
        if w + l == 0:
            continue
        pdb.append({"pid": pid, "name": stt["name"], "ioc": stt.get("ioc", ""),
                    "rank": stt["rank"] or 9999, "pts": stt["pts"],
                    "matches": w + l, "wr": w / (w + l)})

    pdf = pd.DataFrame(pdb)
    if qtext:
        pdf = pdf[pdf["name"].str.contains(qtext, case=False, na=False)]
    key = {"排名": "rank", "积分": "pts", "胜率": "wr", "场次": "matches"}[sort_by]
    pdf = pdf.sort_values(key, ascending=sort_by == "排名").head(24)

    cards = ""
    for r in pdf.itertuples(index=False):
        badge = f"#{int(r.rank)}" if r.rank < 9999 else "—"
        cards += (
            f'<a href="?app=1&page=Players&player={r.pid}" target="_self" class="pcard2" '
            f'style="display:block;text-decoration:none;color:inherit;cursor:pointer">'
            f'<div class="prank">{badge}</div>'
            f'<div class="pname2">{flag(r.ioc)} {r.name}</div>'
            f'<div class="pmeta2">{r.ioc} · {int(r.pts):,} pts · {int(r.matches)} 场</div>'
            f'<div class="pbar2"><div style="width:{r.wr*100:.0f}%"></div></div>'
            f'<div class="pmeta2">胜率 {r.wr*100:.0f}%</div></a>'
        )
    st.markdown(f'<div class="pdb">{cards}</div>', unsafe_allow_html=True)

