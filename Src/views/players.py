from html import escape
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from views.charts import elo_chart
from core import ROOT, flag, load_players, h2h_rate

COLORS = ("#d7fc49", "#69e7d6")
from skills_tennis import DIMS, badge


@st.cache_data
def photos(stamp):
    return (
        pd.read_csv(ROOT / "Data/player_photos.csv").set_index("pid").to_dict("index")
    )


def portrait(pid, name):
    row = photos((ROOT / "Data/player_photos.csv").stat().st_mtime_ns).get(pid)
    initials = escape("".join(w[0] for w in name.split()[:2]).upper())
    photo = ""
    credit = ""
    if row:
        src = escape(row["photo"], quote=True)
        link = escape(row["source"], quote=True)
        source = "ESPN" if "espncdn.com/" in src else "Wikimedia Commons"
        photo = f'<div role="img" aria-label="{escape(name)}" style="position:absolute;inset:0;background:url(&quot;{src}&quot;) center bottom / contain no-repeat"></div>'
        credit = f'<a href="{link}" target="_blank" rel="noopener noreferrer" style="position:absolute;bottom:6px;right:8px;color:white;background:#081226b0;border-radius:5px;padding:2px 7px;font-size:10px">照片 · {source} ↗</a>'
    return f'<div style="height:192px;position:relative;display:grid;place-items:center;overflow:hidden;background:radial-gradient(ellipse at 50% 90%,#317164,#0d272b 85%)"><span style="font-weight:800;font-size:34px;color:#7196bd">{initials}</span>{photo}{credit}</div>'


def card(pid, record, color, end):
    s, w, l, _, wr = record
    meta = load_players().get(pid, {})
    dob = pd.to_datetime(meta.get("dob", ""), format="%Y%m%d", errors="coerce")
    age = (
        end.year - dob.year - ((end.month, end.day) < (dob.month, dob.day))
        if pd.notna(dob)
        else None
    )
    details = " · ".join(
        filter(
            None,
            [
                f"{age} 岁" if age else "",
                f"{meta['ht']} cm" if meta.get("ht") else "",
                {"R": "右手持拍", "L": "左手持拍"}.get(meta.get("hand")),
            ],
        )
    )
    st.markdown(
        f"""
<div style="overflow:hidden;border:1px solid #253b59;border-radius:18px;background:linear-gradient(#143633,#0c2225)">
{portrait(pid, s["name"])}
<div style="padding:16px 20px 19px">
<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:21px;font-weight:800;color:#edf5ff"><span>{flag(s["ioc"])} {escape(s["name"])}</span><span style="color:{color}">#{s["listed"] or "—"}</span></div>
<div style="font-size:13px;margin:6px 0;color:#a8c1df">{details}</div>
<div style="margin:8px 0">{badge(s["skill"])}　{escape(s["skill"]["tag"])}</div>
<div class="pmeta2">{s["points_display"]} 积分 · 最近赛事 {s["last"]:%Y-%m-%d}</div>
<div style="display:flex;justify-content:space-between;margin-top:16px;color:#e0ecff;font-size:19px">
<div><div class="pmeta2">战绩</div><b>{w}–{l}</b></div>
<div><div class="pmeta2">胜率</div><b style="color:{color}">{wr:.1%}</b></div>
<div><div class="pmeta2">近 10 场状态</div><b>{s["form"]:.0%}</b></div>
</div>
<div class="pbar2"><div style="width:{wr:.2%};background:{color}"></div></div>
</div></div>
""",
        unsafe_allow_html=True,
    )


def radar(records):
    fig = go.Figure()
    for (s, _, _, tot, wr), color, fill in zip(
        records, COLORS, ("rgba(215,252,73,.20)", "rgba(105,231,214,.16)")
    ):
        vals = [s["skill"][k] / 100 for k in DIMS]
        hints = [f"{v * 100:.0f} 分" for v in vals]
        fig.add_trace(
            go.Scatterpolar(
                r=vals + vals[:1],
                theta=DIMS + DIMS[:1],
                name=s["name"],
                text=hints + hints[:1],
                hovertemplate="%{theta} · %{text}<extra>%{fullData.name}</extra>",
                fill="toself",
                fillcolor=fill,
                line=dict(color=color, width=2.5),
                marker=dict(size=6),
            )
        )
    fig.update_layout(
        height=370 if len(records) == 1 else 435,
        margin=dict(l=70, r=70, t=34, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d1e2fa"),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                range=[0, 1],
                showticklabels=False,
                ticks="",
                showline=False,
                gridcolor="#355252",
            ),
            angularaxis=dict(
                gridcolor="#355252", linecolor="#355252", tickfont=dict(size=13)
            ),
        ),
        showlegend=len(records) > 1,
        legend=dict(orientation="h", y=-0.09, x=0.5, xanchor="center", yanchor="top"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def page_players(ctx, ids, label):
    df, states = ctx["df"], ctx["states"]
    wins_all = df.groupby("winner_id").size()
    loss_all = df.groupby("loser_id").size()
    q = st.query_params.get("player", "")
    initial = int(q) if q.isdigit() and int(q) in states else ids[0]
    left, right = st.columns(2)
    a = left.selectbox(
        "查看球员",
        ids,
        index=ids.index(initial),
        format_func=label.get,
        key=f"profile_{initial}",
    )
    b = right.selectbox(
        "选择对手（可选）",
        [i for i in ids if i != a],
        index=None,
        placeholder="选择对手，开启双人对比",
        format_func=label.get,
        key=f"opponent_{a}",
    )
    people = [a] if b is None else [a, b]
    records = []
    for pid in people:
        w, l = int(wins_all.get(pid, 0)), int(loss_all.get(pid, 0))
        records.append((states[pid], w, l, w + l, w / max(w + l, 1)))
    if b is None:
        left, right = st.columns([1, 1.12], gap="large")
        with left:
            card(a, records[0], COLORS[0], df.tourney_date.max())
        with right:
            st.markdown("#### 个人六维雷达")
            radar(records)
    else:
        for col, pid, rec, color in zip(st.columns(2), people, records, COLORS):
            with col:
                card(pid, rec, color, df.tourney_date.max())
        _, wa, wb = h2h_rate(ctx["h2h"], a, b)
        st.markdown("#### 双人六维对比")
        st.caption(
            f"交手 {wa + wb} 场 · {states[a]['name']} {wa} 胜 · {states[b]['name']} {wb} 胜"
        )
        radar(records)
    st.caption(
        "2024–2026 · 六维分数是球员库内的百分位。OVR 为综合能力分，不代表获胜概率。"
    )
    with st.expander("查看六维评分与 OVR 算法"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "球员": states[i]["name"],
                        **{k: states[i]["skill"][k] for k in DIMS + ["ovr", "sample"]},
                    }
                    for i in people
                ]
            ).rename(columns={"sample": "非弃权场次", "ovr": "OVR"}),
            hide_index=True,
        )
        st.write(
            "发球、接发各占 24%，按得分率衡量。关键分取破发点挽救率，稳定性取发接球得分率之和的波动程度，近期状态取近 10 场胜率，场地适应取三种场地最低胜率。四项权重依次为 14%、10%、14%、14%。"
        )
        st.caption(
            "小样本已平滑。弃权不计入能力分。标签取相对最强项，金色 ≥80、银色 ≥60，其余为青色。"
        )
    with st.expander("查看赛季实力走势 · Elo"):
        timeline = elo_track(df)
        curve = (
            timeline.reindex(columns=people)
            .ffill()
            .rename(columns={i: states[i]["name"] for i in people})
        )
        elo_chart(curve)
        st.caption(
            "展示 2024 年起的月末综合 Elo，初始 1500，K=32。按赛事起始日和轮次更新，跳过弃权，未参赛月份沿用上期。该图独立于长期预测特征。"
        )
    with st.expander("Glicko-2 实力与打法"):
        info = pd.DataFrame(
            [{"球员": states[i]["name"], **states[i]["formlab"]} for i in people]
        )
        st.dataframe(
            info.iloc[:, :6]
            .rename(
                columns={
                    "rating": "实力",
                    "rd": "评级偏差",
                    "vol": "波动率",
                    "style": "打法",
                    "samples": "技术样本",
                }
            )
            .round({"实力": 1, "评级偏差": 1, "波动率": 5}),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "评级偏差越大，实力估计越不确定。波动率描述实力变化幅度。打法由六项技术比率聚类，近场权重更高。"
        )
        if len(info.columns) > 6:
            rates = info.set_index("球员").iloc[:, 5:].T
            st.dataframe(rates.style.format("{:.1%}"), width="stretch")
        if len(people) == 2 and info["style"].nunique() == 2:
            pairs = pd.read_csv(ROOT / "Data/style_pairs.csv")
            subset = pairs[
                (pairs.A == info["style"].iloc[0]) & (pairs.B == info["style"].iloc[1])
            ]
            if len(subset):
                m = subset.iloc[0]
                st.write(
                    f"2026 年{m.A}型对阵{m.B}型共 {int(m['size'])} 场，前者胜率 {m['mean']:.1%}。该比例没有控制球员实力差。"
                )
    saved = st.session_state.setdefault(
        "favorites",
        {
            int(t)
            for t in st.query_params.get("fav", "").split(",")
            if t.isascii() and t.isdigit() and len(t) < 10 and int(t) in states
        },
    )
    if st.button("★ 取消收藏" if a in saved else "☆ 收藏这位球员", key=f"fav{a}"):
        saved.symmetric_difference_update({a})
        st.query_params["fav"] = ",".join(map(str, sorted(saved)))
        st.rerun()
    st.divider()
    fav_query = "&fav=" + ",".join(map(str, sorted(saved))) if saved else ""
    st.subheader("球员数据库")
    st.caption(
        "点击卡片查看档案。奖杯为 2024–2026 年库内巡回赛单打决赛获胜次数。排名和积分使用 ESPN 2026-12-17 快照，未匹配显示 —。"
    )
    titles = df[
        (df["round"] == "F") & df.tourney_level.isin(["G", "M", "A", "F"])
    ].winner_id.value_counts()
    qtext = st.text_input("搜索球员名字", "")
    sort_by = st.radio("排序", ["排名", "OVR", "积分", "胜率", "场次"], horizontal=True)

    pdb = []
    for pid, stt in states.items():
        w = int(wins_all.get(pid, 0))
        l = int(loss_all.get(pid, 0))
        if w + l == 0:
            continue
        pdb.append(
            {
                "pid": pid,
                "name": stt["name"],
                "ioc": stt.get("ioc", ""),
                "rank": stt["listed"] or 9999,
                "pts": int(stt["points_display"].replace(",", ""))
                if stt["listed"]
                else -1,
                "ovr": stt["skill"]["ovr"],
                "matches": w + l,
                "wr": w / (w + l),
                "last": stt["last"],
            }
        )

    pdf = pd.DataFrame(pdb)
    if st.toggle(
        f"只看收藏 · {len(saved)}",
        help="收藏随球员卡片链接保留，分享链接时会包含收藏的球员编号。",
    ):
        pdf = pdf[pdf.pid.isin(saved)]
    if qtext:
        pdf = pdf[pdf["name"].str.contains(qtext, case=False, na=False, regex=False)]
    key = {
        "OVR": "ovr",
        "排名": "rank",
        "积分": "pts",
        "胜率": "wr",
        "场次": "matches",
    }[sort_by]
    pdf = pdf.sort_values(key, ascending=sort_by == "排名", kind="stable")
    if pdf.empty:
        st.info("没有找到这位球员，请试试英文姓氏。")
        return
    pages = (len(pdf) + 23) // 24
    if pages > 1:
        page = st.selectbox(
            f"共 {len(pdf)} 位球员 · 每页 24 位",
            range(1, pages + 1),
            key=f"directory_{sort_by}_{qtext}",
            format_func=lambda n: f"第 {n} / {pages} 页",
        )
        pdf = pdf.iloc[(page - 1) * 24 : page * 24]
    directory = photos((ROOT / "Data/player_photos.csv").stat().st_mtime_ns)
    st.markdown(
        """<style>
.pdb.profiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,208px),1fr));gap:16px}
.pdb.profiles .pcard2{display:flex;flex-direction:column;min-width:0;padding:0;overflow:hidden;text-decoration:none;color:inherit}
.profiles .headshot{position:relative;height:146px;display:grid;place-items:center;background:radial-gradient(ellipse at 50% 100%,#29577e,#111d33);color:#85aacc;font-size:26px;font-weight:800;overflow:hidden}
.profiles .headshot img{position:absolute;inset:0;height:100%;width:100%;object-fit:contain;object-position:center bottom;transition:transform .2s ease}
.profiles .headshot img.action{object-fit:cover;object-position:50% 25%}
.profiles .pcard2:hover img{transform:scale(1.035)}
.profiles .prank{background:#091629df;color:#b8dcff;font-size:12px;right:8px;top:8px}
.profiles .summary{padding:13px 14px;display:flex;flex-direction:column;flex:1}
.profiles .pname2{line-height:1.35;margin-bottom:6px;overflow-wrap:anywhere}
.profiles .stats{display:flex;justify-content:space-between;align-items:center;padding-top:12px;margin-top:auto;font-size:12px;color:#abc3e1}
.profiles .stats b{color:#50d9ee;font-size:15px}
@media(max-width:600px){.pdb.profiles{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.profiles .headshot{height:124px}.profiles .summary{padding:10px}.profiles .pname2{font-size:14px}}
</style>""",
        unsafe_allow_html=True,
    )
    cards = []
    for r in pdf.itertuples(index=False):
        rank_badge = f"#{int(r.rank)}" if r.rank < 9999 else "—"
        row = directory.get(r.pid)
        initials = escape("".join(w[0] for w in r.name.split()[:2]).upper())
        image = ""
        if row:
            src = escape(row["photo"], quote=True)
            style = "studio" if "espncdn.com/" in src else "action"
            image = f'<img loading="lazy" decoding="async" class="{style}" alt="" src="{src}">'
        stat = states[r.pid]["skill"]
        style = states[r.pid]["formlab"]["style"]
        tier = "gold" if r.ovr >= 80 else "silver" if r.ovr >= 60 else "jade"
        values = "".join(f"<span>{key} <b>{stat[key]}</b></span>" for key in DIMS)
        fav = "★ " if r.pid in saved else ""
        courts = states[r.pid]["surf"]
        surface = {"Hard": "硬地", "Clay": "红土", "Grass": "草地"}[
            max(courts, key=courts.get)
        ]
        cards.append(
            f'<a href="?app=1&page=Players&player={r.pid}{fav_query}" target="_self" class="pcard2 collectible {tier}">'
            f'<div class="headshot"><span aria-hidden="true">{initials}</span>{image}<div class="prank">{rank_badge}</div><div style="position:absolute;left:6px;top:6px;line-height:1">{badge(states[r.pid]["skill"])}</div></div>'
            f'<div class="summary"><div class="pname2">{fav}{flag(r.ioc)} {escape(r.name)}</div>'
            f'<div class="specialty">{style} · {surface}　{("🏆 " + str(titles[r.pid])) if r.pid in titles else ""}</div><div class="abilities">{values}</div>'
            f'<div class="pmeta2">{r.ioc} · {states[r.pid]["points_display"]} 积分 · {int(r.matches)} 场</div>'
            f'<div class="stats"><span>胜率</span><b>{r.wr:.1%}</b></div>'
            f'<div class="pbar2"><div style="width:{r.wr * 100:.1f}%"></div></div>'
            f'<div class="pmeta2">最近赛事 {r.last:%Y-%m-%d}</div></div></a>'
        )
    st.markdown(
        '<div class="pdb profiles">' + "".join(cards) + "</div>", unsafe_allow_html=True
    )
    st.caption("照片来自 ESPN 和 Wikimedia Commons。点击卡片可在档案中查看照片来源。")


@st.cache_data
def elo_track(df):
    from collections import defaultdict

    scores = defaultdict(lambda: 1500.0)
    rows = []
    stage = df["round"].map(
        dict(R128=1, R64=2, R32=3, RR=3, R16=4, QF=5, SF=6, F=7, BR=7)
    )
    for t in (
        df.assign(stage=stage)
        .sort_values(["tourney_date", "stage", "match_num"])
        .itertuples()
    ):
        if "W/O" in str(t.score):
            continue
        i, j = t.winner_id, t.loser_id
        change = 32 / (1 + 10 ** ((scores[i] - scores[j]) / 400))
        scores[i] += change
        scores[j] -= change
        for k in (i, j):
            rows.append([t.tourney_date.to_period("M").to_timestamp(), k, scores[k]])
    return pd.DataFrame(rows, columns=["月份", "球员", "Elo"]).pivot_table(
        index="月份", columns="球员", values="Elo", aggfunc="last"
    )
