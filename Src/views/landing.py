from html import escape
import pandas as pd
from core import ROOT
import streamlit as st
from court_theme import lines


def cover_images():
    import base64

    out = {}
    for k in ("djokovic", "federer", "nadal"):
        f = ROOT / "Assets" / "cover" / f"{k}.jpg"
        if f.exists():
            out[k] = base64.b64encode(f.read_bytes()).decode()
    return out


def render_landing(df):
    n = len(df)
    players = len(set(df["winner_id"]) | set(df["loser_id"]))
    d0, d1 = df["tourney_date"].min(), df["tourney_date"].max()

    imgs = cover_images()
    posters = "".join(f'<div><img alt="{k}" src="data:image/jpeg;base64,{src}"></div>' for k, src in imgs.items())
    st.markdown(
        f"""
<div class="splash">{lines()}<div class="posters">{posters}</div>
<div class="splash-title"><small>ATP TOUR　 /　 MATCH INTELLIGENCE</small>
<strong>TENNIS<br><em>LAB</em><span class="ball"></span></strong>
<p>球员档案 · 对战预测 · 赛事复盘</p>
<div class="tl-author">作者　<b>nieyutong0304</b></div></div></div>
<div class="landing" style="padding-top:22px">
      <div class="stats">
        <div><b>{n:,}</b><span>场近期比赛</span></div>
        <div><b>{players}</b><span>名球员</span></div>
        <div><b>{d0:%Y.%m} – {d1:%Y.%m}</b><span>数据区间</span></div>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    links = [
        ("Match%20Lab", "01", "对战预测"),
        ("Slam%20Lab", "02", "签表与奖金"),
        ("Players", "03", "球员收藏"),
        ("AI%20Coach", "04", "智能分析师"),
    ]
    shortcuts = "".join(
        f'<a target="_self" href="?app=1&page={page}"><small>{i}　/</small> {name}　↗</a>' for page, i, name in links
    )
    st.markdown(f'<nav class="fastlane">{shortcuts}</nav>', unsafe_allow_html=True)
    paired = pd.read_csv(ROOT / "Outputs/rank_comparison.csv").iloc[-1]
    st.markdown(
        f"""
<section class="tl-why">
<div><small>为什么选 TENNIS LAB</small>
<h3>模型比只看排名准多少？</h3>
<p>选定两位球员，换个场地看胜率如何变化，再用历史赛果检验判断。</p>
<a href="?app=1&amp;page=Model%20%26%20Backtest" target="_self">查看同场回测 ↗</a></div>
<div class="tl-result"><small>{paired.year:.0f} 年 · 同一批 {paired.n:,.0f} 场比赛</small>
<div>只看排名 {paired.rank_hits / paired.n:.2%}　→　双模融合 {paired.model_hits / paired.n:.2%}</div>
<b>多判断对 {paired.net:.0f} 场</b><br><small>仅比较双方赛前排名已知且不同的比赛</small></div>
</section>""",
        unsafe_allow_html=True,
    )
    ranks = pd.read_csv(ROOT / "Data/ranking_20261217.csv").head(10)
    photos = pd.read_csv(ROOT / "Data/player_photos.csv").set_index("pid").photo.to_dict()
    metrics = pd.read_csv(ROOT / "Outputs/current_metrics.csv")
    row = metrics[(metrics["年份"] == 2026) & (metrics["模型"] == "双模融合")].iloc[0]
    left, right = st.columns([1.12, 1])
    with left:
        st.subheader("男子单打 · TOP 10")
        st.caption("ESPN 排名快照　/　2026.12.17")
        items = []
        for r in ranks.itertuples():
            items.append(
                f'<a target="_self" class="leader" href="?app=1&page=Players&player={r.pid}"><b>{r.rank:02}</b><img loading="lazy" src="{escape(photos[r.pid])}" alt=""><span>{escape(r.name)}</span><small>{r.points:,}</small></a>'
            )
        st.markdown('<div class="ladder">' + "".join(items) + "</div>", unsafe_allow_html=True)
    with right:
        st.subheader("赛季速览")
        st.markdown(
            f'<a class="spotlight" target="_self" href="?app=1&page=Match%20Lab"><small>HEAD TO HEAD　 /　模拟对决</small><strong>{escape(ranks.name.iloc[0])}<br><i>VS</i> {escape(ranks.name.iloc[1])}</strong>比较前三种场地的胜率　↗</a>'.replace(
                "前三种", "三种"
            ),
            unsafe_allow_html=True,
        )
        st.markdown("#### 四大满贯 · 2026 男单冠军")
        finals = df[(df.tourney_date.dt.year == 2026) & (df.tourney_level == "G") & (df["round"] == "F")].sort_values(
            "tourney_date"
        )
        champs = []
        for event, tone, game in zip(
            ["澳网", "法网", "温网", "美网"],
            ["#4ea7ee", "#ec8555", "#97ce77", "#978bea"],
            finals.itertuples(),
        ):
            champs.append(
                f'<a target="_self" class="champ" style="border-left:4px solid {tone}" href="?app=1&page=Slam%20Lab&event={game.tourney_date.month}"><b>{event}</b>　{escape(game.winner_name)}<small>模拟 ↗</small></a>'
            )
        st.markdown("".join(champs), unsafe_allow_html=True)
        st.markdown(
            f'<a class="spotlight report" target="_self" href="?app=1&page=Model%20%26%20Backtest"><small>2026　/　双模融合回测</small><strong>{row["准确率"]:.2%}</strong>命中 {row["命中"]:,} / {row["评估场次"]:,} 场　·　查看误判 ↗</a>',
            unsafe_allow_html=True,
        )
    st.caption("近期状态榜 · 截至最新赛事，取近 90 天有出场且至少有十场记录的球员。")
    last = df[~df.score.fillna("").str.contains("W/O")].sort_values(["tourney_date", "match_num"])
    played = pd.concat(
        [
            last[[side + "_id", side + "_name", "tourney_date", "match_num"]]
            .set_axis(["id", "球员", "日期", "顺序"], axis=1)
            .assign(胜=won)
            for side, won in [("winner", 1), ("loser", 0)]
        ]
    ).sort_values(["日期", "顺序"])
    form = (
        played.groupby("id")
        .tail(10)
        .groupby("id")
        .agg(
            球员=("球员", "last"),
            近十场胜场=("胜", "sum"),
            场数=("胜", "size"),
            最近赛事=("日期", "max"),
        )
    )
    form = (
        form[(form.场数 == 10) & (form.最近赛事 >= d1 - pd.Timedelta(days=90))]
        .sort_values(["近十场胜场", "最近赛事"], ascending=False)
        .head(5)
        .drop(columns="场数")
    )
    form["最近赛事"] = form.最近赛事.dt.date
    st.dataframe(form, hide_index=True, width="stretch")
