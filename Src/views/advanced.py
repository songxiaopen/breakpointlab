from scoreline import show_score
from court_theme import score
from depth import files
from datetime import date
import streamlit as st
from views.charts import horizontal_bars
from rank_comparison import compare_rankings
import pandas as pd
import numpy as np
from ensemble import ROOT, LABELS, NAMES, matchup, run, sources
from core import SURF_CN, SURFACES
from ai import AIError, call_llm


@st.cache_resource(show_spinner="正在回放正赛、挑战赛与资格赛并训练模型，首次加载约半分钟…")
def trained(signature):
    return run()


def bundle():
    return trained(
        tuple(
            p.stat().st_mtime_ns
            for p in [
                *sources(ROOT),
                *files(ROOT),
                ROOT / "Src" / "depth.py",
                ROOT / "Src" / "ensemble.py",
            ]
        )
    )


def confidence_table(bands):
    # Only send aggregate columns. Arrow can serialize attrs (including NaN
    # rank gaps from individual games) into JSON metadata read by browsers.
    summary = pd.DataFrame(bands.to_dict(orient="list"))
    return summary.style.format({k: "{:.2%}" for k in ["覆盖率", "平均信心", "命中率"]}, na_rep="—")


def diagnostics():
    _, players, weights, metrics, day, total, bands = bundle()
    st.subheader("长期模型 · 逐年回测")
    st.caption(f"2010 至 {date.fromordinal(day)} · {total:,} 场 · 按赛事起始日分年，保留退赛及弃权。")
    st.caption(f"额外使用 {next(iter(players.values())).support:,} 条资格赛与挑战赛记录估计实力，未计入评估场次。")
    current = metrics[metrics["模型"] == "双模融合"]
    old = pd.read_csv(ROOT / "Outputs" / "stage2.csv")
    for col, (_, r) in zip(st.columns(2), current.iterrows()):
        col.metric(
            f"{r['年份']} · 双模融合全场准确率",
            f"{r['准确率']:.2%}",
            f"命中 {r['命中']} / {r['评估场次']} 场",
            delta_color="off",
        )
    st.markdown("#### 如果每场都选排名更高的人？")
    st.caption("只比较双方赛前排名已知且不同的比赛。上方全场指标还包含未进入对照的比赛。")
    paired = compare_rankings(bands.attrs["games"])
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "年份": str(r.year),
                    "同场样本": r.n,
                    "只看排名": f"{r.rank_hits / r.n:.2%}",
                    "双模融合": f"{r.model_hits / r.n:.2%}",
                    "差值（百分点）": f"{100 * r.net / r.n:+.2f}",
                    "净多命中": r.net,
                }
                for r in paired.itertuples()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    with st.expander("两种判断不一致时，谁猜对了？"):
        for r in paired.itertuples():
            st.write(
                f"{r.year} 年，双方判断不同的 {r.model_only + r.rank_only} 场中，模型独自命中 {r.model_only} 场，排名法独自命中 {r.rank_only} 场。另有 {r.excluded} 场因缺排名或同排名未纳入对照。"
            )
        st.caption("排名法使用比赛记录中的当时排名。比较对象不包含其他平台的预测。")
    with st.expander("技术实验 · Glicko-2 与打法聚类"):
        baseline = metrics[metrics["模型"].isin(["CatBoost", "双模融合"])].drop(columns=["训练场次", "命中"])
        compare = pd.concat([baseline, pd.read_csv(ROOT / "Data/style_backtest.csv")]).sort_values(["年份", "模型"])
        st.dataframe(
            compare.style.format({"准确率": "{:.2%}", "AUC": "{:.4f}", "Brier": "{:.4f}"}),
            hide_index=True,
            width="stretch",
        )
        st.write(
            "每周更新 Glicko-2，初始分 1500、偏差 350、波动率 0.06。每个测试年前用此前历史的六项发接球指标拟合四类 K-Means，叠加双方类型组合、技术差和评级差训练 CatBoost。新模型两年均未超越双模融合。"
        )
        pairs = pd.read_csv(ROOT / "Data/style_pairs.csv")
        st.markdown("**2026 年 · 行对列的历史胜率**")
        st.dataframe(
            pairs.pivot(index="A", columns="B", values="mean").style.format("{:.1%}"),
            width="stretch",
        )
        st.caption("按赛前分组，双向计数，同类对阵恒为 50%。不同实力和场地构成会影响结果，不能据此认定克制。")
    st.markdown("#### 2026 年 · 更新前后分段回测")
    st.dataframe(
        pd.DataFrame(bands.attrs["periods"]).style.format({"准确率": "{:.2%}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "6 月 8 日至 11 月 29 日的新增正赛来自 TennisMyLife。资格赛及挑战赛数据截至 6 月 1 日。第二阶段快照仅覆盖至法网。"
    )
    with st.expander("第二阶段回测快照"):
        st.dataframe(
            old.style.format({"准确率": "{:.2%}", "AUC": "{:.4f}", "Brier": "{:.5f}"}),
            hide_index=True,
            width="stretch",
        )
    st.dataframe(
        metrics.style.format({"年份": "{:d}", "准确率": "{:.2%}", "AUC": "{:.4f}", "Brier": "{:.5f}"}),
        hide_index=True,
        width="stretch",
    )
    st.markdown("#### 双模融合在不同信心区间的表现")
    st.caption("信心取双方较高的预测概率。各档按左闭右开划分，最后一档包含 100%。单档命中率只适用于该档比赛。")
    st.dataframe(
        confidence_table(bands),
        hide_index=True,
        width="stretch",
    )
    with st.expander("查看融合权重与回测方法"):
        for year, w in weights.items():
            st.write(f"{year} 年 · " + " / ".join(f"{n} {v:.2%}" for n, v in zip(NAMES, w)))
        st.write(
            "2010–2011 年初始化状态，2012 年起进入训练。逐年扩展训练集，双模融合固定平均逻辑回归和 CatBoost 概率。近期加权将历史样本权重按每年 0.83 倍衰减。动态融合用上一年留出的预测最小化 Brier 误差并轻微正则化权重。纯 Elo 分支按综合 70%、场地 30% 混合。"
        )
        st.write(
            "长期能力按赛事起始日冻结，本届表现仅使用同一赛事已结束的更早轮次，排除循环赛与戴维斯杯的轮次更新。不同赛事可能跨周重叠，日期精度有限。弃权计入退赛与休赛背景，不更新实力评分。概率保留 12 位小数，完全持平时按较小球员 ID 判定。2026 年已用于比较模型，仍需未来比赛确认。"
        )
    from views.extras import errors

    errors(bands.attrs["games"])
    st.download_button(
        "下载长期模型回测表",
        metrics.to_csv(index=False).encode("utf-8-sig"),
        "ATP_backtest.csv",
    )
    st.divider()


def surface_comparison(data, a, b, j, sa, c, p):
    st.markdown("#### 更换场地")
    displayed = {}
    for col, surface in zip(st.columns(3), SURFACES):
        q = matchup(data, a, b, surface)[0, j]
        displayed[SURF_CN[surface]] = f"{q:.1%}"
        col.metric(SURF_CN[surface], displayed[SURF_CN[surface]], f"{100 * (q - p):+.1f} 个百分点")
    st.caption(f"各场地显示 {sa} 的胜率，变化量相对于当前{SURF_CN[c]}。")
    return displayed


def panel(ctx, a, b, c):
    data = bundle()
    _, players, weights, _, day, total, _ = data
    sa, sb = [ctx["states"][i]["name"] for i in (a, b)]
    st.caption(
        f"2010 至 {date.fromordinal(day)} · {total:,} 场历史记录 · 模拟新赛事首轮，双方均按直接入围处理，本届前轮统计归零"
    )
    for i, name in [(a, sa), (b, sb)]:
        if i not in players:
            st.warning(f"{name} 无可用历史数据")
            return
        if day - players[i].last > 180:
            st.warning(f"{name} 的最近赛事距数据截止已超过 180 天，预测需谨慎。")
    choice = st.radio("预测模型", NAMES[::-1], horizontal=True)
    j = NAMES.index(choice)
    results = matchup(data, a, b, c)
    p = results[0, j]
    score(ctx, a, b, p, c, choice)
    ra, rb = ctx["states"][a]["listed"], ctx["states"][b]["listed"]
    if ra and rb and ra != rb:
        underdog, chance = (sa, p) if ra > rb else (sb, 1 - p)
        if chance >= 0.4:
            st.info(f"爆冷观察 · 排名靠后的 {underdog} 获胜概率为 {chance:.1%}，达到 40% 提示线。")
    summary = show_score(ctx, a, b, c, p)
    st.markdown("#### 各模型给出的胜率")
    for offset in (0, 3):
        for col, name, value in zip(st.columns(3), NAMES[offset:], results[0, offset:]):
            col.metric(name, f"{value:.1%}")
    st.caption(
        f"上方均为 {sa} 的胜率。双模融合各取一半逻辑回归与 CatBoost 概率。动态融合权重按 2025 年回测确定，"
        + "、".join(f"{n} {v:.1%}" for n, v in zip(NAMES, weights[2026]))
        + "。近期加权更重视近年比赛。"
    )
    effects = pd.Series((p - results[1:, j]) * 100, index=LABELS)
    effects = effects.loc[effects.abs().sort_values(ascending=False).index[:5]]
    st.markdown("#### 哪些差异影响预测？")
    st.caption(f"将单个特征差设为零，显示 {sa} 原胜率与新胜率之差（百分点）。正值有利于该球员，各项不能直接相加。")
    horizontal_bars(effects, signed=True)
    surface_comparison(data, a, b, j, sa, c, p)
    st.subheader("赛前解读")
    k = effects.index[0]
    st.write(
        f"{choice} 更看好 {sa if p >= 0.5 else sb}。若双方的{k}相同，{sa} 的预计胜率将从 {p:.1%} 变为 {p - effects[k] / 100:.1%}。六种预测的最大差距为 {np.ptp(results[0]) * 100:.1f} 个百分点。"
    )
    cfg = st.session_state.get("llm")
    question = st.selectbox(
        "战术分析角度",
        ["决定胜负的因素", "弱势方如何争取机会", "预测可能在哪些地方出错"],
    )
    if not cfg:
        st.caption("当前为数据解读。配置 AI 服务后可按所选角度生成战术分析。")
    if cfg and st.button("生成 AI 战术解读"):
        prompt = (
            f"{sa} 对 {sb}，{SURF_CN[c]}，{choice} 给前者胜率 {p:.2%}。"
            f"分析角度：{question}。另有独立模拟：{summary}。请区分两种方法。"
            f"逐项拉平前减去拉平后的胜率差（百分点）{effects.round(2).to_dict()}。"
            "仅依据这些数据用中文解释预测和不确定性，不作因果推断或编造伤病。"
        )
        try:
            st.write(call_llm(prompt, cfg))
        except AIError as exc:
            st.warning(str(exc))
