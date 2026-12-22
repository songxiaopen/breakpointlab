"""Grounded local answers with optional language-model interpretation."""

import re
import pandas as pd
import streamlit as st
from ai import AIError, call_llm
from core import ROOT, SURF_CN
from skills_tennis import DIMS
from views.slams import payout, SURFACES

ALIASES = {
    206173: ["辛纳", "辛那"],
    100644: ["兹维列夫", "紫薇"],
    207989: ["阿尔卡拉斯", "阿卡"],
    104925: ["德约", "小德"],
    210097: ["谢尔顿"],
    106421: ["梅德韦杰夫", "梅总"],
}


def mentioned(q, states):
    matches = []
    for pid, s in states.items():
        name = s["name"].lower()
        for word in [name, name.split()[-1], *ALIASES.get(pid, [])]:
            match = re.search(
                re.escape(word)
                if not word.isascii()
                else r"\b" + re.escape(word) + r"\b",
                q.lower(),
            )
            if match:
                matches.append((match.start(), pid))
                break
    return [i for _, i in sorted(matches)]


def facts(q, states, a, b, court, result):
    people = mentioned(q, states)
    if not people and "后者" in q and "前者" not in q:
        people = [b]
    if people:
        a = people[0]
        b = people[1] if len(people) > 1 else (b if a != b else None)
    ids = [a] + ([b] if b and b != a else [])
    event = next((e for e in SURFACES if e in q), None)
    c = next((k for k, v in SURF_CN.items() if v in q), SURFACES.get(event, court))
    name = states[a]["name"]
    if "奖金" in q or "收入" in q or "夺冠" in q or "签表" in q:
        if "前十" in q or "前10" in q or "分布" in q or "集中" in q:
            money = pd.read_csv(ROOT / "Data/prizes_20261214.csv")["合计"].sort_values(
                ascending=False
            )
            top = 10 if "分布" not in q else 100
            return (
                f"按全年单双打合计奖金排序，前 {top} 人占全榜 {money.iloc[:top].sum() / money.sum():.2%}。榜单不含赞助和参赛成本。",
                f"ATP 奖金榜 · 2026-12-14 · {len(money):,} 人",
                None,
            )
        if not result or (event and event != result[0]):
            return (
                "请在 Slam Lab 选择对应赛事并抽签，然后从侧栏切回本页。我会读取那次模拟的晋级概率。",
                "本次会话尚无对应签表",
                None,
            )
        ev, n, seed, focus, (order, odds, _, _) = result
        if not people:
            a = focus
        if a not in order:
            return (
                "这位球员不在当前签表中，请将他设为重点关注并重新抽签。",
                "Slam Lab",
                None,
            )
        v = odds[order.index(a)]
        unit, avg, sd, median, table = payout(ev, v)
        return (
            f"{states[a]['name']} 从{ev} {n} 强出发，模拟夺冠概率 {v[-1]:.2%}。预期奖金 {avg:,.0f} {unit}，中位数 {median:,}，标准差 {sd:,.0f}。按最终成绩结算一次。",
            f"Slam Lab · 种子 {seed} · 10,000 次模拟 · 2026 年奖金表",
            table,
        )
    if any(w in q for w in ["误判", "低估", "回测", "准确率"]):
        from views.advanced import bundle

        games = pd.DataFrame(bundle()[-1].attrs["games"])
        wrong = games[games.winner != games.pred]
        t = (
            wrong.winner.value_counts()
            .head(8)
            .rename_axis("球员")
            .reset_index(name="未被看好却赢球的场次")
        )
        return (
            f"双模融合在 {len(games):,} 场中命中 {len(games) - len(wrong):,} 场（{1 - len(wrong) / len(games):.2%}）。下表按逆预期获胜次数排序，出场多的球员更容易上榜，不能直接认定为系统性低估。",
            "2025–2026 逐年回测",
            t,
        )
    if any(w in q for w in ["最强", "谁最", "擅长", "最有优势", "前五"]):
        leaders = sorted(states.values(), key=lambda s: -s["surf"][c])[:5]
        return (
            f"按平滑后的{SURF_CN[c]}胜率，{leaders[0]['name']} 在档案库中领先。对手和参赛量不同，仅作描述。",
            "2024–2026 正赛",
            pd.DataFrame(
                [
                    {"球员": s["name"], "场地胜率": f"{s['surf'][c]:.1%}"}
                    for s in leaders
                ]
            ),
        )
    if len(ids) == 2 and any(
        w in q for w in ["胜率", "预测", "谁赢", "交手", "谁会赢", "对战"]
    ):
        from views.advanced import bundle
        from ensemble import matchup

        data = bundle()
        rows = [
            {"场地": v, "前者胜率": float(matchup(data, a, b, k)[0, -1])}
            for k, v in SURF_CN.items()
        ]
        p = next(x["前者胜率"] for x in rows if x["场地"] == SURF_CN[c])
        return (
            f"模拟新赛事首轮，{SURF_CN[c]}上 {name} 获胜概率 {p:.1%}，{states[b]['name']} 为 {1 - p:.1%}。不含临场伤病。",
            "Match Lab · 双模融合",
            pd.DataFrame(rows),
        )
    if not people and not any(
        w in q.lower()
        for w in [
            "ovr",
            "能力",
            "实力",
            "对比",
            "对照",
            "差距",
            "比较",
            "打法",
            "特点",
            "强项",
            "前者",
            "后者",
            "六维",
            "两人",
        ]
    ):
        return (
            "本地查询支持球员对比、场地胜率、回测与奖金。可以试试上面的六个示例，或输入球员英文全名。",
            "查询范围",
            None,
        )
    data = pd.DataFrame(
        [
            {
                "球员": states[i]["name"],
                "打法": states[i]["formlab"]["style"],
                **{k: states[i]["skill"][k] for k in ["ovr", *DIMS]},
            }
            for i in ids
        ]
    )
    answer = f"{name} 的 OVR 是 {data.ovr.iloc[0]}，打法聚类为{data['打法'].iloc[0]}。"
    if len(ids) > 1:
        diffs = (
            data.iloc[0][DIMS].astype(float) - data.iloc[1][DIMS].astype(float)
        ) * [0.24, 0.24, 0.14, 0.10, 0.14, 0.14]
        key = diffs.abs().idxmax()
        answer += f"对比 {states[b]['name']}，对综合分差贡献最大的是{key}（加权后 {diffs[key]:+.1f} 分）。"
    return answer, "球员库 · 2024–2026 能力百分位及长期打法聚类", data


def coach(ctx, ids, label):
    states = ctx["states"]
    st.caption(
        "选择球员后可用“前者”和“后者”提问，也可直接输入英文姓名。未配置语言模型时使用本地数据查询。"
    )
    x, y, z = st.columns([2, 2, 1])
    a = x.selectbox("前者", ids, format_func=label.get, key="ca")
    b = y.selectbox("后者", [i for i in ids if i != a], format_func=label.get, key="cb")
    c = z.selectbox("场地", list(SURF_CN), format_func=SURF_CN.get)
    cfg = st.session_state.get("llm")
    ai = st.toggle(
        "追加 AI 解读",
        value=False,
        disabled=not cfg,
        help="启用后只将本次问题及对应统计发往已配置的模型服务。",
    )
    preset = None
    questions = [
        "为什么 OVR 不同？",
        "两人对战胜率如何？",
        "当前签表预期奖金多少？",
        "哪些球员常被低估？",
        "谁最擅长红土？",
        "前十的奖金占比？",
    ]
    for j, col in enumerate(st.columns(3)):
        for q in questions[j::3]:
            if col.button(q, use_container_width=True):
                preset = q
    ask = st.chat_input("问问球员能力、对战、奖金或回测…", max_chars=400) or preset
    history = st.session_state.setdefault("coach_log", [])
    if ask:
        answer, source, table = facts(
            ask, states, a, b, c, st.session_state.get("slam_run")
        )
        extra = ""
        if ai and cfg:
            prompt = f"问题：{ask}。数据来源：{source}。仅依据这些项目计算的事实回答，缺失信息明确说无法判断：{answer}。{table.to_string(index=False) if table is not None else ''}"
            try:
                with st.spinner("分析中…"):
                    extra = call_llm(prompt, cfg)
            except AIError as exc:
                extra = f"{exc} 已保留本地结果。"
        history.append((ask, answer, source, table, extra))
        del history[:-8]
    if history and st.button("清空本次对话"):
        history.clear()
        st.rerun()
    for question, answer, source, table, extra in reversed(history):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.write(answer)
            if table is not None:
                st.dataframe(table, hide_index=True, width="stretch")
            if extra:
                st.markdown("**AI 解读**")
                st.write(extra)
            st.caption(source)
