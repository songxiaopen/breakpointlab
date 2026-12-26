"""Optional, session-only reading tasks. No automatic submission or model API calls."""

import json
import time

import streamlit as st

from core import ROOT, h2h_rate
from ensemble import NAMES, matchup
from views.advanced import bundle, surface_comparison
from views.compare import page_compare

A, B = 100644, 206173
SKIP = "没找到或不确定"
TASKS = ("查交手", "比场地", "读解说")


def material(ctx, step):
    if step == 0:
        st.write("在 2024–2026 年的交手记录里，Jannik Sinner 战胜 Alexander Zverev 几次？")
        page_compare(ctx, A, B)
        wins = int(h2h_rate(ctx["h2h"], A, B)[2])
        options = sorted({wins, 6, 8, 10, 12})
        return [f"{n} 次" for n in options], {f"{wins} 次"}
    if step == 1:
        st.write("同样是 Zverev 对阵 Sinner，双模融合估计 Zverev 在哪种场地胜率最高？")
        data = bundle()
        j = NAMES.index("双模融合")
        p = matchup(data, A, B, "Hard")[0, j]
        shown = surface_comparison(data, A, B, j, ctx["states"][A]["name"], "Hard", p)
        values = {key: float(value.rstrip("%")) for key, value in shown.items()}
        return list(values), {key for key, value in values.items() if value == max(values.values())}

    st.write("阅读 AI Coach 的回答。哪个维度对两位球员的综合评分（OVR）差距贡献最大？")
    st.image(str(ROOT / "Assets/coach/ovr-demo.png"), caption="AI Coach 实际回答截图，可点开大图")
    return ["发球", "接发", "稳定性", "近期状态"], {"稳定性"}


def results(rows):
    st.success("三项任务已完成。谢谢你的参与！")
    st.write("结果不会自动提交。请复制下框文字或下载文件，发回邀请人。")
    lines = ["Tennis Lab · 试用记录 v1"]
    for row in rows:
        lines.append(f"{row['任务']}  {row['回答']} / {row['结果']} / {row['秒']} 秒 / 容易程度 {row['评分']}")
    st.code("\n".join(lines), language=None)
    st.download_button(
        "下载试用记录",
        json.dumps(rows, ensure_ascii=False, indent=2),
        file_name="tennis-lab-study.json",
        mime="application/json",
    )
    st.caption("评分从 1（很难）到 5（很容易）。计时包含阅读、选择和评分。")
    st.link_button("返回 Tennis Lab", "https://breakpointlab.streamlit.app/")


def record(step, correct):
    state = st.session_state["study_run"]
    if len(state["rows"]) != step:
        return
    choice = st.session_state[f"choice_{step}"]
    rating = st.session_state[f"rating_{step}"]
    if choice is None or rating is None:
        state["incomplete"] = True
        return
    outcome = "未确定" if choice == SKIP else ("正确" if choice in correct else "错误")
    state["rows"].append(
        {
            "任务": TASKS[step],
            "回答": choice,
            "结果": outcome,
            "秒": round(time.monotonic() - state.pop("start"), 1),
            "评分": rating,
        }
    )
    state.pop("incomplete", None)


def study(ctx):
    st.title("Tennis Lab · 三分钟试用")
    state = st.session_state.get("study_run")
    if state is None:
        st.write("请用三段页面内容查交手、比场地、读解说。每题只选一次，找不到也可以如实选择。")
        st.caption(
            "供成年人自愿参与课程试用。无需姓名或密钥。每题从材料加载后开始计时，"
            "记录答案、正误、耗时和难易评分。记录只保存在当前会话中，刷新可能丢失。"
            "完成后可自行决定是否把结果发回，用于匿名汇总。"
        )
        if st.button("开始试用", type="primary"):
            st.session_state["study_run"] = {"rows": []}
            st.rerun()
        return
    rows = state["rows"]
    step = len(rows)
    if step == len(TASKS):
        results(rows)
        return

    st.subheader(f"{step + 1} / {len(TASKS)}　{TASKS[step]}")
    options, correct = material(ctx, step)
    with st.form(f"study_{step}"):
        st.radio("你的答案", [*options, SKIP], index=None, horizontal=True, key=f"choice_{step}")
        st.radio(
            "找到答案容易吗？（1 很难，5 很容易）", [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"rating_{step}"
        )
        st.form_submit_button("完成试用" if step == 2 else "下一题", on_click=record, args=(step, correct))
    state.setdefault("start", time.monotonic())
    if state.get("incomplete"):
        st.warning("请先选一个答案和一个难易评分。")
