import json
import numpy as np
import pandas as pd
import streamlit as st
from ensemble import predict
from depth import simulation


def feedback():
    with st.sidebar.expander("体验反馈"):
        rating = st.select_slider("本次体验", options=[1, 2, 3, 4, 5], value=3)
        note = st.text_area("最有用或最困惑的地方", max_chars=400)
        st.caption("不填个人信息。下载后可自行交给项目作者，网站不会自动上传。")
        st.download_button(
            "下载我的反馈",
            json.dumps(
                {"rating": rating, "comment": note}, ensure_ascii=False
            ).encode(),
            "tennis-feedback.json",
        )


def bracket(matrix, seed=42, n=10000):
    size = len(matrix)
    if size not in (16, 32, 64, 128):
        raise ValueError("签表人数必须是 16、32、64 或 128")
    rng = np.random.default_rng(seed)
    draw = np.tile(np.arange(size), (n, 1))
    odds = []
    path = [draw[0].copy()]
    while draw.shape[1] > 1:
        a, b = draw[:, ::2], draw[:, 1::2]
        draw = np.where(rng.random(a.shape) < matrix[a, b], a, b)
        path.append(draw[0].copy())
        odds.append(np.bincount(draw.ravel(), minlength=size) / n)
    return np.column_stack(odds), path


def simulate_draw(data, ids, court, seed):
    models, players, _, _, day, _, _ = data
    n = len(ids)
    rng = np.random.default_rng(seed)
    # Top four by ranking in separate quarters.
    order = np.empty(n, dtype=int)
    slots = [0, n - 1, n // 2 - 1, n // 2]
    order[slots] = [0, 1, *rng.permutation([2, 3])]
    order[np.setdiff1d(np.arange(n), slots)] = rng.permutation(np.arange(4, n))
    ids = [ids[t] for t in order]
    x = []
    for i in ids:
        p = players[i]
        x.append(
            np.r_[
                p.features(court, day, p.rank, p.points),
                simulation(p, None, court, day),
            ]
        )
    a, b = np.triu_indices(n, 1)
    diff = np.asarray(x)[a] - np.asarray(x)[b]
    # Rival-specific residuals are the one feature depending on both players.
    from ensemble import LABELS

    diff[:, LABELS.index("交手优势")] = [
        players[ids[i]].profile.rivals.get(ids[j], 0)
        - players[ids[j]].profile.rivals.get(ids[i], 0)
        for i, j in zip(a, b)
    ]
    raw = predict(models[:3], diff)[:, :2].mean(axis=1)
    matrix = np.zeros((n, n))
    matrix[a, b] = raw
    matrix[b, a] = 1 - raw
    odds, path = bracket(matrix, seed)
    return ids, odds, path, matrix


def tournament(ctx, ids, label):
    from views.advanced import bundle

    st.caption("虚拟男子单打签表 · 以档案库中有同期排名的球员为候选，非官方参赛名单。")
    surfaces = {"澳网": "Hard", "法网": "Clay", "温网": "Grass", "美网": "Hard"}
    event = st.radio(
        "赛事",
        list(surfaces),
        index={"1": 0, "5": 1, "6": 2, "7": 2, "8": 3, "9": 3}.get(
            st.query_params.get("event"), 0
        ),
        horizontal=True,
    )
    n = st.select_slider("签表人数", options=[16, 32, 64, 128], value=32)
    seed = st.number_input("抽签种子", min_value=0, max_value=999999, value=42)
    candidates = [i for i in ids if ctx["states"][i]["listed"]]
    focus = st.selectbox("重点关注", candidates, format_func=label.get)
    entrants = candidates[:n]
    if focus not in entrants:
        entrants[-1] = focus
    st.caption(
        "前四号种子分处四个分区，其余随机抽签。若关注球员未入围，则替换最后一席。澳网和美网同属硬地，相同种子下结果一致。"
    )
    if st.button("抽签并模拟 10,000 次", type="primary"):
        st.session_state["slam_run"] = (
            event,
            n,
            seed,
            focus,
            simulate_draw(bundle(), entrants, surfaces[event], seed),
        )
    result = st.session_state.get("slam_run")
    if not result or result[:4] != (event, n, seed, focus):
        return
    from views.slams import result_panel

    result_panel(ctx, event, focus, *result[-1])


def challenge():
    from views.advanced import bundle

    games = bundle()[-1].attrs["games"]
    ss = st.session_state
    if "ten_game" not in ss:
        rng = np.random.default_rng()
        ss.ten_game = dict(
            indices=rng.choice(len(games), 10, replace=False).tolist(), picks=[], turn=0
        )
    t = ss.ten_game
    turn = t["turn"]
    picks = t["picks"]
    human = sum(x["我命中"] for x in picks)
    ai = sum(x["AI 命中"] for x in picks)
    st.subheader(f"挑战 AI　{human} : {ai}")
    st.progress(len(picks) / 10)
    if turn == 10:
        ss.best = max(ss.get("best", 0), human)
        st.success(
            f"{'你赢了' if human > ai else '平局' if human == ai else 'AI 领先'} · 本局 {human}/10 · 本次会话最佳 {ss.best}/10"
        )
        st.dataframe(pd.DataFrame(picks), hide_index=True, width="stretch")
        if st.button("再来十场"):
            del ss.ten_game
            st.rerun()
        return
    g = games[t["indices"][turn]]
    st.caption(
        f"第 {turn + 1} / 10 场 · {g['event']} · {g['court']} · {g['round']} · 预测完成后揭晓赛果"
    )
    for col, k in zip(st.columns(2), ["A", "B"]):
        col.markdown(f"#### {g[k]}")
        col.caption(f"赛前排名 {g[k + 'rank']}")
        if col.button("选择 " + g[k], key=f"pick{turn}{k}", disabled=len(picks) > turn):
            picks.append(
                {
                    "我选": g[k],
                    "AI 选": g["pred"],
                    "胜者": g["winner"],
                    "我命中": g[k] == g["winner"],
                    "AI 命中": g["pred"] == g["winner"],
                }
            )
            st.rerun()
    if len(picks) > turn:
        st.info(
            f"你选了 {picks[-1]['我选']}，AI 看好 {g['pred']}（{g['conf']:.1%}）。实际胜者为 {g['winner']}，比分 {g['score']}。"
        )
        if st.button("下一场" if turn < 9 else "查看成绩"):
            t["turn"] += 1
            st.rerun()


def errors(games):
    st.markdown("#### 错在哪里 · 双模融合")
    df = pd.DataFrame(games)
    df["命中"] = df.pred == df.winner
    df["排名差"] = (
        pd.cut(
            df.gap,
            [-1, 10, 30, 100, np.inf],
            labels=["0–10", "11–30", "31–100", "101 以上"],
        )
        .astype(object)
        .fillna("缺排名")
    )
    key = st.radio("分组分析", ["场地", "排名差"], horizontal=True)
    table = (
        df.groupby("court" if key == "场地" else key)["命中"]
        .agg(["size", "mean"])
        .reset_index()
    )
    table.columns = [key, "场次", "命中率"]
    st.dataframe(
        table.style.format({"命中率": "{:.1%}"}), hide_index=True, width="stretch"
    )
    st.caption(
        "下表列出预测信心最高却未命中的十场，含退赛与弃权。信心越高并不代表一定赢。"
    )
    missed = df[~df["命中"]].nlargest(10, "conf")[
        ["event", "pred", "conf", "winner", "score"]
    ]
    missed.columns = ["赛事", "看好球员", "预测概率", "实际胜者", "赛果"]
    st.dataframe(
        missed.style.format({"预测概率": "{:.1%}"}), hide_index=True, width="stretch"
    )
