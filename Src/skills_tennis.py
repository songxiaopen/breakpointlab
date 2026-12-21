"""Descriptive ratings only. These end-of-sample numbers never enter backtests."""

import numpy as np
import pandas as pd
import streamlit as st
from core import ROOT

DIMS = ["发球", "接发", "关键分", "稳定性", "近期状态", "场地适应"]
TAGS = ["发球强攻", "接发压制", "破发点防守", "稳定发挥", "近况突出", "多场地型"]


@st.cache_data
def skills(df, ids):
    df = df[~df.score.fillna("").str.contains("W/O")].sort_values(
        ["tourney_date", "match_num"]
    )
    sides = []
    for my, opp, name, won in [("w", "l", "winner", 1), ("l", "w", "loser", 0)]:

        def col(k, s=my):
            return df[s + "_" + k]

        pts = col("1stWon") + col("2ndWon")
        ret = col("svpt", opp) - col("1stWon", opp) - col("2ndWon", opp)
        sides.append(
            pd.DataFrame(
                dict(
                    pid=df[name + "_id"],
                    court=df.surface,
                    date=df.tourney_date,
                    num=df.match_num,
                    w=pts,
                    n=col("svpt").where(pts.notna()),
                    r=ret,
                    m=col("svpt", opp).where(ret.notna()),
                    bp=col("bpSaved"),
                    faced=col("bpFaced").where(col("bpSaved").notna()),
                    win=won,
                )
            )
        )
    x = pd.concat(sides).sort_values(["date", "num"])

    def rates(frame):
        z = frame.groupby("pid")[["w", "n", "r", "m"]].sum().reindex(ids, fill_value=0)
        prior = frame.w.sum() / frame.n.sum()
        return pd.DataFrame(
            {
                "serve": (z.w + 300 * prior) / (z.n + 300),
                "return": (z.r + 300 * (1 - prior)) / (z.m + 300),
                "prior": prior,
            }
        )

    base = rates(x)
    g = x.groupby("pid")
    recent = g.tail(10).groupby("pid").win.agg(["sum", "count"])
    efficiency = x.w / x.n.replace(0, np.nan) + x.r / x.m.replace(0, np.nan)
    stable = efficiency.groupby(x.pid).agg(["std", "count"])
    spread = stable["std"].median()
    surfaces = []
    for c in ["Hard", "Clay", "Grass"]:
        z = x[x.court == c]
        local = rates(z)
        base[c + "S"] = (local.serve + base.serve) / 2
        base[c + "R"] = (local["return"] + base["return"]) / 2
        base[c + "P"] = local.prior
        a = z.groupby("pid").win.agg(["sum", "count"]).reindex(ids, fill_value=0)
        surfaces.append((a["sum"] + 5) / (a["count"] + 10))
    raw = pd.concat(
        [
            base.serve,
            base["return"],
            (g.bp.sum() + 18) / (g.faced.sum() + 30),
            -(stable["std"].fillna(spread) * stable["count"] + spread * 15)
            / (stable["count"] + 15),
            (recent["sum"] + 2.5) / (recent["count"] + 5),
            pd.concat(surfaces, axis=1).min(axis=1),
        ],
        axis=1,
    ).reindex(ids)
    raw.columns = DIMS
    scores = (raw.rank(pct=True) * 100).round().fillna(50).astype(int)
    scores["ovr"] = (
        (scores[DIMS] @ np.array([0.24, 0.24, 0.14, 0.10, 0.14, 0.14]))
        .round()
        .astype(int)
    )
    scores["tag"] = scores[DIMS].idxmax(axis=1).map(dict(zip(DIMS, TAGS)))
    scores["sample"] = g.size()
    return base.join(scores).to_dict("index")


@st.cache_data
def current_style(stamp):
    return pd.read_csv(ROOT / "Data/glicko.csv").set_index("pid").to_dict("index")


def attach(ctx):
    styles = current_style((ROOT / "Data/glicko.csv").stat().st_mtime_ns)
    table = skills(ctx["df"], tuple(ctx["states"]))
    for pid, s in ctx["states"].items():
        s["skill"] = table[pid]
        s["formlab"] = styles.get(pid, {"style": "样本不足"})


def rankings(states):
    snapshot = (
        pd.read_csv(ROOT / "Data/ranking_20261217.csv")
        .set_index("pid")
        .to_dict("index")
    )
    for i, s in states.items():
        row = snapshot.get(i, {})
        s["listed"] = row.get("rank")
        s["points_display"] = f"{row['points']:,}" if row else "—"
    return sorted(
        states, key=lambda i: (states[i]["listed"] or 9999, -states[i]["pts"])
    )


def badge(d):
    n = d["ovr"]
    color = "#ffdb78" if n >= 80 else "#cbddeb" if n >= 60 else "#83ddc8"
    return f'<span style="display:inline-block;font:800 13px monospace;color:{color};background:#081b21ed;border:1px solid {color};border-radius:7px;padding:4px 7px">OVR {n}</span>'
