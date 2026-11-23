import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (FEATS, SURFACES, SURF_CN, FCN, ROOT, RAW, OUT,
                  flag, shrink, pts_of, load_matches, load_players,
                  build, train, h2h_rate, make_features, prob)
from ai import ai_commentary, build_prompt, call_llm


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
    if len(imgs) == 3:
        st.markdown(f"""
        <div class="cover-art">
          <div class="port"><img src="data:image/jpeg;base64,{imgs['djokovic']}"></div>
          <div class="port mid"><img src="data:image/jpeg;base64,{imgs['federer']}"></div>
          <div class="port"><img src="data:image/jpeg;base64,{imgs['nadal']}"></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="landing" style="padding-top:0">
      <div class="title">TENNIS<span>LAB</span></div>
      <div class="sub">ATP MATCH INTELLIGENCE</div>
      <div class="stats">
        <div><b>{n:,}</b><span>场比赛</span></div>
        <div><b>{players}</b><span>名球员</span></div>
        <div><b>{d0:%Y.%m} – {d1:%Y.%m}</b><span>数据区间</span></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    _, mid, _ = st.columns([1, 1, 1])
    if mid.button("进入 Match Lab →", use_container_width=True, type="primary"):
        st.session_state["entered"] = True
        st.query_params["app"] = "1"
        st.rerun()
    st.caption("数据来自公开的 ATP 逐场比赛记录，模型只使用比赛开赛前的信息。")

