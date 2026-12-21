"""Shared Tennis Lab court graphics, navigation and match scoreboard."""

from html import escape
from pathlib import Path
import streamlit as st

SECTIONS = {
    "Match Lab": ("对战预测", "MATCH LAB", "#1764ab"),
    "Slam Lab": ("大满贯模拟", "SLAM LAB", "#6a488a"),
    "AI Coach": ("智能分析师", "AI COACH", "#11796a"),
    "Players": ("球员档案", "PLAYER PROFILES", "#087461"),
    "Compare": ("技术对比", "HEAD TO HEAD", "#a44d31"),
    "Odds Board": ("赔率看板", "ODDS BOARD", "#315a9a"),
    "Practice": ("练习场", "PRACTICE", "#337851"),
    "Landscape": ("巡回赛全景", "TOUR OVERVIEW", "#994930"),
    "Model & Backtest": ("模型与回测", "MODEL & BACKTEST", "#24548c"),
}


def style():
    css = Path(__file__).with_name("court.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def lines():
    return '<div class="court-lines"><i></i><b></b></div>'


def masthead(page):
    title, en, surface = SECTIONS[page]
    number = list(SECTIONS).index(page) + 1
    st.markdown(
        f"""<div class="court-top"><span class="ball"></span><strong>TENNIS<span>LAB</span></strong><small>ATP  /  2024 – 2026</small></div>
<div class="arena" style="--surface:{surface}"><div class="court-graphic">{lines()}<span class="ball"></span></div><div class="arena-title"><small>COURT 0{number}　 /　 {en}</small><h1>{title}</h1></div></div>""",
        unsafe_allow_html=True,
    )


def score(ctx, a, b, p, court, model):
    from views.players import photos
    from core import ROOT, SURF_CN

    gallery = photos((ROOT / "Data/player_photos.csv").stat().st_mtime_ns)

    def side(pid, prob):
        state = ctx["states"][pid]
        name = escape(state["name"])
        photo = gallery.get(pid)
        avatar = (
            f'<img src="{escape(photo["photo"], quote=True)}" alt="">'
            if photo
            else '<span class="ball"></span>'
        )
        return (
            f'<a class="team" href="?app=1&page=Players&player={pid}" target="_self">'
            f'<div class="face">{avatar}</div><span>{name}</span>'
            f"""<small>{state["ioc"]}　/　#{state["listed"] or "—"}</small><small style="letter-spacing:0">最近赛事 {state["last"]:%Y.%m.%d}</small><b>{prob:.1%}</b></a>"""
        )

    color = {"Clay": "#a74b30", "Hard": "#195fa1", "Grass": "#388253"}[court]
    st.markdown(
        f"""<div class="board" style="--surface:{color}">
<div class="board-label">WIN PROBABILITY　/　{SURF_CN[court]}　·　{escape(model)}</div>
<div class="duel">{side(a, p)}<div class="versus">VS</div>{side(b, 1 - p)}</div>
<div class="splitbar"><div style="width:{p * 100:.4f}%"></div></div></div>""",
        unsafe_allow_html=True,
    )
