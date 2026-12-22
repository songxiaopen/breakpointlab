"""Use Plotly throughout so rendering does not depend on Altair imports."""

import plotly.graph_objects as go
import streamlit as st


def render_chart(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=15, t=12, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#def1ef",
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def horizontal_bars(series, *, signed=False):
    values = [float(v) for v in series]
    labels = list(map(str, series.index))
    colors = ["#ff977d" if v < 0 else "#b7e96f" for v in values]
    unit = "百分点" if signed else "%"
    fmt = "+.2f" if signed else ".2f"
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y} · %{x:" + fmt + "} " + unit + "<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", automargin=True, type="category")
    fig.update_xaxes(
        title_text=unit if signed else "概率（%）",
        zeroline=True,
        zerolinecolor="#95aaa9",
        gridcolor="#294442",
        rangemode="tozero",
    )
    render_chart(fig, max(230, 36 * len(labels) + 65))


def elo_chart(curve):
    fig = go.Figure()
    for i, name in enumerate(curve.columns):
        fig.add_scatter(
            x=curve.index,
            y=curve.iloc[:, i].tolist(),
            name=name,
            mode="lines+markers",
            line_color=["#b7e96f", "#40cbf6"][i],
            hovertemplate="%{x|%Y-%m} · %{y:.0f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(legend_orientation="h", hovermode="x unified")
    fig.update_yaxes(title_text="Elo", gridcolor="#294442")
    render_chart(fig, 290)
