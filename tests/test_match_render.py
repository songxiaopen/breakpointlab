import json
from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_match_renders_through_ai_button(monkeypatch):
    import streamlit as st

    def unavailable(*args, **kwargs):
        raise TypeError("Altair unavailable")

    monkeypatch.setattr(st, "bar_chart", unavailable)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "Src/app.py"), default_timeout=100)
    app.query_params.update({"app": "1", "page": "Match Lab"})
    app.run()
    assert not app.exception
    next(w for w in app.sidebar.text_input if w.label == "API Key").set_value("test-only").run()
    assert not app.exception
    assert any(b.label == "生成 AI 战术解读" for b in app.button)
    traces = [trace for plot in app.get("plotly_chart") for trace in json.loads(plot.proto.spec)["data"]]
    assert any(t["type"] == "bar" and t.get("orientation") == "h" and len(t["y"]) == 5 for t in traces)
