"""Check the evidence layer and failure handling without a paid LLM call."""

from pathlib import Path
import sys
from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Src"))
import ai
from core import build, load_matches
from skills_tennis import attach
from views.coach import facts


@pytest.fixture(scope="module")
def players():
    df = load_matches()
    _, states, _ = build(df)
    attach({"df": df, "states": states})
    return states


def query(players, question):
    return facts(question, players, 100644, 206173, "Hard", None)


def test_prize_share(players):
    text, source, _ = query(players, "前十的奖金占比？")
    amounts = pd.read_csv(ROOT / "Data/prizes_20261214.csv")["合计"]
    assert f"{amounts.nlargest(10).sum() / amounts.sum():.2%}" in text
    assert "ATP" in source


def test_ovr_explanation(players):
    text, source, table = query(players, "为什么 OVR 不同？")
    assert table["球员"].tolist() == ["Alexander Zverev", "Jannik Sinner"]
    weights = {"发球": 24, "接发": 24, "关键分": 14, "稳定性": 10, "近期状态": 14, "场地适应": 14}
    gap = {k: (table[k].iloc[0] - table[k].iloc[1]) * v / 100 for k, v in weights.items()}
    top = max(gap, key=lambda k: abs(gap[k]))
    assert top in text and f"{gap[top]:+.1f}" in text
    print(text, table.to_string(index=False))


def test_no_draw(players):
    text, _, table = query(players, "当前签表预期奖金多少？")
    assert "抽签" in text and table is None and "%" not in text


def test_out_of_scope(players):
    text, source, table = query(players, "明天的天气如何？")
    assert source == "查询范围" and table is None


def test_clay_leader(players):
    _, _, table = query(players, "谁最擅长红土？")
    assert len(table) == 5
    assert table.iloc[0]["场地胜率"] == f"{max(p['surf']['Clay'] for p in players.values()):.1%}"


def test_fallback_on_failure(monkeypatch):
    post = Mock(return_value=Mock(status_code=503))
    monkeypatch.setattr(ai.requests, "post", post)
    app = AppTest.from_file(str(ROOT / "Src/app.py"), default_timeout=90)
    app.query_params.update({"app": "1", "page": "AI Coach"})
    app.run()
    next(w for w in app.sidebar.text_input if w.label == "API Key").set_value("test-only").run()
    next(t for t in app.toggle if "追加 AI" in t.label).set_value(True).run()
    next(b for b in app.button if "奖金占比" in b.label).click().run()
    assert not app.exception and post.called
    body = " ".join(m.value for m in app.markdown)
    assert "23.51%" in body and "503" in body and "已保留本地结果" in body
    messages = post.call_args.kwargs["json"]["messages"]
    assert "23.51%" in messages[-1]["content"] and "ATP" in messages[-1]["content"]
