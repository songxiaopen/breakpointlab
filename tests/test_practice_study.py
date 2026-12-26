import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

SRC = Path(__file__).resolve().parents[1] / "Src"
sys.path.insert(0, str(SRC))

from views.practice import review


def launch(**params):
    app = AppTest.from_file(str(SRC / "app.py"), default_timeout=155)
    app.query_params.update(params)
    app.run()
    assert not app.exception
    return app


def test_review_both_sides():
    for winner, loser in [("A", "B"), ("B", "A")]:
        assert review(winner, winner, winner) == "你和模型都判断正确"
        assert review(loser, loser, winner) == "你和模型都判断错误"
        assert review(winner, loser, winner) == "你判断正确，模型判断错误"
        assert review(loser, winner, winner) == "你判断错误，模型判断正确"


def test_practice_once_and_reset():
    page = launch(app="1", page="Practice")
    next(r for r in page.radio if r.label == "练习模式").set_value("原版模拟").run()
    index = page.session_state["quiz_i"]
    page.button(key="quiz_A").click().run()
    assert not page.exception
    page.run()
    state = page.session_state
    assert state["quiz_total"] == len(state["quiz_hist"]) == 1
    assert state["bank"] == 1000 + state["quiz_pnl"]
    assert any("模型看好" in m.value and "判断" in m.value for m in page.markdown)
    next(b for b in page.button if b.label == "重置练习").click().run()
    assert not page.exception
    assert page.session_state["quiz_total"] == 0
    assert page.session_state["quiz_i"] != index
    assert page.session_state["quiz_picked"] is None
    assert page.session_state["bank"] == 1000


def test_odds_partitions():
    page = launch(app="1", page="Odds Board")
    total = int(page.metric[0].value)
    counts = []
    for group in ("至少 70%", "50% 至不足 70%"):
        next(w for w in page.radio if w.label == "信心档位").set_value(group).run()
        assert not page.exception
        counts.append(int(page.metric[0].value))
    assert sum(counts) == total and min(counts) > 0
    assert any("理论公平赔率" in c.value for c in page.caption)


def test_study_with_skip_and_wrong_answer():
    page = launch(study="1")
    page.button[0].click().run()
    page.button[0].click().run()
    assert page.warning and not page.session_state["study_run"]["rows"]
    for step, answer in enumerate(["10 次", "没找到或不确定", "发球"]):
        page.radio(key=f"choice_{step}").set_value(answer)
        page.radio(key=f"rating_{step}").set_value(4)
        page.button[0].click().run()
        assert not page.exception
    rows = page.session_state["study_run"]["rows"]
    assert [row["结果"] for row in rows] == ["正确", "未确定", "错误"]
    assert all(row["秒"] >= 0 and row["评分"] == 4 for row in rows)
    assert page.get("download_button") and "试用记录" in page.code[0].value
