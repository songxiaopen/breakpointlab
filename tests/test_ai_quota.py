import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Src"))
import ai
import ai_quota


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(ai_quota, "DB", tmp_path / "usage.sqlite3")


def test_session_and_reset(monkeypatch):
    clock = Mock()
    monkeypatch.setattr(ai_quota, "time", clock)
    clock.time.return_value = 1000
    ai_quota.reserve("a")
    with pytest.raises(ai.AIError, match="15 秒"):
        ai_quota.reserve("a")
    for t in (1016, 1032):
        clock.time.return_value = t
        ai_quota.reserve("a")
    clock.time.return_value = 1050
    with pytest.raises(ai.AIError, match="本会话"):
        ai_quota.reserve("a")
    clock.time.return_value = 86400
    ai_quota.reserve("a")


def test_atomic_limit():
    def request(i):
        try:
            ai_quota.reserve(str(i), daily=3)
            return True
        except ai.AIError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(request, range(12))) == 3


def test_minute_limit():
    for i in range(5):
        ai_quota.reserve(str(i))
    with pytest.raises(ai.AIError, match="一分钟"):
        ai_quota.reserve("new")


def test_fixed_endpoint():
    for invalid in (dict(base="https://example.com"), dict(model="other")):
        cfg = dict(shared=True, base=ai.DEEPSEEK, model="deepseek-flash")
        cfg.update(invalid)
        with pytest.raises(ai.AIError, match="Flash"):
            ai.call_llm("test", cfg)


def test_public_coach(monkeypatch):
    post = Mock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {"choices": [{"message": {"content": "模拟分析成功"}}]}
    monkeypatch.setattr(ai.requests, "post", post)
    app = AppTest.from_file(str(ROOT / "Src/app.py"), default_timeout=90)
    app.secrets["DEEPSEEK_API_KEY"] = "test-only"
    app.secrets["AI_DAILY_LIMIT"] = 1
    app.query_params.update({"app": "1", "page": "AI Coach"})
    app.run()
    assert not app.exception and not post.called
    assert app.session_state["llm"]["shared"] and "key" not in app.session_state["llm"]
    assert next(t for t in app.toggle if "追加 AI" in t.label).value
    next(b for b in app.button if "OVR" in b.label).click().run()
    assert any("模拟分析成功" in m.value for m in app.markdown)
    assert post.call_args.args[0] == "https://api.deepseek.com/chat/completions"
    assert post.call_args.kwargs["json"]["max_tokens"] == 500
    next(b for b in app.button if "奖金占比" in b.label).click().run()
    assert post.call_count == 1 and not app.exception
    assert any("全站共享次数已用完" in m.value for m in app.markdown)
    assert any("23.51%" in m.value for m in app.markdown)
