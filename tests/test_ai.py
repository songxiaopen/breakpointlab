import sys
from pathlib import Path
from unittest.mock import Mock
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))
import ai


def fake(monkeypatch, status=200):
    result = Mock(status_code=status)
    result.json.return_value = {"choices": [{"message": {"content": "测试通过"}}]}
    post = Mock(return_value=result)
    monkeypatch.setattr(ai.requests, "post", post)
    return post


def config():
    return dict(base=ai.DEEPSEEK, key="test-only", model="deepseek-flash")


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422, 429, 503])
def test_safe_error(monkeypatch, status):
    post = fake(monkeypatch, status)
    post.return_value.text = "test-only"
    with pytest.raises(ai.AIError, match=str(status)) as err:
        ai.call_llm("test", config())
    assert "test-only" not in str(err.value)


def test_compatible(monkeypatch):
    post = fake(monkeypatch)
    cfg = config()
    cfg["base"] = "https://example.org/v1/chat/completions/"
    assert ai.call_llm("test", cfg) == "测试通过"
    assert post.call_args.args[0] == cfg["base"][:-1]
    assert "thinking" not in post.call_args.kwargs["json"]
    post.return_value.json.return_value = {}
    with pytest.raises(ai.AIError):
        ai.call_llm("test", cfg)
    post.side_effect = ai.requests.Timeout()
    with pytest.raises(ai.AIError, match="超时"):
        ai.call_llm("test", cfg)


def test_provider_ui(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    post = fake(monkeypatch)
    app = AppTest.from_string("from ai import configure_ai\nconfigure_ai()").run()
    app.text_input[0].set_value(" Bearer test-only ").run()
    assert not post.called
    app.button[0].click().run()
    assert not app.exception and app.success
    url = post.call_args.args[0]
    data = post.call_args.kwargs
    assert url == "https://api.deepseek.com/chat/completions"
    assert data["headers"]["Authorization"] == "Bearer test-only"
    assert data["json"]["model"] == "deepseek-flash"
    assert data["allow_redirects"] is False
    app.selectbox[0].set_value("OpenAI").run()
    assert not app.success and not app.session_state.filtered_state.get("llm")


def test_coach(monkeypatch):
    post = fake(monkeypatch)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "Src/app.py"), default_timeout=60
    )
    app.query_params.update({"app": "1", "page": "AI Coach"})
    app.run()
    next(w for w in app.sidebar.text_input if w.label == "API Key").set_value(
        "test-only"
    ).run()
    next(t for t in app.toggle if "追加 AI" in t.label).set_value(True).run()
    next(b for b in app.button if "OVR" in b.label).click().run()
    assert not app.exception and post.called
    assert any("测试通过" in m.value for m in app.markdown)
