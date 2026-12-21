from pathlib import Path
import json
from streamlit.testing.v1 import AppTest

def test_player_selection():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"Src/app.py"),default_timeout=30)
    app.query_params.update({"app":"1","page":"Players","player":"100644"})
    app.run()
    def check(count):
        assert not app.exception
        traces=json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        assert len(traces)==count
        assert all(len(set(t["theta"]))==6 for t in traces)
        assert traces[0]["name"]=="Alexander Zverev"
    check(1)
    assert app.selectbox[1].value is None
    assert any('2375.png' in e.value for e in app.markdown)
    app.selectbox[1].set_value(206173).run()
    check(2)
    app.selectbox[1].set_value(None).run()
    check(1)


def test_cards():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"Src/app.py"),default_timeout=30)
    app.query_params.update({"app":"1","page":"Players"})
    app.run()
    def grid():
        assert not app.exception
        return next(m.value for m in app.markdown if 'class="pdb profiles"' in m.value)
    assert grid().count('class="headshot"')==24
    app.selectbox[2].set_value(2).run()
    assert grid().count('class="headshot"')==24
    app.text_input[0].set_value("Zverev").run()
    assert '2375.png' in grid() and 'player=100644' in grid()
