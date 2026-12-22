from pathlib import Path
import sys
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Src"))
from formlab import S, update
from views.slams import AWARDS, payout


def test_glicko_example():
    games = [
        (mu / S, rd / S, y)
        for mu, rd, y in [(-100, 30, 1), (50, 100, 0), (200, 300, 0)]
    ]
    m, r, s = update((0, 200 / S, 0.06), games)
    assert abs(1500 + m * S - 1464.06) < 0.02
    assert abs(r * S - 151.52) < 0.02
    assert abs(s - 0.059996) < 1e-6


def test_conditional_awards():
    for event, (currency, amounts, _) in AWARDS.items():
        code, mean, sd, median, dist = payout(event, [0.6, 0.25])
        assert code == currency and median == amounts[-2] and sd > 0
        assert np.allclose(dist["概率"], [0.4, 0.35, 0.25])
        assert np.isclose(mean, np.dot(amounts[-3:], [0.4, 0.35, 0.25]))
        assert payout(event, [0] * 7)[1] == amounts[0]
        assert payout(event, [1] * 7)[1] == amounts[-1]


def test_dashboard():
    app = AppTest.from_file(str(ROOT / "Src/app.py"), default_timeout=100).run()
    assert not app.exception
    markup = "".join(m.value for m in app.markdown)
    assert markup.count('class="leader"') == 10
    assert markup.count('class="champ"') == 4
    assert "nieyutong0304" in markup
    assert "多判断对 88 场" in markup and "2,822" in markup


def test_match_lab_modes():
    app = AppTest.from_file(str(ROOT / "Src/app.py"), default_timeout=120)
    app.query_params.update(app="1", page="Match Lab")
    app.run()
    assert not app.exception

    def selector():
        return next(r for r in app.radio if r.label == "预测方案")

    assert selector().options == ["智能预测 · 多模型融合", "情景实验室 · What-if 分析"]
    assert any(r.value == "双模融合" for r in app.radio)
    selector().set_value("scenario").run()
    assert not app.exception
    assert any("Hot (80%)" in r.options for r in app.radio)
    selector().set_value("forecast").run()
    assert not app.exception
    assert not any("Hot (80%)" in r.options for r in app.radio)
