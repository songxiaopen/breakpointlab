from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))
import numpy as np
from scoreline import hold, breaker, simulate
from skills_tennis import rankings, skills, DIMS
from core import build, load_matches
from views.extras import bracket


def test_scoring():
    assert hold(0.5) == 0.5 and hold(0.63) > 0.63
    for target in (7, 10):
        assert np.isclose(breaker(0.65, 0.6, target) + breaker(0.6, 0.65, target), 1)
    for length in [3, 5]:
        scores, p, g, t, b, full = simulate(0.64, 0.64, length)
        assert np.isclose(sum(scores.values()), 1)
        assert len(scores) == length + 1 and abs(p - 0.5) < 0.03
        assert (
            0 < t < 1
            and b >= 0
            and 0 < full < 1
            and 6 * (length // 2 + 1) <= g <= 13 * length
        )


def test_draw():
    for size in (16, 32, 64, 128):
        odds, path = bracket(np.full((size, size), 0.5))
        assert np.allclose(odds[:, -4:].sum(axis=0), [8, 4, 2, 1])
        assert len(path[-1]) == 1


def test_skills():
    df = load_matches()
    states = build(df)[1]
    order = rankings(states)
    assert states[order[0]]["listed"] == 1 and states[order[1]]["listed"] == 2
    ratings = skills(df, tuple(states))
    assert all(0 <= s[k] <= 100 for s in ratings.values() for k in DIMS + ["ovr"])
