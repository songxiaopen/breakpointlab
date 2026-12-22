import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))
import numpy as np
from ensemble import ROOT, build_history, matchup, read, run, Player, update


def test_ensemble():
    df = read(ROOT)
    first = df[df.day == df.day.min()].copy()
    X = build_history(first)[0]
    first["w_1stWon"] = 0
    np.testing.assert_array_equal(X, build_history(first)[0])
    a, b = Player(), Player()
    a.elo = 400
    update(a, b, next(df.itertuples()))
    assert 400 < a.elo < 432
    data = run()
    _, players, weights, results, _, _, bands = data
    from rank_comparison import compare_rankings

    pairs = compare_rankings(bands.attrs["games"])
    assert list(pairs.n) == [2804, 2822]
    assert list(pairs.net) == [77, 88]
    assert (pairs.model_hits - pairs.rank_hits == pairs.net).all()
    assert results.shape[0] == 12
    for year, w in weights.items():
        assert np.isclose(sum(w), 1) and min(w) >= 0
        assert np.isclose(bands[bands["年份"] == year]["覆盖率"].sum(), 1)
        assert results[results["年份"] == year]["评估场次"].eq((df.tourney_date // 10000 == year).sum()).all()
    i, j = list(players)[:2]
    for court in ["Hard", "Grass", "Clay"]:
        np.testing.assert_allclose(matchup(data, i, j, court) + matchup(data, j, i, court), 1, atol=1e-8)


def test_round_isolation():
    from depth import history, context_history

    df = read(ROOT)
    first = df[df.day == df.day.min()].copy()
    subset = first[first.stage == first.stage.min()].copy()
    Z = history(ROOT, subset)[0]
    U = context_history(subset)[0]
    subset["w_1stWon"] = 0
    subset["minutes"] = 999
    subset["score"] = "RET"
    np.testing.assert_array_equal(history(ROOT, subset)[0], Z)
    np.testing.assert_array_equal(context_history(subset)[0], U)
