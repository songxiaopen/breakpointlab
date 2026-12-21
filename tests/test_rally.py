import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))

from core import build, load_matches, make_features, prob
from rally import VARIANTS, differences, evaluate, history

def test_rally():
    df = load_matches()
    feats, states, h2h = build(df)
    models, stats, metrics = evaluate(df, feats)
    assert len(metrics) == 2*len(VARIANTS)
    a,b = list(states)[:2]
    for name, cols in VARIANTS.items():
        def prediction(i,j):
            f = {**make_features(states,h2h,i,j,"Clay"), **differences(stats,i,j,"Clay")}
            return prob(*models[name],f,cols)
        if name != "原版":
            assert abs(prediction(a,b)+prediction(b,a)-1)<1e-10
    sample = df.sort_values(["tourney_date","match_num"]).head(100).copy()
    before = history(sample,feats.head(100))[0]
    sample.loc[sample.index[-1],"w_1stWon"] = 0
    assert before.equals(history(sample,feats.head(100))[0])
