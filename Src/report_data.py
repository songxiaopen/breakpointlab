"""Export inputs for the report's calibration and single-match sensitivity plots."""

import pandas as pd
from ensemble import LABELS, ROOT, matchup, run


def export():
    data = run()
    games = pd.DataFrame(data[-1].attrs["games"])
    games["year"] = games.event.str[:4]
    games["hit"] = games.pred.eq(games.winner)
    games["band"] = pd.cut(
        games.conf,
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.01],
        right=False,
        labels=["50–60%", "60–70%", "70–80%", "80–90%", "90–100%"],
    )
    bins = games.groupby(["year", "band"], observed=True).agg(
        matches=("hit", "size"),
        hits=("hit", "sum"),
        confidence=("conf", "mean"),
        accuracy=("hit", "mean"),
    )
    bins.to_csv(ROOT / "Outputs/calibration.csv")
    # Zverev vs Sinner, hard court, default equal blend.
    probs = matchup(data, 100644, 206173, "Hard")[:, -1]
    effects = pd.DataFrame(
        dict(feature=LABELS, original=probs[0], neutral=probs[1:], delta_pp=100 * (probs[0] - probs[1:]))
    )
    effects.sort_values("delta_pp", key=abs, ascending=False).to_csv(
        ROOT / "Outputs/zverev_sinner_hard.csv", index=False
    )


if __name__ == "__main__":
    export()
