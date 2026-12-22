"""Paired evaluation of the ranking rule and the default forecast."""

import pandas as pd
from scipy.stats import binomtest


def compare_rankings(games):
    df = pd.DataFrame(games)
    rows = []
    for year, part in df.groupby(df.event.str[:4]):
        a = pd.to_numeric(part.Arank, errors="coerce")
        b = pd.to_numeric(part.Brank, errors="coerce")
        valid = (a > 0) & (b > 0) & (a != b)
        matched = part[valid]
        n = len(matched)
        if not n:
            continue
        ranked = matched.A.where(a[valid] < b[valid], matched.B).eq(matched.winner)
        model = matched.pred.eq(matched.winner)
        gained = int((model & ~ranked).sum())
        lost = int((ranked & ~model).sum())
        rows.append(
            dict(
                year=int(year),
                n=n,
                excluded=len(part) - n,
                rank_hits=int(ranked.sum()),
                model_hits=int(model.sum()),
                model_only=gained,
                rank_only=lost,
                net=gained - lost,
                p_value=binomtest(gained, gained + lost).pvalue if gained + lost else 1.0,
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from ensemble import ROOT, run

    comparison = compare_rankings(run()[-1].attrs["games"])
    print(comparison.to_string(index=False))
    comparison.to_csv(ROOT / "Outputs/rank_comparison.csv", index=False)
