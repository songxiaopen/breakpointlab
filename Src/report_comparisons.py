"""Reproduce the report's paired comparisons without changing the Streamlit app.

Run python Src/report_comparisons.py to export the two CSVs, or add --check
to recompute and compare with the saved results without writing files.
"""

import argparse
from collections import defaultdict, deque

import pandas as pd

from ensemble import ROOT, read, run

WINDOW_DAYS = 90
MIN_MATCHES = 3


def evaluation_rows(raw, games):
    """Check the identity of each prediction before attaching it to a raw match."""
    g = pd.DataFrame(games)
    g["year"] = g.event.str[:4].astype(int)
    df = raw.loc[(raw.tourney_date // 10000).isin(g.year)].reset_index(drop=True)
    left = df.winner_id < df.loser_id
    if (
        len(df) != len(g)
        or not (
            g.event.eq((df.tourney_date // 10000).astype(str) + " " + df.tourney_name)
            & g["round"].eq(df["round"])
            & g.court.eq(df.surface)
            & g.score.eq(df.score.astype(str))
            & g.winner.eq(df.winner_name)
            & g.A.eq(df.winner_name.where(left, df.loser_name))
            & g.B.eq(df.loser_name.where(left, df.winner_name))
            & (g.pred.eq(g.A) | g.pred.eq(g.B))
        ).all()
    ):
        raise ValueError("Backtest and raw match order differ; cannot attach predictions.")
    df["year"] = g.year
    df["pred"] = g.pred
    df["model_hit"] = g.pred.eq(g.winner)
    df["comparable"] = (df.winner_rank > 0) & (df.loser_rank > 0) & (df.winner_rank != df.loser_rank)
    df["rank_hit"] = df.winner_rank < df.loser_rank
    df["wo"] = df.score.str.contains("W/O", na=False, case=False)
    df["ret"] = df.score.str.contains("RET", na=False, case=False)
    return df


def clay_conflicts(raw, eligible):
    """Use only earlier clay events in [start - 90 days, start), including across years."""
    history = defaultdict(deque)
    candidates = set(zip(eligible.tourney_id, eligible.match_num))
    rows = []
    clay = raw.loc[(raw.surface == "Clay") & ~raw.score.str.contains("W/O|RET", case=False, na=False)]
    for day, batch in clay.groupby("day", sort=True):

        def record(player):
            matches = history[player]
            while matches and matches[0][0] < day - WINDOW_DAYS:
                matches.popleft()
            return sum(win for _, win in matches), len(matches)

        for t in batch.itertuples():
            if (t.tourney_id, t.match_num) not in candidates:
                continue
            higher, lower = sorted(("winner", "loser"), key=lambda side: getattr(t, side + "_rank"))
            hw, hn = record(getattr(t, higher + "_id"))
            lw, ln = record(getattr(t, lower + "_id"))
            # Strict comparison by cross multiplication; equal percentages are excluded.
            if min(hn, ln) >= MIN_MATCHES and lw * hn > hw * ln:
                rows.append(
                    (
                        t.tourney_id,
                        t.match_num,
                        getattr(t, higher + "_name"),
                        int(getattr(t, higher + "_rank")),
                        hw,
                        hn,
                        getattr(t, lower + "_name"),
                        int(getattr(t, lower + "_rank")),
                        lw,
                        ln,
                    )
                )
        # No result from the current start date can affect another match in this batch.
        for t in batch.itertuples():
            history[t.winner_id].append((day, 1))
            history[t.loser_id].append((day, 0))

    keys = ["tourney_id", "match_num"]
    form = pd.DataFrame(
        rows,
        columns=keys
        + [
            "higher_ranked",
            "higher_rank",
            "higher_wins",
            "higher_n",
            "lower_ranked",
            "lower_rank",
            "lower_wins",
            "lower_n",
        ],
    )
    return form.merge(eligible, on=keys, validate="one_to_one")


def summarize(year, sample, group):
    """Count all model hits, then compare both rules on the same ranked subset."""
    pair = group[group.comparable]
    n = len(pair)
    model, rank = pair.model_hit, pair.rank_hit
    net = int(model.sum() - rank.sum())
    return dict(
        year=year,
        sample=sample,
        total=len(group),
        wo=int(group.wo.sum()),
        ret=int(group.ret.sum()),
        total_model_hits=int(group.model_hit.sum()),
        total_model_pct=100 * group.model_hit.mean(),
        paired_n=n,
        rank_hits=int(rank.sum()),
        model_hits=int(model.sum()),
        rank_pct=100 * rank.mean(),
        model_pct=100 * model.mean(),
        model_only=int((model & ~rank).sum()),
        rank_only=int((rank & ~model).sum()),
        net=net,
        gain_pp=100 * net / n if n else None,
    )


def results():
    raw = read(ROOT)
    games = run()[-1].attrs["games"]
    df = evaluation_rows(raw, games)
    # Keep the original predictions throughout. Only the scoring population changes.
    kept = df[~(df.wo | df.ret)]
    detail = clay_conflicts(raw, kept[kept.comparable & kept.surface.eq("Clay")])
    rows = []
    for year, group in df.groupby("year"):
        rows.append(summarize(year, "all", group))
        for surface, part in group.groupby("surface"):
            rows.append(summarize(year, surface, part))
        rows.append(summarize(year, "exclude_wo_ret", kept[kept.year == year]))
        rows.append(summarize(year, "clay_conflict", detail[detail.year == year]))
    detail = detail[
        [
            "year",
            "tourney_date",
            "tourney_id",
            "match_num",
            "tourney_name",
            "round",
            "higher_ranked",
            "higher_rank",
            "higher_wins",
            "higher_n",
            "lower_ranked",
            "lower_rank",
            "lower_wins",
            "lower_n",
            "pred",
            "winner_name",
            "rank_hit",
            "model_hit",
        ]
    ]
    return {"report_comparisons.csv": pd.DataFrame(rows), "clay_conflicts.csv": detail}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check saved results without overwriting them.")
    args = parser.parse_args()
    for name, table in results().items():
        path = ROOT / "Outputs" / name
        if args.check:
            pd.testing.assert_frame_equal(table, pd.read_csv(path), rtol=0, atol=0.00000051)
            print(f"Verified {name}: {len(table)} rows")
        else:
            table.to_csv(path, index=False, float_format="%.6f")
            print(f"Wrote {name}: {len(table)} rows")
