"""Evaluate using only 2024–2025 statistics; no in-season score information."""

import re
import numpy as np
import pandas as pd
from core import ROOT, load_matches
from skills_tennis import skills
from scoreline import point_rates, simulate


def evaluate():
    df = load_matches()
    past = df[df.tourney_date.dt.year < 2026]
    pool = set(past.winner_id) | set(past.loser_id)
    ratings = skills(past, tuple(sorted(pool)))
    rows = []
    for t in df[df.tourney_date.dt.year == 2026].itertuples():
        pairs = re.findall(r"(\d+)-(\d+)", str(t.score))
        i, j = sorted((t.winner_id, t.loser_id))
        if (
            i not in pool
            or j not in pool
            or re.search(r"[a-zA-Z\[\]]", str(t.score))
            or t.surface not in ("Hard", "Grass", "Clay")
        ):
            continue
        w = sum(int(x) > int(y) for x, y in pairs)
        l = len(pairs) - w
        if w != t.best_of // 2 + 1 or l >= w:
            continue
        true = f"{w}–{l}" if i == t.winner_id else f"{l}–{w}"
        pa, pb = point_rates(ratings[i], ratings[j], t.surface)
        scores, win, *_ = simulate.__wrapped__(pa, pb, int(t.best_of), 2000, t.Index)
        pred = max(scores, key=scores.get)
        rows.append(
            [t.best_of, true == pred, (win >= 0.5) == (i == t.winner_id), scores[true]]
        )
    result = pd.DataFrame(
        rows, columns=["赛制", "盘分命中", "胜负命中", "真实盘分概率"]
    )
    stats = result.groupby("赛制").agg(
        场次=("盘分命中", "size"),
        盘分命中率=("盘分命中", "mean"),
        胜负命中率=("胜负命中", "mean"),
    )
    stats.to_csv(ROOT / "Data/score_validation.csv")
    print(stats)


if __name__ == "__main__":
    evaluate()
