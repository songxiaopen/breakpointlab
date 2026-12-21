"""Rebuild Glicko-2 and style benchmarks: python Src/formlab.py."""

from collections import defaultdict
from math import exp, log, sqrt, pi
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
from ensemble import read, ROOT, build_history
from depth import extend

S = 173.7178
INITIAL = (0.0, 350 / S, 0.06)
STYLE = ["ACE 率", "双误率", "一发进球率", "一发得分率", "二发得分率", "接发得分率"]


def g(rd):
    return 1 / sqrt(1 + 3 * rd**2 / pi**2)


def update(state, games, tau=0.5):
    mu, phi, sigma = state
    if not games:
        return mu, sqrt(phi**2 + sigma**2), sigma
    precision = residual = 0.0
    for other, rd, result in games:
        scale = g(rd)
        p = 1 / (1 + exp(-scale * (mu - other)))
        precision += scale * scale * p * (1 - p)
        residual += scale * (result - p)
    v = 1 / max(1e-12, precision)
    delta = v * residual
    a = log(sigma**2)

    def f(x):
        z = exp(x)
        return (
            z * (delta**2 - phi**2 - v - z) / (2 * (phi**2 + v + z) ** 2)
            - (x - a) / tau**2
        )

    sigma = exp(brentq(f, a - 12, a + 12) / 2)
    phi = 1 / sqrt(1 / (phi**2 + sigma**2) + precision)
    return mu + phi**2 * residual, phi, sigma


def idle(state, weeks):
    mu, phi, sigma = state
    return mu, min(350 / S, sqrt(phi**2 + max(0, weeks) * sigma**2)), sigma


def vector(t):
    a, b, c, d, e, h, i, j, k, l = t
    return np.array(
        [
            (a + 12) / (c + 200),
            (b + 7) / (c + 200),
            (d + 124) / (c + 200),
            (e + 90) / (d + 124),
            (h + 38) / (c - d + 76),
            (i + 72) / (j + 200),
        ]
    )


def add(stats, t, side, opp):
    v = lambda pre, key: getattr(t, pre + "_" + key)
    n, first, x, y, ace, df = [
        v(side, k) for k in ("svpt", "1stIn", "1stWon", "2ndWon", "ace", "df")
    ]
    m, a, b = [v(opp, k) for k in ("svpt", "1stWon", "2ndWon")]
    if not (
        0 <= x <= first <= n
        and n > 0
        and 0 <= y <= n - first
        and 0 <= a + b <= m
        and m > 0
        and 0 <= ace <= n
        and 0 <= df <= n
    ):
        return
    stats[:9] *= 0.97
    stats += np.array([ace, df, n, first, x, y, m - a - b, m, 1, 1])


def replay(df):
    state = {}
    last = {}
    tech = defaultdict(lambda: np.zeros(10))
    rows = []
    stats = []
    weeknums = (df.day - 1) // 7
    for week, batch in df.groupby(weeknums):
        events = list(batch.itertuples(index=False))
        active = set(batch.winner_id) | set(batch.loser_id)
        pre = {
            i: idle(state.get(i, INITIAL), week - last.get(i, week) - 1) for i in active
        }
        pool = defaultdict(list)
        for t in events:
            i, j = sorted((t.winner_id, t.loser_id))
            m, r, s = pre[i]
            n, h, k = pre[j]
            rows.append([m - n, r - h, s - k, (m - n) * g(sqrt(r * r + h * h))])
            stats.append([vector(tech[i]), vector(tech[j])])
            if "W/O" in str(t.score):
                continue
            pool[i].append((n, h, int(t.winner_id == i)))
            pool[j].append((m, r, int(t.winner_id == j)))
        for i, opps in pool.items():
            state[i] = update(pre[i], opps)
            last[i] = week
        for t in events:
            if "W/O" not in str(t.score):
                add(tech[t.winner_id], t, "w", "l")
                add(tech[t.loser_id], t, "l", "w")
    return (
        np.array(rows),
        np.array(stats),
        {i: idle(v, week - last[i]) for i, v in state.items()},
        tech,
    )


def cluster_names(centers):
    from scipy.optimize import linear_sum_assignment

    # Match each centroid to one of four descriptive statistical profiles.
    criteria = np.column_stack(
        [
            centers[:, 0] + centers[:, 3],
            centers[:, 5],
            centers[:, 2] - centers[:, 1],
            centers[:, 4] + centers[:, 3] - centers[:, 0],
        ]
    )
    names = np.array(["强发球", "接发突出", "一发稳健", "均衡得分"])
    a, b = linear_sum_assignment(-criteria)
    return names[b[np.argsort(a)]]


def run():
    df = read(ROOT)
    X, y, years, players = build_history(df)
    X = extend(ROOT, df, players, X)
    ratings, profiles, current, tech = replay(df)
    report = []
    for year in [2025, 2026]:
        tr = (years >= 2012) & (years < year)
        te = years == year
        scaler = StandardScaler().fit(profiles[tr].reshape(-1, 6))
        z = scaler.transform(profiles.reshape(-1, 6)).reshape(-1, 2, 6)
        km = KMeans(4, n_init=5, random_state=42).fit(z[tr].reshape(-1, 6))
        groups = km.predict(z.reshape(-1, 6)).reshape(-1, 2)
        pairs = (
            np.eye(16)[4 * groups[:, 0] + groups[:, 1]]
            - np.eye(16)[4 * groups[:, 1] + groups[:, 0]]
        )
        aug = np.column_stack([X, ratings, z[:, 0] - z[:, 1], pairs])
        model = CatBoostClassifier(
            iterations=180,
            depth=5,
            learning_rate=0.055,
            l2_leaf_reg=8,
            random_seed=42,
            verbose=False,
            thread_count=3,
            allow_writing_files=False,
        )
        model.fit(np.vstack([aug[tr], -aug[tr]]), np.r_[y[tr], 1 - y[tr]])
        plus, minus = np.split(
            model.predict_proba(np.vstack([aug[te], -aug[te]]))[:, 1], 2
        )
        target = y[te]
        for name, p in [
            ("Glicko-2", 1 / (1 + np.exp(-ratings[te, 3]))),
            ("CatBoost + Glicko-2 + 打法", (plus + 1 - minus) / 2),
        ]:
            p = p.round(12)
            report.append(
                [
                    year,
                    name,
                    len(p),
                    ((p >= 0.5) == target).mean(),
                    roc_auc_score(target, p),
                    brier_score_loss(target, p),
                ]
            )
    summaries = pd.DataFrame(
        report, columns=["年份", "模型", "评估场次", "准确率", "AUC", "Brier"]
    )
    print(summaries.to_string(index=False))
    summaries.to_csv(ROOT / "Data/style_backtest.csv", index=False)
    names = cluster_names(km.cluster_centers_)
    ids = list(current)
    values = np.array([vector(tech[i]) for i in ids])
    labels = km.predict(scaler.transform(values))
    table = []
    for i, style, v in zip(ids, labels, values):
        m, r, s = current[i]
        table.append(
            [
                i,
                1500 + S * m,
                S * r,
                s,
                names[style] if tech[i][-1] >= 8 else "样本不足",
                int(tech[i][-1]),
                *v,
            ]
        )
    pd.DataFrame(
        table, columns=["pid", "rating", "rd", "vol", "style", "samples", *STYLE]
    ).to_csv(ROOT / "Data/glicko.csv", index=False)
    games = pd.DataFrame(
        {"A": names[groups[te, 0]], "B": names[groups[te, 1]], "win": target}
    )
    games = pd.concat(
        [games, pd.DataFrame({"A": games.B, "B": games.A, "win": 1 - target})]
    )
    games.groupby(["A", "B"]).win.agg(["mean", "size"]).reset_index().to_csv(
        ROOT / "Data/style_pairs.csv", index=False
    )


if __name__ == "__main__":
    run()
