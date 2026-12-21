"""Annual forecasts. Freeze every feature before each tournament start-date batch."""

from pathlib import Path
from depth import extend, simulation, EXTRA
from collections import defaultdict
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

from scipy.special import expit
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
LABELS = [
    "综合 Elo",
    "场地 Elo",
    "短期 Elo",
    "发接球效率",
    "近期发接球",
    "修正得分",
    "排名积分",
    "世界排名",
    "休赛间隔",
    "经验",
    "场地经验",
]
LABELS += EXTRA
NAMES = ["逻辑回归", "CatBoost", "混合 Elo", "近期加权", "动态融合", "双模融合"]


def sources(root):
    return [
        root / "Data" / ("history" if y < 2024 else "raw") / f"atp_matches_{y}.csv"
        for y in range(2010, 2027)
    ]


def read(root):
    df = pd.concat([pd.read_csv(p) for p in sources(root)], ignore_index=True)
    if df.duplicated(["tourney_id", "match_num"]).any():
        raise ValueError("重复赛事场次")
    df["day"] = pd.to_datetime(df.tourney_date, format="%Y%m%d").map(
        pd.Timestamp.toordinal
    )
    df["stage"] = df["round"].map(
        dict(R128=1, R64=2, R32=3, RR=3, R16=4, QF=5, SF=6, BR=7, F=8)
    )
    return df.fillna({"surface": "Other"}).sort_values(["day", "stage", "match_num"])


class Player:
    def __init__(self):
        self.elo = self.fast = self.adjusted = 0.0
        self.surface = defaultdict(float)
        self.count = defaultdict(int)
        self.n = self.last = 0
        self.stats = np.zeros((2, 4))
        self.rank = self.points = 0.0

    def features(self, c, day, rank, pts):
        w, n, r, m = self.stats.T
        efficiency = (w + 128) / (n + 200) + (r + 72) / (m + 200)
        return np.array(
            [
                self.elo,
                self.surface.get(c, 0.0),
                self.fast,
                *efficiency,
                self.adjusted,
                np.log1p(pts if pts > 0 else 0),
                -np.log(rank if rank > 0 else 1500),
                np.log1p(min(365, day - self.last)),
                np.log1p(self.n),
                np.log1p(self.count.get(c, 0)),
            ]
        )


def update(a, b, t):
    if "W/O" in str(t.score):
        return
    c = t.surface
    error = 1 / (1 + 10 ** ((a.elo - b.elo) / 400))
    local = 1 / (1 + 10 ** ((a.surface[c] - b.surface[c]) / 400))
    fast = 1 / (1 + 10 ** ((a.fast - b.fast) / 400))
    x, y = t.w_1stWon + t.w_2ndWon, t.l_1stWon + t.l_2ndWon
    n, m = t.w_svpt, t.l_svpt
    valid = 0 <= x <= n and 0 <= y <= m and n * m > 0
    if valid:
        residual = (x / n - y / m) * 400 - (a.adjusted - b.adjusted)
    for p, s, rank, pts in [
        (a, 1, t.winner_rank, t.winner_rank_points),
        (b, -1, t.loser_rank, t.loser_rank_points),
    ]:
        p.elo += s * error * (24 + 40 / (1 + p.n / 12))
        p.surface[c] += s * local * 36
        p.fast += s * fast * 60
        p.n += 1
        p.count[c] += 1
        p.last, p.rank, p.points = t.day, rank, pts
        if valid:
            p.stats *= np.array([[0.975], [0.88]])
            p.stats += [x, n, m - y, m] if s == 1 else [y, m, n - x, n]
            p.adjusted += s * 0.09 * residual


def build_history(df):
    players = defaultdict(Player)
    X, Y, years = [], [], []
    for _, batch in df.groupby("day", sort=True):
        events = list(batch.itertuples(index=False))
        for t in events:
            a, b = players[t.winner_id], players[t.loser_id]
            diff = a.features(
                t.surface, t.day, t.winner_rank, t.winner_rank_points
            ) - b.features(t.surface, t.day, t.loser_rank, t.loser_rank_points)
            won = int(t.winner_id < t.loser_id)
            X.append(diff if won else -diff)
            Y.append(won)
            years.append(t.tourney_date // 10000)
        for t in events:
            update(players[t.winner_id], players[t.loser_id], t)
    return np.array(X), np.array(Y), np.array(years), dict(players)


def fit(X, y):
    scale = StandardScaler(with_mean=False).fit(X)
    lr = LogisticRegression(
        fit_intercept=False, max_iter=500, solver="liblinear", random_state=42, tol=1e-7
    ).fit(scale.transform(X), y)
    tree = CatBoostClassifier(
        iterations=180,
        depth=5,
        learning_rate=0.055,
        l2_leaf_reg=8,
        random_seed=42,
        verbose=False,
        thread_count=3,
        allow_writing_files=False,
    )
    tree.fit(np.vstack([X, -X]), np.r_[y, 1 - y])
    return scale, lr, tree


def predict(models, X):
    scale, lr, tree = models
    u, v = np.split(tree.predict_proba(np.vstack([X, -X]), thread_count=2)[:, 1], 2)
    elo = 1 / (1 + 10 ** (-(0.7 * X[:, 0] + 0.3 * X[:, 1]) / 400))
    return np.column_stack(
        [expit(np.sum(scale.transform(X) * lr.coef_[0], axis=1)), (1 + u - v) / 2, elo]
    )


def run(root=ROOT):
    df = read(root)
    X, y, years, players = build_history(df)
    X = extend(root, df, players, X)
    rows, weights, bands = [], {}, []
    games = []
    for year in (2024, 2025, 2026):
        train = (years >= 2012) & (years < year)
        test = years == year
        models = fit(X[train], y[train])
        raw = predict(models, X[test])
        target = y[test]
        scale = models[0]
        recent = LogisticRegression(
            fit_intercept=False, solver="liblinear", C=0.05
        ).fit(
            scale.transform(X[train]),
            y[train],
            sample_weight=0.83 ** (year - years[train] - 1),
        )
        models = (*models, recent)
        recent_p = expit(np.sum(scale.transform(X[test]) * recent.coef_[0], axis=1))
        raw = np.column_stack([raw, recent_p])
        if year == 2024:
            previous, truth = raw, target
            continue
        result = minimize(
            lambda w: (
                np.mean((np.sum(previous * w, axis=1) - truth) ** 2)
                + 0.0001 * np.sum(w * w)
            ),
            np.ones(4) / 4,
            bounds=[(0, 1)] * 4,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            tol=1e-10,
        )
        if not result.success:
            raise RuntimeError(result.message)
        w = weights[year] = result.x / result.x.sum()
        previous, truth = raw, target
        probs = np.column_stack(
            [raw, np.sum(raw * w, axis=1), raw[:, :2].mean(axis=1)]
        ).round(12)
        if not np.isfinite(probs).all():
            raise ValueError("预测概率无效")
        for t, prob in zip(df.loc[test].itertuples(index=False), probs[:, -1]):
            left, right = (
                ("winner", "loser") if t.winner_id < t.loser_id else ("loser", "winner")
            )

            def rank(side):
                val = getattr(t, side + "_rank")
                return str(int(val)) if pd.notna(val) else "—"

            a, b = getattr(t, left + "_name"), getattr(t, right + "_name")
            games.append(
                dict(
                    A=a,
                    B=b,
                    Arank=rank(left),
                    Brank=rank(right),
                    event=f"{year} {t.tourney_name}",
                    court=t.surface,
                    round=t.round,
                    score=str(t.score),
                    winner=t.winner_name,
                    pred=a if prob >= 0.5 else b,
                    conf=max(prob, 1 - prob),
                    gap=abs(t.winner_rank - t.loser_rank),
                )
            )
        if year == 2026:
            new = df.tourney_date.to_numpy()[test] >= 20260608
            periods = pd.DataFrame(
                [
                    [
                        name,
                        int(mask.sum()),
                        int(((probs[mask, -1] >= 0.5) == target[mask]).sum()),
                        ((probs[mask, -1] >= 0.5) == target[mask]).mean(),
                    ]
                    for name, mask in [
                        ("原有数据 · 至法网", ~new),
                        ("新增数据 · 6 月 8 日起", new),
                    ]
                    if mask.any()
                ],
                columns=["双模融合", "场次", "命中", "准确率"],
            )
        confidence = np.maximum(probs[:, -1], 1 - probs[:, -1])
        for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]:
            mask = (confidence >= lo) & (confidence < hi)
            hits = (probs[mask, -1] >= 0.5) == target[mask]
            bands.append(
                [
                    year,
                    f"{lo:.0%}–{min(hi, 1):.0%}",
                    int(mask.sum()),
                    mask.mean(),
                    confidence[mask].mean(),
                    hits.mean(),
                ]
            )
        for name, p in zip(NAMES, probs.T):
            rows.append(
                [
                    year,
                    name,
                    int(train.sum()),
                    len(p),
                    int(((p >= 0.5) == target).sum()),
                    ((p >= 0.5) == target).mean(),
                    roc_auc_score(target, p),
                    brier_score_loss(target, p),
                ]
            )

    bands_df = pd.DataFrame(
        bands, columns=["年份", "融合信心", "场次", "覆盖率", "平均信心", "命中率"]
    )
    bands_df.attrs["games"] = games
    bands_df.attrs["periods"] = periods.to_dict("records")
    return (
        models,
        players,
        weights,
        pd.DataFrame(
            rows,
            columns=[
                "年份",
                "模型",
                "训练场次",
                "评估场次",
                "命中",
                "准确率",
                "AUC",
                "Brier",
            ],
        ),
        int(df.day.max()),
        len(df),
        bands_df,
    )


def matchup(bundle, a, b, c):
    models, players, weights, _, day, _, _ = bundle

    def vec(i, j):
        p = players[i]
        return np.r_[p.features(c, day, p.rank, p.points), simulation(p, j, c, day)]

    diff = vec(a, b) - vec(b, a)
    scenarios = np.vstack([diff, diff * (1 - np.eye(len(diff)))])
    raw = predict(models[:3], scenarios)
    recent_p = expit(
        np.sum(models[0].transform(scenarios) * models[3].coef_[0], axis=1)
    )
    raw = np.column_stack([raw, recent_p])
    return np.column_stack(
        [raw, np.sum(raw * weights[2026], axis=1), raw[:, :2].mean(axis=1)]
    )


if __name__ == "__main__":
    data = run()
    print(data[2], data[3].to_string(index=False))
