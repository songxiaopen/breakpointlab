"""Additional ratings from tour, qualifying and Challenger matches."""

from collections import defaultdict
from math import exp, tanh
import re
import pandas as pd
import numpy as np


def files(root):
    return [root / "Data" / "development" / f"qual_{y}.csv" for y in range(2010, 2027)]


EXTRA = [
    "跨级 Elo",
    "跨级近期",
    "跨级场地",
    "对手修正分差",
    "场地修正分差",
    "局差实力",
    "近期分差",
    "停赛衰减",
    "年龄",
    "年轻潜力",
    "长休复出",
    "排名强度",
    "交手优势",
]


class Profile:
    def __init__(self):
        self.strength = self.quick = self.points = self.games = self.short = 0.0
        self.local = defaultdict(float)
        self.clay = defaultdict(float)
        self.last = self.n = 0
        self.age = 26
        self.rivals = defaultdict(float)

    def vector(self, day, c, age, rank, rival):
        rest = max(0, day - self.last - 35)
        age = age if age > 0 else self.age
        return np.array(
            [
                self.strength,
                self.quick,
                self.local.get(c, 0),
                self.points,
                self.clay.get(c, 0),
                self.games,
                self.short,
                self.strength * exp(-rest / 450),
                age,
                max(0, 24 - age),
                min(rest, 250),
                1 / (max(1, rank) + 7) ** 0.5 if rank > 0 else 0,
                self.rivals.get(rival, 0),
            ]
        )


def update(t, a, b):
    if "W/O" in str(t.score) or "DEF" in str(t.score):
        return
    c = t.surface
    aw, bw = t.w_1stWon + t.w_2ndWon, t.l_1stWon + t.l_2ndWon
    n, m = t.w_svpt, t.l_svpt
    valid = 0 <= aw <= n and 0 <= bw <= m and min(n, m) > 0
    games = [
        (int(x), int(y))
        for x, y in re.findall(r"(\d+)-(\d+)", str(t.score))
        if max(int(x), int(y)) <= 7
    ]
    margin = sum(x - y for x, y in games) / max(1, sum(x + y for x, y in games))

    def error(d):
        return 1 / (1 + 10 ** (d / 400))

    d = a.strength - b.strength
    e = error(d)
    q = error(a.quick - b.quick)
    ce = error(0.65 * d + a.local[c] - b.local[c])
    gm = margin - tanh((a.games - b.games) / 1150)
    if valid:
        diff = aw / n - bw / m
        pdiff = a.points - b.points
        r = diff - pdiff / 3200
        sr = diff - (pdiff + a.clay[c] - b.clay[c]) / 3200
        qr = diff - (a.short - b.short) / 3200
    for p, s, age, opp in [
        (a, 1, t.winner_age, t.loser_id),
        (b, -1, t.loser_age, t.winner_id),
    ]:
        factor = 0.55 if "RET" in str(t.score) else 1.0
        step = s * factor * (1 + 2 / (1 + p.n / 12))
        p.strength += step * 24 * e
        p.quick += step * 48 * q
        p.local[c] += step * 17 * ce
        if games:
            p.games += step * 85 * gm
        if valid:
            p.points += step * 200 * r
            p.clay[c] += step * 100 * sr
            p.short += step * 470 * qr
        p.last = t.day
        p.n += 1
        p.rivals[opp] = 0.8 * p.rivals[opp] + s * e
        if age > 0:
            p.age = age


def history(root, df):
    aux = pd.concat([pd.read_csv(f) for f in files(root)], ignore_index=True)
    aux = aux[aux.tourney_date <= df.tourney_date.max()].copy()
    aux["day"] = pd.to_datetime(aux.tourney_date, format="%Y%m%d").map(
        pd.Timestamp.toordinal
    )
    aux["stage"] = aux["round"].map(
        {
            "Q1": -3,
            "Q2": -2,
            "Q3": -1,
            "R64": 2,
            "R32": 3,
            "R16": 4,
            "QF": 5,
            "SF": 6,
            "F": 8,
            "RR": 3,
        }
    )
    aux["surface"] = aux.surface.fillna("Other")
    all_rows = pd.concat(
        [df.assign(main=True), aux.assign(main=False)], ignore_index=True
    ).sort_values(["day", "stage", "match_num"])
    players = defaultdict(Profile)
    rows = []
    # Only previous knockout stages within the same draw, never unordered round robins.
    recent = defaultdict(lambda: np.zeros(5))
    stage_key = None
    stage_pending = []

    def finish_stage(events):
        for t in events:
            if t.round == "RR" or t.tourney_level == "D" or "W/O" in str(t.score):
                continue
            if not t.main and t.tourney_level == "C":
                continue
            x, y = t.w_1stWon + t.w_2ndWon, t.l_1stWon + t.l_2ndWon
            n, m = t.w_svpt, t.l_svpt
            valid = 0 <= x <= n and 0 <= y <= m and min(n, m) > 0
            delta = players[t.winner_id].strength - players[t.loser_id].strength
            key = (t.tourney_id, t.winner_id)
            recent[key] += np.array(
                [
                    1,
                    t.minutes if t.minutes > 0 else 90,
                    x / n - y / m - delta / 3200 if valid else 0,
                    1 / (1 + 10 ** (delta / 400)),
                    int(t.stage < 0),
                ]
            )

    pending = []
    day = None
    for t in all_rows.itertuples(index=False):
        if t.day != day:
            for event in pending:
                update(event, players[event.winner_id], players[event.loser_id])
            pending = []
            day = t.day
        if stage_key != (day, t.stage):
            finish_stage(stage_pending)
            stage_pending = []
            stage_key = (day, t.stage)
        stage_pending.append(t)
        if t.main:
            a, b = players[t.winner_id], players[t.loser_id]
            u = a.vector(day, t.surface, t.winner_age, t.winner_rank, t.loser_id)
            v = b.vector(day, t.surface, t.loser_age, t.loser_rank, t.winner_id)
            form = recent[t.tourney_id, t.winner_id] - recent[t.tourney_id, t.loser_id]
            diff = np.r_[u - v, form]
            rows.append(diff if t.winner_id < t.loser_id else -diff)
        pending.append(t)
    for event in pending:
        update(event, players[event.winner_id], players[event.loser_id])
    return np.array(rows), dict(players), len(aux)


EXTRA += [
    "本届晋级场次",
    "本届耗时",
    "本届修正分差",
    "本届胜场难度",
    "本届资格赛胜场",
    "近期退赛与弃权",
    "近期场地经验",
    "身高",
    "红土身高交互",
    "年龄平方",
    "老将年龄曲线",
    "外卡",
    "资格赛晋级",
    "幸运落败者",
    "保护排名",
    "休赛天数",
    "近期换场地",
    "连续参赛",
    "长期休赛",
    "截尾积分",
]


class Context:
    def __init__(self):
        self.retire = 0.0
        self.surfaces = defaultdict(float)
        self.last = 0
        self.surface = ""
        self.height = 185

    def vector(self, day, c, age, ht, pts, entry):
        age = age if age > 0 else 26
        h = ht if ht > 0 else 185
        rest = day - self.last if self.last else 300
        return np.array(
            [
                self.retire,
                self.surfaces.get(c, 0.0),
                h,
                h * (c == "Clay"),
                age**2,
                (age - 31) ** 2 if age > 31 else 0,
                float(entry == "WC"),
                float(entry == "Q"),
                float(entry == "LL"),
                float(entry == "PR"),
                min(180, rest),
                int(self.surface != c and rest < 22),
                int(rest < 10),
                int(rest >= 90),
                min(pts, 2000) if pts > 0 else 0,
            ]
        )

    def advance(self, t, i, height):
        self.retire *= 0.72
        if i == t.loser_id and ("RET" in str(t.score) or "W/O" in str(t.score)):
            self.retire += 1
        for key in self.surfaces:
            self.surfaces[key] *= 0.965
        self.surfaces[t.surface] += 0.035
        self.last = t.day
        self.surface = t.surface
        if height > 0:
            self.height = height


def context_history(df):
    contexts = defaultdict(Context)
    rows = []
    for day, batch in df.groupby("day"):
        events = list(batch.itertuples(index=False))
        for t in events:
            u = contexts[t.winner_id].vector(
                day,
                t.surface,
                t.winner_age,
                t.winner_ht,
                t.winner_rank_points,
                t.winner_entry,
            )
            v = contexts[t.loser_id].vector(
                day,
                t.surface,
                t.loser_age,
                t.loser_ht,
                t.loser_rank_points,
                t.loser_entry,
            )
            rows.append(u - v if t.winner_id < t.loser_id else v - u)
        for t in events:
            contexts[t.winner_id].advance(t, t.winner_id, t.winner_ht)
            contexts[t.loser_id].advance(t, t.loser_id, t.loser_ht)
    return np.array(rows), contexts


def extend(root, df, players, X):
    cross, profiles, total = history(root, df)
    contexts, states = context_history(df)
    for i, p in players.items():
        p.profile = profiles[i]
        p.context = states[i]
        p.support = total
    return np.column_stack([X, cross, contexts])


def simulation(p, opponent, c, day):
    extra = p.profile.vector(day, c, p.profile.age, p.rank, opponent)
    context = p.context.vector(day, c, p.profile.age, p.context.height, p.points, None)
    return np.r_[extra, np.zeros(5), context]
