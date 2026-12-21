"""ATP Match Lab — Streamlit 交互页

运行：
    ./.venv/bin/python -m streamlit run Src/app.py

数据、特征、模型全部在启动时从 Data/raw 现算，不依赖 notebook 的内存状态。
"""
import math
import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Data" / "raw"
OUT = ROOT / "Outputs"

FEATS = ["form", "surface", "ranking", "h2h", "fatigue"]
SURFACES = ["Hard", "Clay", "Grass"]
SURF_CN = {"Hard": "硬地", "Clay": "红土", "Grass": "草地"}
FCN = {
    "points": "发接球效率", "elo": "综合 Elo", "court_elo": "场地 Elo",
    "form": "近期状态 Recent Form",
    "surface": "场地适应 Surface Fit",
    "ranking": "排名积分 Ranking Points",
    "h2h": "历史交手 Head-to-Head",
    "fatigue": "疲劳 Fatigue",
}

# IOC 三字码 → ISO 两字码（不是一回事：SUI→CH、GER→DE、NED→NL、RSA→ZA）
IOC2ISO = {
    "ARG": "AR", "AUS": "AU", "AUT": "AT", "BAR": "BB", "BEL": "BE", "BEN": "BJ", "BER": "BM",
    "BIH": "BA", "BLR": "BY", "BOL": "BO", "BRA": "BR", "BUL": "BG", "CAN": "CA", "CHI": "CL",
    "CHN": "CN", "COL": "CO", "CRC": "CR", "CRO": "HR", "CYP": "CY", "CZE": "CZ", "DEN": "DK",
    "DOM": "DO", "ECU": "EC", "EGY": "EG", "ESA": "SV", "ESP": "ES", "EST": "EE", "FIN": "FI",
    "FRA": "FR", "GBR": "GB", "GEO": "GE", "GER": "DE", "GRE": "GR", "HKG": "HK", "HUN": "HU",
    "INA": "ID", "IND": "IN", "IRI": "IR", "IRL": "IE", "ISR": "IL", "ITA": "IT", "JAM": "JM",
    "JOR": "JO", "JPN": "JP", "KAZ": "KZ", "KOR": "KR", "KSA": "SA", "LAT": "LV", "LBN": "LB",
    "LIB": "LR", "LTU": "LT", "LUX": "LU", "MAR": "MA", "MDA": "MD", "MEX": "MX", "MKD": "MK",
    "MNE": "ME", "MON": "MC", "NAM": "NA", "NED": "NL", "NGR": "NG", "NOR": "NO", "NZL": "NZ",
    "PAK": "PK", "PAR": "PY", "PRY": "PY", "PER": "PE", "POL": "PL", "POR": "PT", "PUR": "PR",
    "QAT": "QA", "ROU": "RO", "RSA": "ZA", "RUS": "RU", "SEN": "SN", "SLO": "SI", "SRB": "RS",
    "SUI": "CH", "SVK": "SK", "SWE": "SE", "SYR": "SY", "TGO": "TG", "TOG": "TG", "THA": "TH",
    "TPE": "TW", "TUN": "TN", "TUR": "TR", "UKR": "UA", "URU": "UY", "USA": "US", "UZB": "UZ",
    "VEN": "VE", "VIE": "VN", "ZIM": "ZW",
}


def flag(ioc):
    iso = IOC2ISO.get(str(ioc or "").upper())
    if not iso:
        return "🏳️"
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in iso)


CSS = """
<style>
.block-container { padding-top: 3.4rem; max-width: 1280px; }
    header[data-testid="stHeader"] { background: transparent; }
    .landing { text-align: center; padding: 6vh 0 2vh; }
    .landing .mark { font-size: 52px; line-height: 1; }
    .landing .title {
        font-size: 56px; font-weight: 900; letter-spacing: .12em;
        margin: 10px 0 6px; color: #e7eefb; line-height: 1.2;
    }
    .landing .title span { color: #22d3ee; }
    .landing .sub { color: #8fb3e0; letter-spacing: .26em; font-size: 12px; }
    .landing .stats { display: flex; justify-content: center; gap: 58px; margin: 34px 0 26px; }
    .landing .stats div { display: flex; flex-direction: column; gap: 4px; }
    .landing .stats b { font-size: 26px; color: #e7eefb; }
    .landing .stats span { font-size: 11px; letter-spacing: .16em; color: #6f8199; }
    .landing .note { color: #a9bad4; max-width: 660px; margin: 0 auto; line-height: 1.95; font-size: 14px; }
    .cover-art { display: flex; align-items: center; justify-content: center; gap: 20px; margin: 6px 0 34px; }
    .cover-art .port { position: relative; width: 256px; height: 256px; border-radius: 24px;
                       overflow: hidden; border: 1px solid rgba(34,211,238,.22); }
    .cover-art .port img { width: 100%; height: 100%; object-fit: cover;
                           filter: brightness(.70) saturate(.85) contrast(1.1); }
    .cover-art .port::after { content: ""; position: absolute; inset: 0;
        background: linear-gradient(180deg, rgba(11,18,32,.05), rgba(11,18,32,.70)); }
    .cover-art .port.mid { border-color: rgba(34,211,238,.60);
                           box-shadow: 0 0 80px rgba(34,211,238,.20); transform: scale(1.06); }
    .brandbar {
        display: flex; align-items: center; gap: 12px;
        padding: 0 0 16px 0; margin-bottom: 16px; margin-top: 2px;
        border-bottom: 1px solid #1e2c46;
    }
    .brandbar .mark { font-size: 26px; line-height: 1; }
    .brandbar .name {
        font-size: 23px; font-weight: 900; letter-spacing: .14em;
        color: #e7eefb; line-height: 1.4;
    }
    .brandbar .name em { color: #22d3ee; font-style: normal; }
    .brandbar .sub {
        font-size: 10px; letter-spacing: .22em; color: #6f8199;
        padding-top: 6px;
    }

div[data-testid="stMetric"] {
    background: linear-gradient(180deg, #131c31, #0e1626);
    border: 1px solid #22304d; border-radius: 14px; padding: 14px 18px;
}
.hero {
    background: radial-gradient(900px 320px at 15% -50%, #1b2c4a, #101a2c);
    border: 1px solid #22304d; border-radius: 18px;
    padding: 24px 28px; margin-bottom: 20px;
}
.hero h1 { font-size: 28px; margin: 0 0 8px 0; }
.hero h1 span { color: #5b7ba6; font-weight: 400; }
.hero .sub { color: #8fb3e0; font-size: 13px; }
.badge {
    display: inline-block; font-size: 11px; letter-spacing: .08em;
    padding: 4px 10px; border-radius: 999px; margin-right: 8px;
    background: #152039; color: #8fb3e0; border: 1px solid #22304d;
}
.pcard2 {
    background: linear-gradient(180deg, #131c31, #0e1626);
    border: 1px solid #22304d; border-radius: 12px;
    padding: 14px 16px; position: relative;
}
.prank {
    position: absolute; right: 10px; top: 10px; font-size: 11px; color: #8fb3e0;
    background: #152039; border: 1px solid #22304d; border-radius: 8px; padding: 2px 7px;
}
.pname2 { font-size: 15px; font-weight: 700; margin-bottom: 2px; }
.pmeta2 { font-size: 11px; color: #8fb3e0; }
.pbar2 { height: 8px; background: #0d1627; border-radius: 4px; overflow: hidden; margin: 8px 0 6px; }
.pbar2 > div { height: 100%; background: linear-gradient(90deg, #0891b2, #22d3ee); }
.pbar { display: flex; height: 26px; border-radius: 999px; overflow: hidden;
        border: 1px solid #22304d; margin: 10px 0 4px; }
.pbar .a { background: linear-gradient(90deg, #1d4ed8, #3b82f6); transform-origin: left center;
           animation: growX .8s cubic-bezier(.22,1,.36,1) both; }
.pbar .b { background: linear-gradient(90deg, #10b981, #34d399); transform-origin: right center;
           animation: growX .8s cubic-bezier(.22,1,.36,1) both; }
.bignum { font-size: 42px; font-weight: 800; line-height: 1.1; font-variant-numeric: tabular-nums; }
.pdb { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@keyframes growX { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.hero { animation: fadeUp .45s ease both; }
.xcard, .bcard { animation: fadeUp .5s ease both; }
.xbar { transform-origin: left center; animation: growX .7s cubic-bezier(.22,1,.36,1) both; }
.pcard2 { transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease; }
.pcard2:hover { transform: translateY(-3px); border-color: #3b82f6; box-shadow: 0 8px 22px rgba(59,130,246,.18); }
</style>
"""


def shrink(w, n, pw, pn):
    return (w + pw) / (n + pn)


def pts_of(pts, rank):
    if pd.notna(pts) and pts > 0:
        return float(pts)
    if pd.notna(rank) and rank > 0:
        return max(5.0, 11000.0 / rank ** 1.35)
    return 5.0


def load_matches():
    return _read_matches(tuple((RAW / f"atp_matches_{year}.csv").stat().st_mtime_ns for year in (2024,2025,2026)))


@st.cache_data
def _read_matches(signature):
    frames = []
    for y in (2024, 2025, 2026):
        d = pd.read_csv(RAW / f"atp_matches_{y}.csv")
        d["tourney_date"] = pd.to_datetime(d["tourney_date"].astype(str), format="%Y%m%d")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


@st.cache_data


def load_players():
    path = RAW / "atp_players.csv"
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    out = {}
    for r in d.itertuples(index=False):
        out[int(r.player_id)] = {
            "hand": r.hand if isinstance(r.hand, str) else "",
            "dob": str(int(r.dob)) if pd.notna(r.dob) else "",
            "ht": int(r.height) if pd.notna(r.height) else None,
            "ioc": r.ioc if isinstance(r.ioc, str) else "",
        }
    return out


@st.cache_data


def build(df):
    """时点遍历：先算特征，再用结果更新状态。"""
    recent = defaultdict(lambda: deque(maxlen=10))
    surf = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    dates = defaultdict(list)
    h2h = defaultdict(lambda: [0, 0])
    cur_rank, cur_pts, cur_ioc = {}, {}, {}
    rows = []

    for r in df.sort_values(["tourney_date", "match_num"]).itertuples(index=False):
        wid, lid = int(r.winner_id), int(r.loser_id)
        a, b = (wid, lid) if wid < lid else (lid, wid)
        won_a = 1 if a == wid else 0
        court = r.surface if isinstance(r.surface, str) else "Other"
        day = r.tourney_date.toordinal()
        if isinstance(r.winner_ioc, str):
            cur_ioc[wid] = r.winner_ioc
        if isinstance(r.loser_ioc, str):
            cur_ioc[lid] = r.loser_ioc

        if a == wid:
            pa = pts_of(r.winner_rank_points, r.winner_rank)
            pb = pts_of(r.loser_rank_points, r.loser_rank)
        else:
            pa = pts_of(r.loser_rank_points, r.loser_rank)
            pb = pts_of(r.winner_rank_points, r.winner_rank)

        f = lambda p: shrink(sum(recent[p]), len(recent[p]), 2.5, 5.0)
        s = lambda p: shrink(surf[p][court][0], surf[p][court][1], 3.0, 6.0)
        fat = lambda p: sum(1 for d in dates[p][-30:] if d >= day - 14)
        k = h2h[(a, b)]

        fa_, fb_ = f(a), f(b)
        sa_, sb_ = s(a), s(b)
        fata, fatb = fat(a), fat(b)
        ha = (k[0] + 1) / (k[0] + k[1] + 2)

        rows.append({
            "date": r.tourney_date,
            "split": ("burn" if r.tourney_date < pd.Timestamp("2024-04-01")
                      else "train" if r.tourney_date <= pd.Timestamp("2024-12-31")
                      else "back" if r.tourney_date < pd.Timestamp("2026-01-01") else "oos"),
            "y": won_a,
            "form": fa_ - fb_,
            "surface": sa_ - sb_,
            "ranking": math.log(pa + 1) - math.log(pb + 1),
            "h2h": ha - 0.5,
            "fatigue": fatb - fata,
            # ---- 赛前快照（练习场用，界面显示） ----
            "a_name": r.winner_name if a == wid else r.loser_name,
            "b_name": r.loser_name if a == wid else r.winner_name,
            "a_ioc": r.winner_ioc if a == wid else r.loser_ioc,
            "b_ioc": r.loser_ioc if a == wid else r.winner_ioc,
            "tourney": r.tourney_name,
            "round": r.round,
            "court": court,
            "form_a": fa_, "form_b": fb_,
            "surf_a": sa_, "surf_b": sb_,
            "pts_a": pa, "pts_b": pb,
            "h2h_a": ha, "h2h_b": 1 - ha,
            "fat_a": fata, "fat_b": fatb,
        })

        for pid, w in ((wid, 1), (lid, 0)):
            recent[pid].append(w)
            surf[pid][court][0] += w
            surf[pid][court][1] += 1
            dates[pid].append(day)

        if pd.notna(r.winner_rank):
            cur_rank[wid], cur_pts[wid] = r.winner_rank, r.winner_rank_points
        if pd.notna(r.loser_rank):
            cur_rank[lid], cur_pts[lid] = r.loser_rank, r.loser_rank_points

        h2h[(a, b)][0 if wid == a else 1] += 1

    feats = pd.DataFrame(rows)

    names = {}
    for r in df.itertuples(index=False):
        names[int(r.winner_id)] = r.winner_name
        names[int(r.loser_id)] = r.loser_name

    states = {}
    for pid in recent:
        if len(dates[pid]) < 8:
            continue
        states[pid] = {
            "name": names.get(pid, str(pid)),
            "ioc": cur_ioc.get(pid, ""),
            "rank": int(cur_rank[pid]) if pd.notna(cur_rank.get(pid)) else None,
            "pts": pts_of(cur_pts.get(pid), cur_rank.get(pid)),
            "form": f(pid),
            "surf": {c: shrink(surf[pid][c][0], surf[pid][c][1], 3.0, 6.0) for c in SURFACES},
            "fat": sum(1 for d in dates[pid][-30:] if d >= max(dates[pid]) - 14),
            "matches": len(dates[pid]),
            "last": pd.Timestamp.fromordinal(max(dates[pid])),
        }

    return feats, states, dict(h2h)


def train(feats):
    tr = feats[feats["split"] == "train"]
    scaler = StandardScaler().fit(tr[FEATS])
    model = LogisticRegression(C=0.5, max_iter=1000).fit(scaler.transform(tr[FEATS]), tr["y"])
    return model, scaler


def train_baseline(feats):
    """仅用排名积分特征的基线模型（用于与全模型对比）。"""
    tr = feats[feats["split"] == "train"]
    scaler = StandardScaler().fit(tr[["ranking"]])
    model = LogisticRegression(C=0.5, max_iter=1000).fit(scaler.transform(tr[["ranking"]]), tr["y"])
    return model, scaler


def h2h_rate(h2h, a, b):
    lo, hi = (a, b) if a < b else (b, a)
    k = h2h.get((lo, hi))
    if not k:
        return 0.5, 0, 0
    wa = k[0] if a == lo else k[1]
    wb = k[1] if a == lo else k[0]
    return (wa + 1) / (k[0] + k[1] + 2), wa, wb


def make_features(states, h2h, a, b, court):
    sa, sb = states[a], states[b]
    rate, _, _ = h2h_rate(h2h, a, b)
    return {
        "form": sa["form"] - sb["form"],
        "surface": sa["surf"][court] - sb["surf"][court],
        "ranking": math.log(sa["pts"] + 1) - math.log(sb["pts"] + 1),
        "h2h": rate - 0.5,
        "fatigue": sb["fat"] - sa["fat"],
    }


def prob(model, scaler, f, cols=None):
    cols = cols or FEATS
    x = pd.DataFrame([[f[k] for k in cols]], columns=cols)
    return float(model.predict_proba(scaler.transform(x))[0, 1])
