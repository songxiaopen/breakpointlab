"""Pre-match point efficiency, Elo and expanding annual evaluation."""
from collections import defaultdict
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from core import FEATS, SURFACES, train

VARIANTS = {
    "发接球增强": FEATS + ["points"],
    "双 Elo 增强": FEATS + ["elo", "court_elo"],
    "综合增强": FEATS + ["points", "elo", "court_elo"],
    "五项重训": FEATS,
    "原版": FEATS,
}

def rates(counts):
    won, served, breaks, received = counts
    return (won + 128)/(served + 200), (breaks + 72)/(received + 200)

def differences(stats, a, b, court):
    x, y = stats[a], stats[b]
    return dict(points=sum(x["rates"])-sum(y["rates"]), elo=x["elo"]-y["elo"],
                court_elo=x.get(court, 1500)-y.get(court, 1500))

def history(df, feats):
    ratings = defaultdict(lambda: 1500.)
    counts = defaultdict(lambda: np.zeros(4))
    def snapshot(i):
        return {"rates": rates(counts[i]), "elo": ratings[i],
                **{c: ratings[i,c] for c in SURFACES}}
    rows = []
    for t in df.sort_values(["tourney_date","match_num"]).itertuples():
        w, l = int(t.winner_id), int(t.loser_id)
        a, b = sorted((w,l))
        rows.append(differences({i:snapshot(i) for i in (a,b)}, a,b,t.surface))
        if "W/O" in str(t.score):
            continue
        for i,j in [(w,l), ((w,t.surface),(l,t.surface))]:
            delta = 32/(1+10**((ratings[i]-ratings[j])/400))
            ratings[i] += delta
            ratings[j] -= delta
        x,y = t.w_1stWon+t.w_2ndWon,t.l_1stWon+t.l_2ndWon
        n,m = t.w_svpt,t.l_svpt
        if 0 <= x <= n and 0 <= y <= m:
            counts[w] += [x,n,m-y,m]
            counts[l] += [y,m,n-x,n]
    return feats.join(pd.DataFrame(rows)), {i:snapshot(i) for i in counts}

def fit(data, cols):
    scaler = StandardScaler(with_mean=False).fit(data[cols])
    model = LogisticRegression(C=.5, fit_intercept=False, max_iter=1000)
    return model.fit(scaler.transform(data[cols]), data.y), scaler

@st.cache_data
def evaluate(df, feats):
    data, stats = history(df, feats)
    original = train(data)
    rows, models = [], {}
    for year, split in [(2025,"back"), (2026,"oos")]:
        test = data[data.split == split]
        past = data[(data.split != "burn") & (data.date.dt.year < year)]
        for name, cols in VARIANTS.items():
            model, scaler = original if name == "原版" else fit(past, cols)
            models[name] = model, scaler
            p = model.predict_proba(scaler.transform(test[cols]))[:,1]
            rows.append({"年份":str(year),"模型":name,"场次":len(test),
                         "准确率 ↑":f"{accuracy_score(test.y,p>=.5):.2%}",
                         "AUC ↑":round(roc_auc_score(test.y,p),5),
                         "Brier ↓":round(brier_score_loss(test.y,p),5)})
    return models, stats, pd.DataFrame(rows)
