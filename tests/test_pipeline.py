"""数据管道回归测试：切分、口径、防泄漏、指标可复现。"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Src"))

from core import FEATS, build, load_matches, train  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_matches()


@pytest.fixture(scope="module")
def built(df):
    return build(df)


@pytest.fixture(scope="module")
def feats(built):
    return built[0]


def test_split_counts(feats):
    assert len(feats) == 8895
    assert feats["split"].value_counts().to_dict() == {
        "back": 2862,
        "train": 2219,
        "oos": 2875,
        "burn": 939,
    }


def test_documented_scope(df):
    score = df["score"].astype(str)
    assert score.str.contains("W/O", case=False).sum() == 62
    assert score.str.contains("RET", case=False).sum() == 255


def test_no_future_leak(df, feats):
    cut = pd.Timestamp("2024-06-30")
    early = build(df[df["tourney_date"] <= cut])[0]
    n = len(early)
    pd.testing.assert_frame_equal(
        feats.iloc[:n][FEATS].reset_index(drop=True),
        early[FEATS].reset_index(drop=True),
        check_exact=False,
        rtol=0,
        atol=1e-9,
    )


def test_metrics_reproduce(feats):
    model, scaler = train(feats)
    sub = feats[feats["split"] == "oos"]
    p = model.predict_proba(scaler.transform(sub[FEATS]))[:, 1]
    assert abs(accuracy_score(sub["y"], p >= 0.5) - 0.653217) < 0.002
