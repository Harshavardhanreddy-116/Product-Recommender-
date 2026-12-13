"""Unit tests on a tiny made-up rating set (no download).  Run:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from data import relevant_items, temporal_split
from evaluate import precision_recall_ndcg
from recommenders import Hybrid, ItemKNN, MatrixFactorization, Popularity


def tiny():
    # users 1-3 love items 10 and 11 together; user 4 has seen only item 10
    rows = [(1, 10, 5, 1), (1, 11, 5, 2), (1, 12, 1, 3),
            (2, 10, 5, 1), (2, 11, 4, 2), (2, 13, 2, 3),
            (3, 10, 4, 1), (3, 11, 5, 2), (3, 12, 2, 3),
            (4, 10, 5, 1), (4, 13, 1, 2)]
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])


@pytest.mark.parametrize("model", [Popularity(), ItemKNN(neighbours=3), MatrixFactorization(epochs=200, factors=4)])
def test_recommends_item_11_to_user_4(model):
    model.fit(tiny())
    recs = model.recommend(4, k=1)
    assert recs == [11]


def test_never_recommends_seen_items():
    model = Popularity().fit(tiny())
    assert not set(model.recommend(1, k=5)) & {10, 11, 12}


def test_hybrid_runs():
    model = Hybrid(Popularity(), ItemKNN(neighbours=3)).fit(tiny())
    assert model.recommend(4, k=1) == [11]


def test_unknown_user_gets_empty_list():
    assert Popularity().fit(tiny()).recommend(999) == []


def test_temporal_split_takes_latest():
    df = pd.DataFrame({"user_id": [1] * 10, "item_id": range(10), "rating": 5, "timestamp": range(10)})
    train, test = temporal_split(df, test_frac=0.2)
    assert list(test["item_id"]) == [8, 9]
    assert train["timestamp"].max() < test["timestamp"].min()


def test_relevant_items_uses_threshold():
    df = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [5, 6, 7], "rating": [4, 3, 5], "timestamp": 0})
    assert relevant_items(df) == {1: {5}, 2: {7}}


def test_ranking_metrics():
    p, r, n = precision_recall_ndcg([1, 2, 3, 4], {1, 9}, k=4)
    assert p == 0.25 and r == 0.5
    assert n == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert precision_recall_ndcg([1, 2], {1, 2}, k=2)[2] == pytest.approx(1.0)
