"""Load MovieLens 100K (100,000 real ratings by 943 users on 1,682 movies) and split it
by time: for each user, the latest 20% of their ratings go to the test set. This mimics
production, where you recommend the future from the past.

Source: https://grouplens.org/datasets/movielens/100k/  (free for research and education;
see the README in the downloaded folder for the licence terms)
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = HERE / "ml-100k"


def download() -> Path:
    if (DATA_DIR / "u.data").exists():
        return DATA_DIR
    print(f"Downloading {URL} (about 5 MB) ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(HERE)
    return DATA_DIR


def load_ratings() -> pd.DataFrame:
    path = download() / "u.data"
    return pd.read_csv(path, sep="\t", names=["user_id", "item_id", "rating", "timestamp"])


def load_titles() -> pd.Series:
    path = download() / "u.item"
    items = pd.read_csv(path, sep="|", encoding="latin-1", header=None, usecols=[0, 1], names=["item_id", "title"])
    return items.set_index("item_id")["title"]


def temporal_split(ratings: pd.DataFrame, test_frac: float = 0.2, min_ratings: int = 5):
    """Per user: oldest (1 - test_frac) of ratings -> train, newest -> test."""
    ratings = ratings.sort_values(["user_id", "timestamp"])
    rank = ratings.groupby("user_id").cumcount()
    count = ratings.groupby("user_id")["item_id"].transform("size")
    is_test = (rank >= np.ceil(count * (1 - test_frac))) & (count >= min_ratings)
    return ratings[~is_test].reset_index(drop=True), ratings[is_test].reset_index(drop=True)


def relevant_items(test: pd.DataFrame, threshold: int = 4) -> dict[int, set[int]]:
    """What counts as a hit: test movies the user rated 4 or 5 stars."""
    liked = test[test["rating"] >= threshold]
    return liked.groupby("user_id")["item_id"].apply(set).to_dict()
