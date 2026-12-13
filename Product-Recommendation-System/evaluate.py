"""Train all recommenders on the past and score their top-10 lists on each user's future ratings.

Usage:  python evaluate.py           (downloads MovieLens 100K on first run; MF training takes a few minutes)
Writes: results.md, metrics.png, sample_recommendations.md
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import load_ratings, load_titles, relevant_items, temporal_split  # noqa: E402
from recommenders import Hybrid, ItemKNN, MatrixFactorization, Popularity  # noqa: E402

HERE = Path(__file__).resolve().parent
K = 10


def precision_recall_ndcg(recs: list[int], relevant: set[int], k: int = K) -> tuple[float, float, float]:
    hits = [1.0 if item in relevant else 0.0 for item in recs[:k]]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
    ideal = sum(1 / np.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return precision, recall, (dcg / ideal if ideal else 0.0)


def evaluate(model, relevant: dict[int, set[int]], n_items: int, k: int = K) -> dict:
    p, r, n, recommended = [], [], [], set()
    for user, items in relevant.items():
        recs = model.recommend(user, k)
        recommended.update(recs)
        pi, ri, ni = precision_recall_ndcg(recs, items, k)
        p.append(pi), r.append(ri), n.append(ni)
    return {f"Precision@{k}": np.mean(p), f"Recall@{k}": np.mean(r), f"NDCG@{k}": np.mean(n),
            "Catalogue coverage": len(recommended) / n_items}


def rmse(model: MatrixFactorization, test: pd.DataFrame) -> float:
    pred = np.array([model.predict(u, i) for u, i in zip(test["user_id"], test["item_id"])])
    return float(np.sqrt(np.mean((pred - test["rating"].to_numpy()) ** 2)))


def main() -> None:
    ratings = load_ratings()
    titles = load_titles()
    train, test = temporal_split(ratings)
    relevant = relevant_items(test)
    n_items = ratings["item_id"].nunique()
    print(f"{len(ratings):,} ratings | train {len(train):,} | test {len(test):,} | "
          f"{len(relevant)} users with at least one 4-5 star test rating")

    mf = MatrixFactorization()
    models = {"Popularity": Popularity(), "Item-KNN": ItemKNN(), "Matrix factorisation": mf,
              "Hybrid (KNN + MF)": Hybrid(ItemKNN(), MatrixFactorization())}
    rows = []
    for name, model in models.items():
        t0 = time.time()
        model.fit(train)
        row = {"model": name, **evaluate(model, relevant, n_items), "fit seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"{name:<22} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if isinstance(v, float)))

    res = pd.DataFrame(rows).set_index("model")
    mf_rmse = rmse(mf, test)
    lines = ["# Results (MovieLens 100K, time-based split)", "",
             f"Train on each user's oldest 80% of ratings, test on the newest 20%. A hit = a test movie "
             f"rated 4 or 5 stars. {len(relevant)} users evaluated.", "",
             res.round(3).to_markdown(), "",
             f"Matrix factorisation rating error on the test set: RMSE = {mf_rmse:.3f} stars.", ""]
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")

    metrics = [c for c in res.columns if c != "fit seconds"]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(res)
    for j, (name, row) in enumerate(res.iterrows()):
        ax.bar(x + j * width - 0.4 + width / 2, row[metrics], width, label=name)
    ax.set_xticks(x, metrics)
    ax.set_title("Top-10 recommendation quality (higher is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "metrics.png", dpi=130)
    plt.close(fig)

    best_name = res[f"NDCG@{K}"].idxmax()
    best = models[best_name]
    sample_users = list(relevant)[:3]
    out = [f"# Sample recommendations ({best_name})", ""]
    for u in sample_users:
        liked = train[(train["user_id"] == u) & (train["rating"] >= 5)].sort_values("timestamp").tail(5)
        out += [f"## User {u}", "Recently loved: " + "; ".join(titles[i] for i in liked["item_id"]), "",
                "Recommended:"]
        for item in best.recommend(u, K):
            mark = " **(watched and liked later)**" if item in relevant[u] else ""
            out.append(f"- {titles[item]}{mark}")
        out.append("")
    (HERE / "sample_recommendations.md").write_text("\n".join(out), encoding="utf-8")
    print("\nWrote results.md, metrics.png, sample_recommendations.md")


if __name__ == "__main__":
    main()
