# Recommendation System: from popularity baseline to matrix factorisation

Builds and compares four recommenders on **real ratings** and evaluates them the way it matters
in production: *if we show each user 10 items today, how many will they actually like later?*

## Data
[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) from GroupLens: 100,000 ratings
(1 to 5 stars) by 943 users on 1,682 movies. `data.py` downloads it automatically (about 5 MB).
The same methods apply to products in e-commerce: replace "movie rated 4+ stars" with
"product bought".

## Honest evaluation
- **Time-based split:** for every user, the oldest 80% of ratings are used for training and the
  newest 20% for testing. A random split would let the model learn from the future.
- **Hit** = a test movie the user rated 4 or 5 stars.
- **Metrics:** Precision@10, Recall@10, NDCG@10 (rewards hits near the top of the list) and
  catalogue coverage (how much of the catalogue gets recommended at all; popularity models
  recommend the same few items to everyone).
- Already-rated items are never recommended.

## Models
| Model | How it works |
|---|---|
| Popularity | Most-liked items overall. The baseline every personalised model must beat |
| Item-KNN | "People who liked X also liked Y": cosine similarity between mean-centred item columns, top 50 neighbours |
| Matrix factorisation | Learns 32 hidden taste factors per user and item, with user and item biases, trained by SGD (written from scratch in NumPy) |
| Hybrid | Blends the rankings of Item-KNN and matrix factorisation |

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python evaluate.py                # downloads the data on first run; a few minutes
python -m pytest -q               # unit tests on a tiny hand-made dataset
```

Outputs:
- `results.md`: all metrics per model, plus the rating RMSE of matrix factorisation
- `metrics.png`: metric comparison chart
- `sample_recommendations.md`: for three users, the movies they loved, the top 10 recommended,
  and which of those they really did watch and like later

## What to look for
- **Popularity is a strong baseline** on MovieLens; a personalised model must beat it on
  NDCG@10, not just on rating RMSE.
- **Coverage:** personalised models spread recommendations over far more of the catalogue,
  which matters for sellers and for discovery.
- Low rating error (RMSE) does not guarantee good top-10 lists, which is why ranking metrics are
  the main result here.

## Files
| File | Purpose |
|---|---|
| `data.py` | Download, time-based split, relevance labels |
| `recommenders.py` | Popularity, Item-KNN, matrix factorisation (SGD) and hybrid |
| `evaluate.py` | Trains all models, computes metrics, writes results and sample lists |
| `test_recommenders.py` | Unit tests for every model, the split and the metrics |
