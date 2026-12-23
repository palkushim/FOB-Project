# Product Recommendation Engine

[![CI](https://github.com/palkushim/FOB-Project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/palkushim/FOB-Project/actions/workflows/ci.yml)

Collaborative and content-based recommendations, served from a FastAPI endpoint.

Stack: Pandas, scikit-learn, FastAPI.

## Dataset

Version 1 uses [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/)
(about 100k ratings). Movies play the role of products.

The engine only reads two generic files, so a real product dataset can replace
MovieLens without changing the models or the API:

| File | Columns |
| --- | --- |
| `items.csv` | `item_id`, `title`, `text` (any descriptive text: genres, tags, category, description) |
| `ratings.csv` | `user_id`, `item_id`, `rating` (1 to 5), `timestamp` |

Data files are not committed. Use public datasets only.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/prepare_movielens.py   # download and convert the data
pytest                                # tests (no download needed)
python -m recommender.evaluate        # Precision@10 and Recall@10
uvicorn recommender.api:app           # then open http://127.0.0.1:8000/docs
```

Set `DATA_DIR` to serve files from somewhere other than `data/processed`.

### With Docker

Prepare the data first (above), then mount it. The image contains no data.

```bash
docker build -t recommender .
docker run --rm -p 8000:8000 -v "$PWD/data/processed:/data:ro" recommender
```

## API

| Endpoint | Returns |
| --- | --- |
| `GET /health` | Status, item count and user count |
| `GET /recommend/{user_id}?n=10&method=collaborative` | Items for a user. `method`: `collaborative`, `content` or `popular` |
| `GET /similar/{item_id}?n=10&method=content` | Similar items. `method`: `content` or `collaborative` |

New users have no history, so they get popular items. `method_used` in the
response shows which method answered.

## How it works

- **Content-based:** TF-IDF on each item's title and text, compared by cosine similarity with the items the user rated 4 or higher. Recommendations are then weighted by popularity (1 + number of ratings), so unrated items can still appear.
- **Collaborative:** item-item cosine similarity on the ratings matrix.
- **Popular:** most-rated items. This is the fallback and the baseline to beat.
- **Evaluation:** the latest 20% of each user's ratings is held out for testing.

## Results

MovieLens ml-latest-small, held-out test ratings, 590 users:

| Method | Precision@10 | Recall@10 | Against the baseline |
| --- | --- | --- | --- |
| Collaborative | 0.0792 | 0.0830 | Better |
| Content-based | 0.0536 | 0.0498 | About the same |
| Popular (baseline) | 0.0561 | 0.0493 | |

- Collaborative is the default because it clearly wins: +0.023 precision, 95% interval +0.014 to +0.032.
- Content-based scored 0.0095 before popularity weighting. It is now level with the baseline (95% interval -0.009 to +0.004), not better. Its use is items with few or no ratings, which collaborative cannot recommend.

Reproduce with `python -m recommender.evaluate`. When tuning, use `--validation`
and leave the test numbers for the final check.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the review rules, checks and releases.
