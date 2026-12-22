# Product Recommendation Engine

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
