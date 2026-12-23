"""Compare the methods with Precision@K and Recall@K.

Usage: python -m recommender.evaluate --data-dir data/processed --k 10

Each user's most recent 20% of ratings is held out. A held-out item counts as
relevant if the user liked it. "popular" is the baseline the others must beat.

When tuning, add --validation: it drops the test ratings and splits the rest
again, so the test numbers stay an honest check of the final model.
"""

import argparse

import pandas as pd

from recommender.data import load_dataset
from recommender.model import LIKED_RATING, METHODS, Recommender


def split_by_time(
    ratings: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = ratings.sort_values(["user_id", "timestamp"], kind="stable")
    by_user = ordered.groupby("user_id")
    position = by_user.cumcount()
    size = by_user["item_id"].transform("size")
    in_test = position >= size * (1 - test_fraction)
    return ordered[~in_test], ordered[in_test]


def evaluate(items: pd.DataFrame, ratings: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    train, test = split_by_time(ratings)
    model = Recommender(items, train)
    liked = test[test["rating"] >= LIKED_RATING]
    relevant = liked.groupby("user_id")["item_id"].agg(set)
    if relevant.empty:
        raise ValueError("No liked items in the held-out ratings")

    rows = []
    for method in METHODS:
        precision = recall = 0.0
        for user_id, expected in relevant.items():
            _, results = model.recommend(user_id, k, method)
            hits = len(expected & {result["item_id"] for result in results})
            precision += hits / k
            recall += hits / len(expected)
        rows.append(
            {
                "method": method,
                f"precision@{k}": precision / len(relevant),
                f"recall@{k}": recall / len(relevant),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    items, ratings = load_dataset(args.data_dir)
    if args.validation:
        ratings, _ = split_by_time(ratings)
    table = evaluate(items, ratings, k=args.k)
    print(table.to_string(index=False, float_format="{:.4f}".format))
