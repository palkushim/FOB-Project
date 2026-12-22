"""Load the two generic input files: items.csv and ratings.csv."""

from pathlib import Path

import pandas as pd

ITEM_COLUMNS = ["item_id", "title", "text"]
RATING_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def _check_columns(frame: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (items, ratings). IDs are strings, so product codes work too."""
    data_dir = Path(data_dir)
    ids = {"user_id": str, "item_id": str}
    items = pd.read_csv(data_dir / "items.csv", dtype=ids)
    ratings = pd.read_csv(data_dir / "ratings.csv", dtype=ids)
    _check_columns(items, ITEM_COLUMNS, "items.csv")
    _check_columns(ratings, RATING_COLUMNS, "ratings.csv")

    items = items[ITEM_COLUMNS].drop_duplicates("item_id")
    items[["title", "text"]] = items[["title", "text"]].fillna("")

    # Keep each user's latest rating of an item, and only items we know about.
    ratings = (
        ratings[RATING_COLUMNS]
        .sort_values("timestamp")
        .drop_duplicates(["user_id", "item_id"], keep="last")
    )
    ratings = ratings[ratings["item_id"].isin(items["item_id"])]
    return items.reset_index(drop=True), ratings.reset_index(drop=True)
