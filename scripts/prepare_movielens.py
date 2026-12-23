"""Download MovieLens ml-latest-small and convert it to items.csv and ratings.csv.

Usage: python scripts/prepare_movielens.py
"""

import argparse
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main(output_dir: Path) -> None:
    print(f"Downloading {URL}")
    # certifi: some systems do not trust the site's certificate authority yet.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, timeout=60, context=context) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    def read(name: str) -> pd.DataFrame:
        with archive.open(f"ml-latest-small/{name}.csv") as file:
            return pd.read_csv(file)

    movies, ratings, tags = read("movies"), read("ratings"), read("tags")

    tag_text = tags.groupby("movieId")["tag"].agg(lambda t: " ".join(t.astype(str)))
    genres = movies["genres"].replace("(no genres listed)", "")
    movies["text"] = (
        genres.str.replace("|", " ", regex=False)
        + " "
        + movies["movieId"].map(tag_text).fillna("")
    ).str.strip()

    items = movies.rename(columns={"movieId": "item_id"})
    ratings = ratings.rename(columns={"movieId": "item_id", "userId": "user_id"})

    output_dir.mkdir(parents=True, exist_ok=True)
    items[["item_id", "title", "text"]].to_csv(output_dir / "items.csv", index=False)
    ratings[["user_id", "item_id", "rating", "timestamp"]].to_csv(
        output_dir / "ratings.csv", index=False
    )
    print(f"Wrote {len(items)} items and {len(ratings)} ratings to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    main(parser.parse_args().output_dir)
