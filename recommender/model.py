"""Content-based, collaborative and popularity recommendations.

Both personalised methods represent every item as a unit-length vector:

* content: TF-IDF of the item's text
* collaborative: the ratings the item received, one dimension per user

The dot product of two vectors is then their cosine similarity. A user is
scored by comparing all items with the ones that user liked. Similarities are
computed per request, so no item x item matrix is held in memory.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

LIKED_RATING = 4.0
METHODS = ("collaborative", "content", "popular")


class Recommender:
    def __init__(self, items: pd.DataFrame, ratings: pd.DataFrame):
        self.item_ids = items["item_id"].to_numpy()
        self.titles = items["title"].to_numpy()
        self.item_index = {item: i for i, item in enumerate(self.item_ids)}

        rows = ratings["item_id"].map(self.item_index).to_numpy(dtype=int)
        user_codes, users = pd.factorize(ratings["user_id"])
        values = ratings["rating"].to_numpy(dtype=float)
        self.user_index = {user: i for i, user in enumerate(users)}

        n_items = len(self.item_ids)
        ratings_matrix = csr_matrix(
            (values, (rows, user_codes)), shape=(n_items, len(users))
        )
        self._user_ratings = ratings_matrix.T.tocsr()
        self._popularity = np.bincount(rows, minlength=n_items).astype(float)
        self._vectors = {
            "collaborative": normalize(ratings_matrix),
            "content": TfidfVectorizer(stop_words="english").fit_transform(
                items["title"] + " " + items["text"]
            ),
        }

    def recommend(
        self, user_id: str, n: int = 10, method: str = "collaborative"
    ) -> tuple[str, list[dict]]:
        """Return (method actually used, recommendations).

        Users who are unknown, or who have not liked anything yet, get the most
        popular items. Items the user already rated are never returned.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")

        seen = np.array([], dtype=int)
        liked, weights = seen, np.array([])
        user = self.user_index.get(user_id)
        if user is not None:
            row = self._user_ratings[user]
            seen = row.indices
            is_liked = row.data >= LIKED_RATING
            liked, weights = seen[is_liked], row.data[is_liked]

        if method != "popular" and len(liked):
            results = self._top(self._score(method, liked, weights), seen, n)
            if results:
                return method, results
        return "popular", self._top(self._popularity, seen, n)

    def similar(
        self, item_id: str, n: int = 10, method: str = "content"
    ) -> list[dict]:
        """Items most similar to item_id. Raises KeyError if it is unknown."""
        if method not in self._vectors:
            raise ValueError(f"method must be one of {tuple(self._vectors)}")
        item = np.array([self.item_index[item_id]])
        return self._top(self._score(method, item, np.ones(1)), item, n)

    def _score(
        self, method: str, liked: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        vectors = self._vectors[method]
        profile = vectors[liked].T @ weights
        return vectors @ profile

    def _top(self, scores: np.ndarray, exclude: np.ndarray, n: int) -> list[dict]:
        scores = scores.copy()
        scores[exclude] = 0
        order = np.argsort(-scores, kind="stable")[:n]
        return [
            {
                "item_id": str(self.item_ids[i]),
                "title": str(self.titles[i]),
                "score": round(float(scores[i]), 4),
            }
            for i in order
            if scores[i] > 0
        ]
