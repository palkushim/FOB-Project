import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recommender.api import app
from recommender.evaluate import evaluate, split_by_time
from recommender.model import Recommender

ITEMS = pd.DataFrame(
    [
        ("p1", "Trail shoes", "running outdoor footwear"),
        ("p2", "Road shoes", "running footwear"),
        ("p3", "Coffee maker", "kitchen appliance"),
        ("p4", "Kettle", "kitchen appliance"),
    ],
    columns=["item_id", "title", "text"],
)
RATINGS = pd.DataFrame(
    [
        ("alice", "p1", 5, 1),
        ("bob", "p1", 5, 1),
        ("bob", "p2", 5, 2),
        ("carol", "p3", 5, 1),
        ("carol", "p4", 4, 2),
        ("dave", "p3", 1, 1),
        ("erin", "p3", 5, 1),
    ],
    columns=["user_id", "item_id", "rating", "timestamp"],
)


def ids(results):
    return [result["item_id"] for result in results]


@pytest.fixture
def model():
    return Recommender(ITEMS, RATINGS)


@pytest.fixture
def client(tmp_path, monkeypatch):
    ITEMS.to_csv(tmp_path / "items.csv", index=False)
    RATINGS.to_csv(tmp_path / "ratings.csv", index=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("method", ["collaborative", "content"])
def test_recommends_related_unseen_item(model, method):
    used, results = model.recommend("alice", method=method)
    assert used == method
    assert ids(results) == ["p2"]


def test_new_user_gets_popular_items(model):
    used, results = model.recommend("nobody")
    assert used == "popular"
    assert ids(results)[0] == "p3"


def test_user_without_likes_gets_popular_unseen_items(model):
    used, results = model.recommend("dave")
    assert used == "popular"
    assert "p3" not in ids(results)


def test_content_prefers_popular_items_but_keeps_unrated_ones():
    items = pd.DataFrame(
        [(i, "Shoes", "running") for i in ("liked", "unrated", "popular")],
        columns=["item_id", "title", "text"],
    )
    ratings = pd.DataFrame(
        [("alice", "liked", 5, 1), ("bob", "popular", 5, 1)],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    used, results = Recommender(items, ratings).recommend("alice", method="content")
    assert used == "content"
    assert ids(results) == ["popular", "unrated"]


def test_similar_excludes_the_item_itself(model):
    assert ids(model.similar("p3")) == ["p4"]


def test_split_holds_out_latest_rating():
    ratings = pd.DataFrame(
        {
            "user_id": ["u"] * 5,
            "item_id": list("abcde"),
            "rating": [5] * 5,
            "timestamp": [5, 4, 3, 2, 1],
        }
    )
    train, test = split_by_time(ratings)
    assert list(test["item_id"]) == ["a"]
    assert len(train) == 4


def test_evaluate_scores_every_method():
    items = pd.DataFrame(
        {"item_id": list("abcde"), "title": list("abcde"), "text": ["shoes"] * 5}
    )
    ratings = pd.DataFrame(
        [(u, i, 5, t) for u in ("u1", "u2") for t, i in enumerate("abcde")],
        columns=["user_id", "item_id", "rating", "timestamp"],
    )
    table = evaluate(items, ratings, k=2)
    assert set(table["method"]) == {"collaborative", "content", "popular"}
    assert table["recall@2"].between(0, 1).all()


def test_api(client):
    assert client.get("/health").json() == {"status": "ok", "items": 4, "users": 5}

    body = client.get("/recommend/alice").json()
    assert body["method_used"] == "collaborative"
    assert ids(body["recommendations"]) == ["p2"]

    assert ids(client.get("/similar/p3").json()["similar"]) == ["p4"]
    assert client.get("/similar/unknown").status_code == 404
    assert client.get("/recommend/alice?n=0").status_code == 422
