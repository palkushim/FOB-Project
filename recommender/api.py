"""HTTP API. Run with: uvicorn recommender.api:app"""

import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request

from recommender.data import load_dataset
from recommender.model import Recommender

Count = Annotated[int, Query(ge=1, le=100)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    items, ratings = load_dataset(os.getenv("DATA_DIR", "data/processed"))
    app.state.model = Recommender(items, ratings)
    yield


app = FastAPI(title="Product Recommendation Engine", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    model = request.app.state.model
    return {
        "status": "ok",
        "items": len(model.item_index),
        "users": len(model.user_index),
    }


@app.get("/recommend/{user_id}")
def recommend(
    request: Request,
    user_id: str,
    n: Count = 10,
    method: Literal["collaborative", "content", "popular"] = "collaborative",
):
    """New users get popular items; method_used says which method answered."""
    used, results = request.app.state.model.recommend(user_id, n, method)
    return {"user_id": user_id, "method_used": used, "recommendations": results}


@app.get("/similar/{item_id}")
def similar(
    request: Request,
    item_id: str,
    n: Count = 10,
    method: Literal["collaborative", "content"] = "content",
):
    model = request.app.state.model
    if item_id not in model.item_index:
        raise HTTPException(status_code=404, detail="Unknown item_id")
    return {
        "item_id": item_id,
        "method_used": method,
        "similar": model.similar(item_id, n, method),
    }
