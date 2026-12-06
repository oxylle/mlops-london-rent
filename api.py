"""HTTP API для предсказания цены аренды."""
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, FiniteFloat


class Listing(BaseModel):
    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: FiniteFloat
    bathrooms: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    minimum_nights: FiniteFloat
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="London Rental Price API", lifespan=lifespan)


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing, request: Request) -> Prediction:
    features = {
        name: float("nan") if value is None else value
        for name, value in listing.model_dump().items()
    }
    frame = pd.DataFrame([features])
    price = request.app.state.pipeline.predict(frame)[0]
    return Prediction(predicted_price=float(price))
