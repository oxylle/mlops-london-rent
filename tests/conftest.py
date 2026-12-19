from pathlib import Path
import pickle

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from train import FEATURES, build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame({
        "latitude": [51.51, 51.49, 51.52, 51.53],
        "longitude": [-0.12, -0.10, -0.15, -0.20],
        "accommodates": [2, 4, 3, 5],
        "bathrooms": [1, 2, 1, 2],
        "bedrooms": [1, 2, None, 3],
        "beds": [1, 2, 2, 3],
        "minimum_nights": [2, 3, 2, 1],
        "neighbourhood_cleansed": ["Camden", "Islington", "Camden", "Westminster"],
        "property_type": ["Entire rental unit"] * 4,
        "room_type": ["Entire home/apt"] * 4,
        "price": [100, 160, 130, 190],
    })


@pytest.fixture
def pipeline(listings):
    return build_pipeline(LinearRegression()).fit(listings[FEATURES], listings["price"])


@pytest.fixture
def model_path(tmp_path: Path, pipeline):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    return path
