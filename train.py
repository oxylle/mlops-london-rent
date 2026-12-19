"""Пакетное обучение модели оценки аренды."""
import os
import pickle
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from data_split import split_listings

def read_listings():
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


NUMERIC = ["latitude", "longitude", "accommodates", "bathrooms",
           "bedrooms", "beds", "minimum_nights"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]

FEATURES = NUMERIC + CATEGORICAL


def build_pipeline(regressor):
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORICAL),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def main():
    df = read_listings()
    parts = split_listings(df)
    train, validation, test = (parts[name] for name in ("train", "validation", "test"))
    X_train, y_train = train[FEATURES], train["price"]
    X_validation, y_validation = validation[FEATURES], validation["price"]
    X_test, y_test = test[FEATURES], test["price"]

    pipeline = build_pipeline(LinearRegression())
    pipeline.fit(X_train, y_train)
    predictions_before = pipeline.predict(X_test)

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Train: {len(X_train):,} | Validation: {len(X_validation):,} | Test: {len(X_test):,}")
    print(f"Validation MAE: {mean_absolute_error(y_validation, pipeline.predict(X_validation)):.3f}")
    print(f"Test MAE: {mean_absolute_error(y_test, predictions_before):.3f}")
    print(f"Test R²: {r2_score(y_test, predictions_before):.3f}")
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
