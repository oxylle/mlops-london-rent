import pytest
from fastapi.testclient import TestClient

from api import app
from train import FEATURES


def test_predict_uses_saved_pipeline(monkeypatch, model_path, pipeline, listings):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    row = listings[FEATURES].iloc[[0]]
    payload = row.iloc[0].to_dict()
    payload.pop("bedrooms")
    row = row.copy()
    row["bedrooms"] = float("nan")

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["predicted_price"] == pytest.approx(pipeline.predict(row)[0])


def test_predict_rejects_empty_payload(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        assert client.post("/predict", json={}).status_code == 422
