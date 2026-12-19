import pickle

import numpy as np

from train import FEATURES


def test_pipeline_transforms_and_predicts(pipeline, listings):
    features = listings[FEATURES].copy()
    features.loc[0, "neighbourhood_cleansed"] = "Unseen neighbourhood"
    transformed = pipeline.named_steps["preprocessor"].transform(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] > len(FEATURES)
    predictions = pipeline.predict(features)
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()


def test_predictions_survive_serialization(pipeline, model_path, listings):
    with model_path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_array_equal(
        restored.predict(listings[FEATURES]), pipeline.predict(listings[FEATURES])
    )
