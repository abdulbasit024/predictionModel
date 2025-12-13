import pickle
import numpy as np
import os
import pytest

MODEL_PATH = "trainedModel.pkl"
SCALER_PATH = "scaler.pkl"

def test_files_exist():
    assert os.path.exists(MODEL_PATH), "trainedModel.pkl not found"
    assert os.path.exists(SCALER_PATH), "scaler.pkl not found"

def test_model_loading():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    assert model is not None

def test_scaler_loading():
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    assert scaler is not None

def test_prediction_pipeline():
    # Load artifacts
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    
    # Sample input
    x_new = np.array([[295, 0, 18, 66.6, 64, 0, 0, 50]])
    x_scaled = scaler.transform(x_new)
    prediction = model.predict(x_scaled)
    
    assert len(prediction) == 1
    assert prediction[0] in [0, 1]
