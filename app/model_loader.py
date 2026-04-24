"""
Loads the trained model once at startup and exposes it for reuse.
"""

import os
import joblib

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.joblib")

_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Run 'python ml/train.py' first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model
