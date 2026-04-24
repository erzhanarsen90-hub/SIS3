from fastapi import FastAPI, HTTPException
import numpy as np

from app.schemas import IrisFeatures, PredictionResponse
from app.model_loader import get_model

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

app = FastAPI(
    title="Iris Classifier API",
    description="FastAPI ML service that classifies Iris flowers using a trained RandomForestClassifier.",
    version="1.0.0",
)


@app.get("/", summary="Health check")
def root():
    return {"message": "ML API is running"}


@app.post("/predict", response_model=PredictionResponse, summary="Predict Iris class")
def predict(features: IrisFeatures):
    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    X = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]])

    predicted_class = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    confidence = float(probabilities[predicted_class])

    return PredictionResponse(
        predicted_class=predicted_class,
        class_name=CLASS_NAMES[predicted_class],
        confidence=round(confidence, 4),
    )
