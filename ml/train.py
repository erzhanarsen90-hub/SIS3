"""
Train a RandomForestClassifier on the Iris dataset.
Logs parameters, metrics, and the model artifact to MLflow,
then registers the model in the MLflow Model Registry.
"""

import os
import joblib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# ── paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.joblib")

# ── hyperparameters ────────────────────────────────────────────────────────
N_ESTIMATORS = 100
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_NAME = "iris_classifier_model"
EXPERIMENT_NAME = "iris_classification"


def train():
    # Load data
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Configure MLflow
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run():
        # Train
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1-score : {f1:.4f}")

        # Log to MLflow
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        # Save model locally
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

        # Log artifact and register model
        mlflow.log_artifact(MODEL_PATH, artifact_path="model_file")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="sklearn_model",
            registered_model_name=MODEL_NAME,
        )
        print(f"Model registered in MLflow as '{MODEL_NAME}'")

    return model, accuracy, f1


if __name__ == "__main__":
    train()
