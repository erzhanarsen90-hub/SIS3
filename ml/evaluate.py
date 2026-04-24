"""
Standalone evaluation script — loads the saved model and prints metrics
on a fresh test split so you can verify the saved artifact any time.
"""

import os
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.joblib")


def evaluate():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run ml/train.py first."
        )

    model = joblib.load(MODEL_PATH)
    iris = load_iris()
    X, y = iris.data, iris.target

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"F1-score : {f1:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=iris.target_names))


if __name__ == "__main__":
    evaluate()
