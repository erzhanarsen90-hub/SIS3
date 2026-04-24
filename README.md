# Iris Classifier — Practical Task 6 + SIS-3

A production-style ML project that trains a RandomForestClassifier on the Iris dataset, exposes it through a FastAPI REST API, tracks experiments with MLflow, and provides a Streamlit web UI — all containerised with Docker.

---

## How this satisfies Practical Task 6

| Requirement | Implementation |
|---|---|
| Train a classification model | `ml/train.py` — RandomForestClassifier on Iris |
| Save model as `model.joblib` | Saved to `models/model.joblib` via `joblib.dump` |
| FastAPI API | `app/main.py` |
| `GET /` endpoint | Returns `{"message": "ML API is running"}` |
| `POST /predict` endpoint | Accepts 4 features, returns class + confidence |
| `requirements.txt` | Root-level `requirements.txt` |
| `Dockerfile` | Root-level `Dockerfile` for FastAPI |
| Runs locally and in Docker | See instructions below |

## How this satisfies SIS-3

| Requirement | Implementation |
|---|---|
| Streamlit frontend | `frontend/streamlit_app.py` |
| MLflow experiment tracking | `ml/train.py` — logs params, metrics, artifacts |
| Log model parameters & metrics | `n_estimators`, `random_state`, accuracy, F1 |
| Register model in Model Registry | Registered as `iris_classifier_model` |

---

## Project structure

```
ml-fastapi-docker-sis3/
├── app/
│   ├── main.py          # FastAPI app (routes)
│   ├── schemas.py       # Pydantic request/response models
│   └── model_loader.py  # Lazy model loader (singleton)
├── frontend/
│   └── streamlit_app.py # Streamlit UI
├── ml/
│   ├── train.py         # Training + MLflow logging
│   └── evaluate.py      # Standalone evaluation script
├── models/
│   └── model.joblib     # Saved model (created by train.py)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .gitignore
```

---

## 1. Install dependencies

```bash
cd ml-fastapi-docker-sis3
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Train the model

> **Important:** MLflow must be running before training so the run is logged correctly. Start it first (Step 5), or train without it by editing `train.py` and removing the MLflow lines temporarily.

```bash
# From the project root
python ml/train.py
```

Expected output:
```
Accuracy : 1.0000
F1-score : 1.0000
Model saved to .../models/model.joblib
Model registered in MLflow as 'iris_classifier_model'
```

To verify the saved model independently:
```bash
python ml/evaluate.py
```

---

## 3. Run FastAPI locally

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

## 4. Test the API

### Health check
```bash
curl http://localhost:8000/
```
Response:
```json
{"message": "ML API is running"}
```

### Predict (curl)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width":  3.5,
    "petal_length": 1.4,
    "petal_width":  0.2
  }'
```

Response:
```json
{
  "predicted_class": 0,
  "class_name": "setosa",
  "confidence": 1.0
}
```

### Predict (Python)
```python
import requests

response = requests.post("http://localhost:8000/predict", json={
    "sepal_length": 6.3,
    "sepal_width":  3.3,
    "petal_length": 6.0,
    "petal_width":  2.5
})
print(response.json())
# {'predicted_class': 2, 'class_name': 'virginica', 'confidence': 0.97}
```

---

## 5. Open Swagger docs

Visit: [http://localhost:8000/docs](http://localhost:8000/docs)

The interactive Swagger UI lets you test both endpoints directly in the browser.

---

## 6. Run MLflow UI

```bash
mlflow server --host 0.0.0.0 --port 5000
```

Then open: [http://localhost:5000](http://localhost:5000)

You will see the `iris_classification` experiment with logged runs.

---

## 7. Run Streamlit frontend

Make sure FastAPI is running first, then:

```bash
streamlit run frontend/streamlit_app.py
```

Open: [http://localhost:8501](http://localhost:8501)

Enter the four measurements, click **Predict**, and see the result.

---

## 8. Run with Docker (Compose)

**Prerequisites:** Docker Desktop must be running.

```bash
# Train the model first (needs to exist before building the image)
python ml/train.py

# Build and start all three services
docker-compose up --build
```

| Service | URL |
|---|---|
| FastAPI | http://localhost:8000 |
| Swagger docs | http://localhost:8000/docs |
| Streamlit | http://localhost:8501 |
| MLflow UI | http://localhost:5000 |

To stop:
```bash
docker-compose down
```

---

## 9. Build FastAPI image manually

```bash
# Train first so models/model.joblib exists
python ml/train.py

# Build
docker build -t iris-api .

# Run
docker run -p 8000:8000 iris-api
```

---

## Example JSON request for /predict

```json
{
  "sepal_length": 5.1,
  "sepal_width":  3.5,
  "petal_length": 1.4,
  "petal_width":  0.2
}
```

**Class index → name mapping:**
- `0` → setosa
- `1` → versicolor
- `2` → virginica

---

## Screenshots / results to prepare for submission

1. `ml/train.py` terminal output showing accuracy and F1-score
2. MLflow UI (`http://localhost:5000`) — experiment runs page
3. MLflow run detail page — parameters and metrics
4. MLflow Model Registry page showing `iris_classifier_model`
5. Swagger UI (`http://localhost:8000/docs`) — showing both endpoints
6. `/predict` response in Swagger or Postman
7. Streamlit UI (`http://localhost:8501`) — before and after predict
8. `docker-compose up` terminal output (all services green)
