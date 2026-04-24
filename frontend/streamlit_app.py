import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Iris Classifier", page_icon="🌸")
st.title("🌸 Iris Flower Classifier")
st.write("Enter the four flower measurements below and click **Predict**.")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=20.0, value=5.1, step=0.1)
    sepal_width  = st.number_input("Sepal Width (cm)",  min_value=0.0, max_value=20.0, value=3.5, step=0.1)

with col2:
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=20.0, value=1.4, step=0.1)
    petal_width  = st.number_input("Petal Width (cm)",  min_value=0.0, max_value=20.0, value=0.2, step=0.1)

if st.button("Predict", type="primary"):
    payload = {
        "sepal_length": sepal_length,
        "sepal_width":  sepal_width,
        "petal_length": petal_length,
        "petal_width":  petal_width,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()

        st.success(f"Predicted class: **{result['class_name'].capitalize()}** (class {result['predicted_class']})")
        st.info(f"Confidence: {result['confidence'] * 100:.1f}%")

        CLASS_COLORS = {"setosa": "🔴", "versicolor": "🟢", "virginica": "🔵"}
        emoji = CLASS_COLORS.get(result["class_name"], "🌸")
        st.markdown(f"## {emoji} {result['class_name'].capitalize()}")

    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the API. Make sure FastAPI is running on http://localhost:8000")
    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e.response.text}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")

st.divider()
st.caption("Iris dataset · RandomForestClassifier · Practical Task 6 + SIS-3")
