
import pickle
import pandas as pd

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="AQUAVISTA Water Quality API")

# Load the 15-feature model
with open("aquavista_decision_tree_15.pkl", "rb") as file:
    model = pickle.load(file)

with open("aquavista_feature_names_15.pkl", "rb") as file:
    feature_names = pickle.load(file)

if len(feature_names) != model.n_features_in_:
    raise ValueError("Model and feature names do not match.")


class WaterQualityInput(BaseModel):
    aluminium: float
    ammonia: float
    arsenic: float
    cadmium: float
    chloramine: float
    bacteria: float
    viruses: float
    lead: float
    nitrates: float
    nitrites: float
    perchlorate: float
    radium: float
    selenium: float
    silver: float
    uranium: float


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AQUAVISTA</title>
    </head>
    <body>
        <h1>AQUAVISTA</h1>
        <p>AI-Powered Water Quality Assessment</p>
        <a href="/docs">Open API Documentation</a>
        <br><br>
        <a href="/health">Check API Status</a>
    </body>
    </html>
    """


@app.get("/health")
def health():
    return {
        "status": "online",
        "project": "AQUAVISTA",
        "model": "15-feature Decision Tree",
        "feature_count": len(feature_names)
    }


@app.post("/predict")
def predict_water(data: WaterQualityInput):

    input_data = data.model_dump()

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    result = "Safe" if prediction == 1 else "Unsafe"

    unsafe_probability = float(
        probabilities[list(model.classes_).index(0)]
    )

    safe_probability = float(
        probabilities[list(model.classes_).index(1)]
    )

    probability = (
        safe_probability if prediction == 1
        else unsafe_probability
    )

    return {
        "prediction": int(prediction),
        "result": result,
        "probability": round(probability, 4),
        "unsafe_probability": round(unsafe_probability, 4),
        "safe_probability": round(safe_probability, 4),
        "model": "15-feature Decision Tree"
    }
