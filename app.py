import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

with open("models/svm_stress_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


class StressInput(BaseModel):
    mean_hr: float
    std_hr: float
    mean_rr: float
    std_rr: float
    rmssd: float


@app.get("/")
def root():
    return {"message": "Stress API is running"}


@app.post("/predict")
def predict(data: StressInput):
    x = np.array([[
        data.mean_hr,
        data.std_hr,
        data.mean_rr,
        data.std_rr,
        data.rmssd
    ]])

    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]

    return {
        "prediction": int(pred),
        "prediction_label": "Stress" if pred == 1 else "Relaxed"
    }