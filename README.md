# Stress-Detection-Wearable

A machine learning-based stress detection system designed to classify physiological measurements as **Stress** or **Relaxed** using heart rate and heart rate variability (HRV) features.

The project explores how physiological data obtainable from wearable devices can be processed and used with machine learning to identify patterns associated with stress.

---

## Overview

Stress can cause measurable changes in physiological signals, particularly heart rate and heart rate variability. This project uses these measurements as input features for a machine learning model that performs binary stress classification.

The system processes five physiological features:

* **Mean Heart Rate (`mean_hr`)** – Average heart rate during the observation period
* **Heart Rate Standard Deviation (`std_hr`)** – Variation in heart rate
* **Mean RR Interval (`mean_rr`)** – Average time between consecutive heartbeats
* **RR Interval Standard Deviation (`std_rr`)** – Variation between heartbeat intervals
* **RMSSD (`rmssd`)** – Root Mean Square of Successive Differences between RR intervals, commonly used as an HRV measurement

These features are standardized using a fitted scaler before being passed to a trained **Support Vector Machine (SVM)** classifier.

The model returns one of two classifications:

* `0` – Relaxed
* `1` – Stress

---

## System Architecture

The project follows a machine learning inference pipeline:

```text
Physiological Data
        │
        ▼
Heart Rate / HRV Features
        │
        ▼
Feature Scaling
        │
        ▼
Trained SVM Model
        │
        ▼
Stress Classification
        │
        ├── Relaxed
        │
        └── Stress
```

A **FastAPI REST API** provides an interface between the trained machine learning model and applications that need to request stress predictions.

---

## Machine Learning Pipeline

The machine learning workflow consists of:

```text
Physiological Data
        ↓
Data Preprocessing
        ↓
Feature Extraction / Selection
        ↓
Feature Scaling
        ↓
Model Training
        ↓
Support Vector Machine
        ↓
Model Serialization
        ↓
FastAPI Deployment
```

The trained model and feature scaler are stored as serialized `.pkl` files so predictions can be made without retraining the model whenever the application starts.

---

## API

The prediction service is implemented using **FastAPI**.

### Health Check

```http
GET /
```

Response:

```json
{
  "message": "Stress API is running"
}
```

### Predict Stress

```http
POST /predict
```

Example request:

```json
{
  "mean_hr": 82.5,
  "std_hr": 7.2,
  "mean_rr": 730.4,
  "std_rr": 48.1,
  "rmssd": 35.6
}
```

The API scales the supplied features using the trained scaler before passing them to the SVM model.

Example response:

```json
{
  "prediction": 1,
  "prediction_label": "Stress"
}
```

Depending on the model prediction, `prediction_label` will contain either `Stress` or `Relaxed`.

---

## Project Structure

```text
Stress-Detection-Wearable/
│
├── TooStressedApp/
│   └── Application files
│
├── models/
│   ├── svm_stress_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── Machine learning experimentation and analysis
│
├── app.py
├── requirements.txt
└── README.md
```

### `app.py`

Contains the FastAPI application responsible for loading the trained model and scaler and exposing the prediction endpoint.

### `models/`

Contains the serialized machine learning components used during inference.

### `notebooks/`

Contains notebooks used during machine learning experimentation, preprocessing, feature selection, and model development.

### `TooStressedApp/`

Contains the application component of the project.

---

## Technologies

The project uses technologies and libraries including:

* **Python**
* **Scikit-learn**
* **Support Vector Machine (SVM)**
* **FastAPI**
* **NumPy**
* **Pandas**
* **SciPy**
* **Matplotlib**
* **mRMR Feature Selection**
* **Pickle / Model Serialization**

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ioadejuwon/Stress-Detection-Wearable.git
cd Stress-Detection-Wearable
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

#### macOS / Linux

```bash
source .venv/bin/activate
```

#### Windows

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the API

Start the FastAPI development server with Uvicorn:

```bash
uvicorn app:app --reload
```

Once running, the API should be available at:

```text
http://127.0.0.1:8000
```

FastAPI's interactive API documentation can be accessed at:

```text
http://127.0.0.1:8000/docs
```

The documentation interface can be used to test the `/predict` endpoint directly.

---

## Example Prediction with cURL

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d '{
  "mean_hr": 82.5,
  "std_hr": 7.2,
  "mean_rr": 730.4,
  "std_rr": 48.1,
  "rmssd": 35.6
}'
```

Example response:

```json
{
  "prediction": 1,
  "prediction_label": "Stress"
}
```

---

## Potential Applications

This project demonstrates how machine learning can be integrated with physiological measurements for applications such as:

* Wearable stress monitoring
* Personal wellness applications
* Physiological signal analysis
* Real-time stress awareness systems
* Machine learning research involving HRV data

---

## Future Improvements

Potential areas for further development include:

* Real-time integration with wearable sensors
* Collection and processing of live heart rate data
* Additional physiological signals such as electrodermal activity (EDA)
* Evaluation of additional machine learning models
* Personalized stress baselines
* Continuous stress monitoring
* Cloud deployment of the prediction API
* Mobile notifications when prolonged stress patterns are detected
* Improved visualization of stress trends over time

---

## Disclaimer

This project is intended for **educational and research purposes**. Its predictions should not be interpreted as medical diagnoses or used as a substitute for professional medical advice.

---

## Author

**Isaac Oluwasegun Adejuwon**

Computer Science | Machine Learning | Software Development
