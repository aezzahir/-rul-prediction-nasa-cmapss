from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import xgboost as xgb
import pandas as pd
import json
import os

app = FastAPI(
    title="RUL Prediction API - NASA C-MAPSS",
    description="Predicting Turbofan Engine Remaining Useful Life (RUL)",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load the model and feature list at startup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = xgb.Booster()
model.load_model(os.path.join(BASE_DIR, "engine_model.json"))

with open(os.path.join(BASE_DIR, "features.json"), "r") as f:
    model_features = json.load(f)

# 2. Define the input schema
class EngineData(BaseModel):
    # This structure allows the user to send the sensor readings
    # Example input: {"sensor_11": 47.5, "sensor_4": 1400.2, ... , "s_11_rolling_mean": 46.8}
    data: dict 

@app.get("/")
def read_root():
    return {"status": "RUL Prediction API is Online", "model": "XGBoost_v2_CMAPSS"}

@app.post("/predict")
def predict_rul(input_data: EngineData):
    try:
        # Convert input dict to DataFrame in the correct order
        df = pd.DataFrame([input_data.data])
        
        # Ensure all required features are present
        for col in model_features:
            if col not in df.columns:
                raise HTTPException(status_code=400, detail=f"Missing feature: {col}")
        
        # Reorder columns to match training order
        df = df[model_features]
        
        # Convert to DMatrix for XGBoost prediction
        dmatrix = xgb.DMatrix(df)
        prediction = model.predict(dmatrix)
        
        return {
            "predicted_rul": float(prediction[0]),
            "unit_status": "Maintenance Required" if prediction[0] < 30 else "Healthy"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))