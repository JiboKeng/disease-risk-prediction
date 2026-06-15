
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Clinical Disease Risk Prediction API",
    description="Production inference endpoint for evaluating cardiovascular risk profiles.",
    version="1.0.0"
)

# Target directory path configurations
models_dir = os.getenv("MODELS_DIR")
chosen_model = os.getenv("CHOSEN_MODEL")


def load_model_artifact(model_name: str):
    path = os.path.join(models_dir, model_name)
    if not os.path.exists(path):
        raise RuntimeError(f"Requested model artifact missing at path: {path}")
    return joblib.load(path)

try:
    model_pipeline = load_model_artifact(chosen_model)
except Exception as e:
    print(f"CRITICAL STARTUP ERROR: {str(e)}")
    model_pipeline = None

class PatientMetricsPayload(BaseModel):
    age: float = Field(..., example=54.0)
    trestbps: float = Field(..., example=130.0)
    chol: float = Field(..., example=250.0)
    thalach: float = Field(..., example=150.0)
    oldpeak: float = Field(..., example=1.5)
    sex: int = Field(..., example=1)
    cp: int = Field(..., example=2)
    fbs: int = Field(..., example=0)
    restecg: int = Field(..., example=1)
    exang: int = Field(..., example=0)
    slope: int = Field(..., example=1)
    oldpeak_ordinal: int = Field(..., example=1)
    bp_ordinal: int = Field(..., example=2)

@app.get("/health", tags=["Infrastructure"])
def health_check():
    return {"status": "healthy", "model_loaded": model_pipeline is not None}

@app.post("/predict", tags=["Inference"])
def predict_risk(payload: PatientMetricsPayload):
    if model_pipeline == None:
        raise HTTPException(status_code=503, detail="Model pipeline registry uninitialized.")
    
    try:
        input_data = pd.DataFrame([payload.model_dump()])
        
        # Calculates probabilities
        probability = model_pipeline.predict_proba(input_data)[0][1]
        prediction = int(model_pipeline.predict(input_data)[0])
        
        return {
            "risk_prediction": prediction,
            "risk_probability": round(float(probability), 4),
            "engine_version": chosen_model
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution engine failure: {str(e)}")