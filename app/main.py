from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.logging_setup import get_logger
from mp218.scripts.clean_text import normalise_weather

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"

app = FastAPI(title="MP218 bus delay API")
model = joblib.load(MODEL_PATH)
log = get_logger()


class TripRequest(BaseModel):
    route_km: float
    stops: int
    passengers: int = Field(..., le=150)      # client rule 1: above 150 is impossible
    hour: int
    temp_c: float
    driver_exp_yr: int = Field(..., ge=0)     # client rule 2: below 0 is a typing mistake
    weather: str
    depot_zone: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: TripRequest):
    data = req.model_dump()
    data["weather"] = normalise_weather(pd.Series([data["weather"]])).iloc[0]
    if pd.isna(data["weather"]):
        raise HTTPException(status_code=422, detail="weather must be fog, rain or clear")
    pred = round(float(model.predict(pd.DataFrame([data]))[0]), 2)
    log.info("prediction", extra={"data": {**data, "prediction": pred}})
    return {"prediction": pred}