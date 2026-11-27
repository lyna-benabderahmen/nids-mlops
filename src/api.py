"""Serve predictions for flow feature records with the model trained by the app."""
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model import MODEL_PATH, predict

app = FastAPI(title="NIDS prediction API")


class Flows(BaseModel):
    rows: list[dict[str, float | str | None]] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"model_ready": MODEL_PATH.is_file()}


@app.post("/predict")
def classify(payload: Flows):
    try:
        predictions, run_id = predict(pd.DataFrame(payload.rows))
    except FileNotFoundError as exc:
        raise HTTPException(503, "Train a model in the dashboard first.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"run_id": run_id, "predictions": predictions.to_dict(orient="records")}
