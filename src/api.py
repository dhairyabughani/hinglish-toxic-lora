"""FastAPI service: uvicorn src.api:app --port 8000"""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Hinglish Toxicity Detector", version="1.0")
_clf = None


def get_classifier():
    global _clf
    if _clf is None:
        from .predict import ToxicityClassifier

        _clf = ToxicityClassifier(os.getenv("ADAPTER_DIR", "outputs/lora/adapter"))
    return _clf


class Batch(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(batch: Batch):
    try:
        clf = get_classifier()
    except Exception as e:
        raise HTTPException(503, f"Model not available: {e}")
    return {"predictions": clf.predict(batch.texts)}
