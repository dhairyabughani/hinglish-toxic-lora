"""FastAPI service (ONNX Runtime): uvicorn src.api:app --port 8000"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .predict_onnx import OnnxToxicityClassifier

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load at startup so a broken model fails the deploy instead of the first request.
    state["clf"] = OnnxToxicityClassifier(os.getenv("MODEL_DIR", "onnx_model"))
    yield
    state.clear()


app = FastAPI(title="Hinglish Toxicity Detector", version="1.1", lifespan=lifespan)


class Batch(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=16)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(batch: Batch):
    return {"predictions": state["clf"].predict(batch.texts)}
