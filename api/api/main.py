
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
import json
import sys

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fedlogin.models.builder import build_model
from fedlogin.data.urls import normalize_url

MODEL_DIR = ROOT / "results" / "deployment_url_model"
REPORT_PATH = MODEL_DIR / "report.json"
CHECKPOINT_PATH = MODEL_DIR / "model.pt"


def to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{
            key: to_namespace(item) for key, item in value.items()
        })
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


if not REPORT_PATH.exists() or not CHECKPOINT_PATH.exists():
    raise RuntimeError(
        "Model files not found. Train the URL-only model first."
    )

with REPORT_PATH.open(encoding="utf-8") as file:
    saved_run = json.load(file)

# Rebuild from the exact configuration saved with this experiment.
cfg = to_namespace(saved_run["config"])
if cfg.model.mode != "url_only":
    raise RuntimeError("The deployment checkpoint is not URL-only.")

device = torch.device("cpu")
model, url_tokenizer, content_tokenizer = build_model(cfg)

state = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)
model.load_state_dict(state)
model.to(device)
model.eval()

app = FastAPI(
    title="FedLogin-Guard API",
    description="URL phishing risk analysis using the trained Transformer.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ScanRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


@app.get("/")
def home():
    return {
        "project": "FedLogin-Guard",
        "status": "running",
        "model": "URL-only Transformer"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(device)
    }


@app.post("/predict")
def predict_url(request: ScanRequest):
    raw_url = request.url.strip()
    parsed = urlparse(raw_url)

    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid URL beginning with http:// or https://"
        )

    try:
        url = normalize_url(raw_url)

        url_ids, url_mask = url_tokenizer.encode_batch([url])
        content_ids, content_mask = content_tokenizer.encode_batch([""])

        with torch.inference_mode():
            logits = model(
                torch.from_numpy(url_ids).to(device),
                torch.from_numpy(url_mask).to(device),
                torch.from_numpy(content_ids).to(device),
                torch.from_numpy(content_mask).to(device)
            )
            probability = torch.sigmoid(logits).item()

        prediction = "phishing" if probability >= 0.5 else "legitimate"

        if probability >= 0.80:
            risk = "High"
        elif probability >= 0.50:
            risk = "Medium"
        else:
            risk = "Low"

        return {
            "url": raw_url,
            "prediction": prediction,
            "phishing_probability": round(probability, 6),
            "confidence": round(max(probability, 1 - probability), 6),
            "risk_level": risk,
            "model": "URL-only Transformer",
            "disclaimer": (
                "This is a model estimate, not a guarantee. "
                "Do not enter credentials on suspicious websites."
            )
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {type(exc).__name__}: {exc}"
        )
