import io
import json
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.keras"
LABELS_PATH = ROOT / "models" / "class_names.json"
IMAGE_SIZE = (128, 128)

app = FastAPI(title="Plant Disease Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_class_names = None

@app.on_event("startup")
def load_artifacts():
    global _model, _class_names
    if MODEL_PATH.exists() and LABELS_PATH.exists():
        _model = keras.models.load_model(MODEL_PATH)
        _class_names = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

@app.get("/")
def root():
    return {"message": "Plant Disease Detection API", "model_loaded": _model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if _model is None or _class_names is None:
        raise HTTPException(
            status_code=503,
            detail="Model files not found. Train the CNN and restart the API.",
        )
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, WEBP, or BMP image.")

    contents = await file.read()
    if len(contents) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 8 MB or smaller.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB").resize(IMAGE_SIZE)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    array = np.asarray(image, dtype=np.float32)[None, ...]
    probabilities = _model.predict(array, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]
    predictions = [
        {"class_name": _class_names[int(i)], "confidence": float(probabilities[i])}
        for i in top_indices
    ]
    return {
        "prediction": predictions[0],
        "top_predictions": predictions,
        "disclaimer": "Educational prediction only. Not a professional agricultural diagnosis.",
    }
