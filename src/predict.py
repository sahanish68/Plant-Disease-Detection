import argparse
import json
import numpy as np
from PIL import Image
from tensorflow import keras
from src.config import MODEL_DIR, IMAGE_SIZE

def predict(image_path: str):
    model_path = MODEL_DIR / "best_model.keras"
    labels_path = MODEL_DIR / "class_names.json"
    if not model_path.exists() or not labels_path.exists():
        raise FileNotFoundError("Train the model first: python -m src.train")

    model = keras.models.load_model(model_path)
    class_names = json.loads(labels_path.read_text(encoding="utf-8"))
    image = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)[None, ...]
    probabilities = model.predict(array, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:5]

    print("Top predictions:")
    for idx in top_indices:
        print(f"{class_names[int(idx)]}: {probabilities[idx] * 100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a leaf image")
    args = parser.parse_args()
    predict(args.image)
