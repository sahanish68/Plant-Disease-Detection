import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from src.config import PROCESSED_DIR, MODEL_DIR, REPORT_DIR, IMAGE_SIZE, BATCH_SIZE

def main():
    model_path = MODEL_DIR / "best_model.keras"
    labels_path = MODEL_DIR / "class_names.json"
    if not model_path.exists() or not labels_path.exists():
        raise FileNotFoundError("Train the model first: python -m src.train")

    class_names = json.loads(labels_path.read_text(encoding="utf-8"))
    test_ds = keras.utils.image_dataset_from_directory(
        PROCESSED_DIR / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )
    if test_ds.class_names != class_names:
        raise RuntimeError("Test class order does not match saved class names.")

    model = keras.models.load_model(model_path)
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    probabilities = model.predict(test_ds)
    y_pred = np.argmax(probabilities, axis=1)

    print("Test accuracy:", float(np.mean(y_true == y_pred)))
    print("\nClassification report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(12, len(class_names) * 0.45), max(10, len(class_names) * 0.4)))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation="vertical", colorbar=False, values_format="d")
    plt.title("Plant Disease CNN — Test Confusion Matrix")
    plt.tight_layout()
    output = REPORT_DIR / "confusion_matrix.png"
    fig.savefig(output, dpi=180)
    print(f"Confusion matrix saved to {output}")

if __name__ == "__main__":
    main()
