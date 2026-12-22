import json
import tensorflow as tf
from tensorflow import keras
from src.config import PROCESSED_DIR, MODEL_DIR, IMAGE_SIZE, BATCH_SIZE, EPOCHS, SEED
from src.model import build_cnn

def load_split(split):
    path = PROCESSED_DIR / split
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.prepare_data")
    return keras.utils.image_dataset_from_directory(
        path,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=(split == "train"),
        seed=SEED,
    )

def main():
    train_ds = load_split("train")
    val_ds = load_split("validation")
    class_names = train_ds.class_names

    # Keep the same class index order across splits.
    if val_ds.class_names != class_names:
        raise RuntimeError("Class folders differ between train and validation sets.")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model = build_cnn(len(class_names))
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "best_model.keras",
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-6,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model.save(MODEL_DIR / "final_model.keras")
    (MODEL_DIR / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "training_history.json").write_text(
        json.dumps({k: [float(v) for v in values] for k, values in history.history.items()}, indent=2),
        encoding="utf-8",
    )
    print(f"Training complete. Model saved in {MODEL_DIR}")

if __name__ == "__main__":
    main()
