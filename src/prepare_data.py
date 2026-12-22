"""Create stratified train/validation/test folders from class-wise raw folders."""
import random
import shutil
from pathlib import Path
from src.config import RAW_DIR, PROCESSED_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw dataset folder not found: {RAW_DIR}\n"
            "Download PlantVillage and place class folders inside data/raw/."
        )

    class_dirs = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class folders found in {RAW_DIR}")

    random.seed(SEED)
    for split in ("train", "validation", "test"):
        split_dir = PROCESSED_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True)

    total = 0
    print(f"Found {len(class_dirs)} classes.")
    for class_dir in class_dirs:
        images = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) < 3:
            print(f"Skipping {class_dir.name}: fewer than 3 images.")
            continue

        random.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val = max(1, int(n * VAL_RATIO))
        # Ensure at least one test image and preserve all images.
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        split_items = {
            "train": images[:n_train],
            "validation": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:],
        }

        for split, paths in split_items.items():
            target_dir = PROCESSED_DIR / split / class_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for source in paths:
                shutil.copy2(source, target_dir / source.name)

        total += n
        print(
            f"{class_dir.name}: total={n}, "
            f"train={len(split_items['train'])}, "
            f"val={len(split_items['validation'])}, "
            f"test={len(split_items['test'])}"
        )

    print(f"\nPrepared {total} images in: {PROCESSED_DIR}")
    print("Note: this is a random image-level split, not a leaf-grouped split.")

if __name__ == "__main__":
    main()
