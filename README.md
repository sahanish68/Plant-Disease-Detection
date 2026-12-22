# Plant Disease Detection — CNN From Scratch

A complete learning project scaffold for multi-class plant-leaf disease classification using a custom CNN built with TensorFlow/Keras. It includes data preparation, training, evaluation, prediction, a FastAPI backend, and a React frontend.

> **Important:** This ZIP contains source code and setup instructions, not the PlantVillage dataset or a trained model. You must download the dataset, prepare it, and train the model before the prediction API can work. This is an educational project, not an agricultural diagnostic tool.

## 1. Project structure

```text
plant-disease-detection/
├── data/
│   ├── raw/                 # Put the downloaded class folders here
│   └── processed/           # Created by prepare_data.py
├── models/                  # Trained model and class names are saved here
├── notebooks/
├── src/
│   ├── config.py
│   ├── prepare_data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── backend/
│   └── main.py
├── frontend/
│   ├── package.json
│   ├── index.html
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       └── style.css
├── requirements.txt
└── .gitignore
```

## 2. Dataset

Recommended dataset: PlantVillage.

- Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- TensorFlow Datasets: https://www.tensorflow.org/datasets/catalog/plant_village
- Original repository: https://github.com/spMohanty/PlantVillage-Dataset

Download and extract the dataset so that `data/raw/PlantVillage/` contains one folder per class. For example:

```text
data/raw/PlantVillage/
├── Apple___Apple_scab/
├── Apple___Black_rot/
├── Apple___healthy/
├── Tomato___Early_blight/
└── ...
```

The script supports a single root folder containing class subfolders. If your download has an extra wrapper folder, point `RAW_DIR` in `src/config.py` to the folder that directly contains the class folders.

## 3. Environment setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU training, install the TensorFlow version and CUDA dependencies compatible with your operating system and GPU. Google Colab is an easy alternative.

## 4. Run the ML pipeline

Run commands from the project root.

### Phase 1 — Prepare train/validation/test folders

```bash
python -m src.prepare_data
```

Default split: 70% train, 15% validation, 15% test, stratified within each class.

**Evaluation caution:** A random image-level split can put visually related images in different splits. For a stronger estimate of real-world generalization, use a leaf-grouped or official dataset split when available, and test on separate field photographs.

### Phase 2 — Train the custom CNN

```bash
python -m src.train
```

The model is built from scratch (no pretrained weights). The training script saves:
- `models/best_model.keras`
- `models/class_names.json`
- `models/training_history.json`

Default input size: 128 × 128 RGB.

### Phase 3 — Evaluate the held-out test set

```bash
python -m src.evaluate
```

The script reports accuracy, macro precision, macro recall, macro F1, a classification report, and a confusion matrix saved to `reports/confusion_matrix.png`.

### Phase 4 — Predict one image

```bash
python -m src.predict path/to/leaf_image.jpg
```

## 5. Run the web application

First, train the model so that `models/best_model.keras` and `models/class_names.json` exist.

### Start backend

From the project root:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: http://127.0.0.1:8000/docs

### Start frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (usually http://localhost:5173).

The frontend uploads an image to the FastAPI endpoint and displays the top prediction and confidence.

## 6. Experiments to document

Do not report a score until you have trained and evaluated the model. Compare experiments such as:
- 32/64/128 filters vs a smaller architecture
- learning rates such as 1e-3 and 3e-4
- batch sizes 16 and 32
- augmentation strength
- dropout 0.3 vs 0.5

Track test accuracy, macro F1, training time, and overfitting. Do not tune repeatedly against the test set; use validation data for model selection.

## 7. Responsible use

PlantVillage images are mostly collected under controlled conditions. Accuracy on this dataset does not guarantee performance on real farm images. Predictions can be wrong due to lighting, background, cultivar, disease stage, or image quality. Use verified agricultural references for disease information and consult an agricultural expert before taking action. Do not use the output as a definitive diagnosis or treatment prescription.

## 8. Next improvements

- Use a leaf-grouped split and an external field-image test set.
- Add Grad-CAM visualizations to inspect model attention.
- Add model versioning and inference logging.
- Add image quality checks and an "uncertain / cannot classify" threshold.
- Add authenticated prediction history only if you need user accounts.
