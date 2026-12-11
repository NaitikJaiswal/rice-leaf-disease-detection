
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ----------------------------------
# 1. PROJECT PATHS
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "features.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ----------------------------------
# 2. LOAD DATASET
# ----------------------------------

df = pd.read_csv(DATA_FILE)

# Remove healthy images
disease_df = df[df["class"] != "Healthy"].copy()

print("\n===== DISEASE DATASET =====")
print(disease_df["class"].value_counts())

# ----------------------------------
# 3. SELECT FEATURES AND LABELS
# ----------------------------------

feature_columns = [
    col for col in df.columns
    if col not in [
        "class",
        "binary_label",
        "image_path"
    ]
]

X = disease_df[feature_columns]
y = disease_df["class"]

# ----------------------------------
# 4. TRAIN TEST SPLIT
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))

# ----------------------------------
# 5. CREATE SVM PIPELINE
# ----------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),

    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    ))
])

# ----------------------------------
# 6. TRAIN MODEL
# ----------------------------------

print("\nTraining multiclass SVM...")

model.fit(X_train, y_train)

print("Training completed!")

# ----------------------------------
# 7. PREDICTION
# ----------------------------------

y_pred = model.predict(X_test)

# ----------------------------------
# 8. EVALUATION
# ----------------------------------

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

print("\n===== MODEL EVALUATION =====")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ----------------------------------
# 9. CONFUSION MATRIX
# ----------------------------------

class_names = [
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut"
]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    cmap="Blues",
    xticks_rotation=30
)

plt.title("Multiclass SVM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "disease_confusion_matrix.png",
    dpi=300
)

plt.show()

# ----------------------------------
# 10. SAVE MODEL
# ----------------------------------

model_path = MODEL_DIR / "disease_svm_model.pkl"

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns
    },
    model_path
)

print("\nModel saved:", model_path)

print("\nMulticlass SVM completed!")
