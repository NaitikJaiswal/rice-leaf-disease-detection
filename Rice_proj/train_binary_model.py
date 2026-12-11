
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "features.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# -----------------------------------------
# 2. LOAD FEATURE DATASET
# -----------------------------------------

df = pd.read_csv(DATA_FILE)

print("\n===== DATASET LOADED =====")
print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["class"].value_counts())

# -----------------------------------------
# 3. SELECT INPUT AND OUTPUT
# -----------------------------------------

# X = numerical input features
# y = binary output label

feature_columns = [
    col for col in df.columns
    if col not in [
        "class",
        "binary_label",
        "image_path"
    ]
]

X = df[feature_columns]
y = df["binary_label"]

# Check missing values
if X.isnull().any().any():
    raise ValueError("Missing values found in features!")

if not X.select_dtypes(include="number").shape[1] == len(feature_columns):
    raise ValueError("Non-numeric feature columns found!")

print("\nNumber of input features:", len(feature_columns))
print("Healthy images:", (y == 0).sum())
print("Diseased images:", (y == 1).sum())

# -----------------------------------------
# 4. SPLIT DATASET
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n===== DATA SPLIT =====")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))

# -----------------------------------------
# 5. BUILD SVM PIPELINE
# -----------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),

    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    ))
])

# -----------------------------------------
# 6. TRAIN MODEL
# -----------------------------------------

print("\nTraining SVM model...")

model.fit(X_train, y_train)

print("Training completed!")

# -----------------------------------------
# 7. MAKE PREDICTIONS
# -----------------------------------------

y_pred = model.predict(X_test)

# -----------------------------------------
# 8. EVALUATE MODEL
# -----------------------------------------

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
        labels=[0, 1],
        target_names=["Healthy", "Diseased"],
        zero_division=0
    )
)

# -----------------------------------------
# 9. CONFUSION MATRIX
# -----------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Diseased"]
)

display.plot(cmap="Blues")

plt.title("Binary SVM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "binary_confusion_matrix.png",
    dpi=300
)

plt.show()

# -----------------------------------------
# 10. SAVE TRAINED MODEL
# -----------------------------------------

model_path = MODEL_DIR / "binary_svm_model.pkl"

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns
    },
    model_path
)

print("\n===== MODEL SAVED =====")
print("Model location:", model_path)

print("\nBinary SVM training completed!")
