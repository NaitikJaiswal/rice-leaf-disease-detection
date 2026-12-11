
from pathlib import Path
import sys
import joblib
import pandas as pd

from preprocessing import preprocess_image
from feature_extraction import extract_all_features

# ----------------------------------
# 1. PROJECT PATHS
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

BINARY_MODEL_PATH = (
    MODEL_DIR / "binary_svm_model.pkl"
)

DISEASE_MODEL_PATH = (
    MODEL_DIR / "disease_svm_model.pkl"
)

# ----------------------------------
# 2. LOAD TRAINED MODELS
# ----------------------------------

print("\nLoading trained models...")

binary_bundle = joblib.load(BINARY_MODEL_PATH)
disease_bundle = joblib.load(DISEASE_MODEL_PATH)

binary_model = binary_bundle["model"]
disease_model = disease_bundle["model"]

binary_features = binary_bundle["feature_columns"]
disease_features = disease_bundle["feature_columns"]

if binary_features != disease_features:
    raise ValueError("Model feature columns do not match!")

print("Both models loaded successfully!")

# ----------------------------------
# 3. PREDICTION FUNCTION
# ----------------------------------

def predict_leaf(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    print("\nProcessing image:", image_path.name)

    # Step 1: Preprocess image
    image = preprocess_image(image_path)

    if image is None:
        raise ValueError("Could not preprocess image")

    # Step 2: Extract numerical features
    features = extract_all_features(image)

    # Step 3: Arrange features in correct order
    X = pd.DataFrame(
        [features]
    ).reindex(columns=binary_features)

    if X.isnull().any().any():
        raise ValueError("Missing extracted features!")

    # ----------------------------------
    # MODEL 1: HEALTHY VS DISEASED
    # ----------------------------------

    binary_prediction = int(
        binary_model.predict(X)[0]
    )

    print("\n========== PREDICTION RESULT ==========")

    if binary_prediction == 0:

        print("Leaf condition: HEALTHY")
        print("No disease detected by the model.")

    else:

        print("Leaf condition: DISEASED")

        # ----------------------------------
        # MODEL 2: DISEASE CLASSIFICATION
        # ----------------------------------

        disease_prediction = disease_model.predict(
            X[disease_features]
        )[0]

        print("Predicted disease:", disease_prediction)

    print("======================================")

# ----------------------------------
# 4. MAIN PROGRAM
# ----------------------------------

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("\nUsage:")
        print(
            'python Rice_proj/predict.py "path/to/image.jpg"'
        )

        sys.exit(1)

    predict_leaf(sys.argv[1])
