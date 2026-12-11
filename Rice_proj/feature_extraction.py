
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)

# ------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Preprocessed_Dataset"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Healthy",
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut"
]

# ------------------------------------------------
# 2. BACKGROUND / LEAF MASK
# ------------------------------------------------

def create_leaf_mask(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    saturation = hsv[:, :, 1]

    # Otsu threshold separates colourful leaf
    # pixels from low-saturation background.
    otsu_value, _ = cv2.threshold(
        saturation,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    threshold = max(20, int(otsu_value))

    _, mask = cv2.threshold(
        saturation,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    # Fill small gaps
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find largest connected component
    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    if count > 1:

        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest,
            255,
            0
        ).astype(np.uint8)

    # Fallback if segmentation is unreliable
    ratio = np.count_nonzero(mask) / mask.size

    if ratio < 0.05 or ratio > 0.98:
        mask = np.ones(
            image.shape[:2],
            dtype=np.uint8
        ) * 255

    return mask > 0


# ------------------------------------------------
# 3. COLOUR FEATURES
# ------------------------------------------------

def extract_colour_features(image, mask):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    # Normalize colour channels
    hsv[:, :, 0] /= 179.0
    hsv[:, :, 1:] /= 255.0

    lab /= 255.0

    features = {}

    colour_spaces = {
        "HSV": hsv,
        "LAB": lab
    }

    for space_name, space in colour_spaces.items():

        for channel in range(3):

            pixels = space[:, :, channel][mask]

            features[
                f"{space_name}_mean_{channel + 1}"
            ] = float(np.mean(pixels))

            features[
                f"{space_name}_std_{channel + 1}"
            ] = float(np.std(pixels))

    return features


# ------------------------------------------------
# 4. GLCM TEXTURE FEATURES
# ------------------------------------------------

def extract_glcm_features(image, mask):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Find leaf bounding region
    ys, xs = np.where(mask)

    if len(xs) == 0:
        raise ValueError("No leaf pixels found")

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    gray_crop = gray[y1:y2, x1:x2].copy()
    mask_crop = mask[y1:y2, x1:x2]

    # Fill outside-leaf pixels with median
    # leaf intensity to reduce background influence.
    median_value = np.median(gray_crop[mask_crop])

    gray_crop[~mask_crop] = median_value

    # Convert 256 gray levels into 32 levels
    quantized = (
        gray_crop.astype(np.uint16) * 32 // 256
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=32,
        symmetric=True,
        normed=True
    )

    features = {}

    properties = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation"
    ]

    for prop in properties:

        value = graycoprops(glcm, prop)

        features[f"GLCM_{prop}"] = float(
            np.mean(value)
        )

    return features


# ------------------------------------------------
# 5. LBP TEXTURE FEATURES
# ------------------------------------------------

def extract_lbp_features(image, mask):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    points = 8
    radius = 1

    lbp = local_binary_pattern(
        gray,
        points,
        radius,
        method="uniform"
    )

    # Calculate histogram only on leaf pixels
    leaf_values = lbp[mask]

    histogram, _ = np.histogram(
        leaf_values,
        bins=np.arange(0, points + 3)
    )

    histogram = histogram.astype(np.float64)

    histogram /= histogram.sum() + 1e-10

    features = {}

    for index, value in enumerate(histogram):

        features[f"LBP_{index}"] = float(value)

    return features


# ------------------------------------------------
# 6. COMBINE ALL FEATURES
# ------------------------------------------------

def extract_all_features(image):

    mask = create_leaf_mask(image)

    features = {}

    features.update(
        extract_colour_features(image, mask)
    )

    features.update(
        extract_glcm_features(image, mask)
    )

    features.update(
        extract_lbp_features(image, mask)
    )

    return features


# ------------------------------------------------
# 7. PROCESS DATASET
# ------------------------------------------------

def main():

    records = []

    total = 0
    failed = 0

    print("\n===== FEATURE EXTRACTION STARTED =====\n")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    for class_name in CLASSES:

        class_folder = DATASET_DIR / class_name

        if not class_folder.exists():
            print("Missing class:", class_name)
            continue

        images = sorted([
            p for p in class_folder.rglob("*")
            if p.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp"
            }
        ])

        class_count = 0

        for image_path in images:

            try:

                image_bgr = cv2.imread(
                    str(image_path)
                )

                if image_bgr is None:
                    raise ValueError("Image cannot be read")

                image = cv2.cvtColor(
                    image_bgr,
                    cv2.COLOR_BGR2RGB
                )

                features = extract_all_features(image)

                # Original four-class label
                features["class"] = class_name

                # Binary label:
                # 0 = Healthy
                # 1 = Diseased
                features["binary_label"] = (
                    0 if class_name == "Healthy" else 1
                )

                features["image_path"] = str(
                    image_path.relative_to(BASE_DIR)
                )

                records.append(features)

                class_count += 1
                total += 1

            except Exception as error:

                failed += 1

                print(
                    "Failed:",
                    image_path.name,
                    "|",
                    error
                )

        print(f"Class: {class_name}")
        print(f"Features extracted: {class_count}")
        print("-" * 40)

    if not records:
        raise RuntimeError(
            "No features extracted. Check your dataset."
        )

    dataframe = pd.DataFrame(records)

    output_file = OUTPUT_DIR / "features.csv"

    dataframe.to_csv(
        output_file,
        index=False
    )

    feature_columns = [
        col for col in dataframe.columns
        if col not in [
            "class",
            "binary_label",
            "image_path"
        ]
    ]

    print("\n===== FINAL RESULTS =====")

    print("Total successful images:", total)
    print("Total failed images:", failed)
    print("Number of numerical features:", len(feature_columns))
    print("CSV saved:", output_file)

    print("\nClass distribution:")
    print(dataframe["class"].value_counts())

    print("\nFeature dataset shape:")
    print(dataframe.shape)

    print("\nFeature extraction completed!")


if __name__ == "__main__":
    main()
