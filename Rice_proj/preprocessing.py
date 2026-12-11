
from pathlib import Path
import cv2
import numpy as np

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Dataset"
OUTPUT_DIR = BASE_DIR / "Preprocessed_Dataset"

# Common image dimensions
IMAGE_SIZE = 256

# Dataset classes
CLASSES = [
    "Healthy",
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut"
]

# Supported image formats
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

OUTPUT_DIR.mkdir(exist_ok=True)

def preprocess_image(image_path):
    """
    Load an image, resize it while preserving
    its aspect ratio, and add white padding.
    """

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # OpenCV loads images in BGR format.
    # Convert to RGB for consistent processing.
    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    height, width = image.shape[:2]

    # Calculate resize ratio
    scale = min(
        IMAGE_SIZE / width,
        IMAGE_SIZE / height
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    # Resize without distorting proportions
    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create a white square canvas
    canvas = np.full(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        255,
        dtype=np.uint8
    )

    # Calculate centre position
    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    # Place resized image on canvas
    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def main():

    total_processed = 0
    total_failed = 0

    print("\n===== IMAGE PREPROCESSING =====\n")

    for class_name in CLASSES:

        input_folder = DATASET_DIR / class_name
        output_folder = OUTPUT_DIR / class_name

        if not input_folder.exists():
            print("Missing folder:", class_name)
            continue

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        images = [
            p for p in input_folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        ]

        processed = 0
        failed = 0

        for index, image_path in enumerate(images):

            result = preprocess_image(image_path)

            if result is None:
                failed += 1
                continue

            # Give each output a unique name
            output_name = f"{index:06d}.png"
            output_path = output_folder / output_name

            # Convert RGB back to BGR for OpenCV
            save_image = cv2.cvtColor(
                result,
                cv2.COLOR_RGB2BGR
            )

            success = cv2.imwrite(
                str(output_path),
                save_image
            )

            if success:
                processed += 1
            else:
                failed += 1

        total_processed += processed
        total_failed += failed

        print(f"Class: {class_name}")
        print(f"Processed: {processed}")
        print(f"Failed: {failed}")
        print("-" * 35)

    print("\n===== FINAL RESULTS =====")
    print("Total processed:", total_processed)
    print("Total failed:", total_failed)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
