
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATASET_PATH = Path("Dataset")

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# Create a figure for all three classes
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

for row, folder in enumerate(
    sorted(DATASET_PATH.iterdir())
):

    if not folder.is_dir():
        continue

    images = sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in extensions
    ])

    if not images:
        continue

    image_path = images[0]

    # Read original image
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    # Convert BGR to RGB
    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    # Convert RGB to HSV
    hsv = cv2.cvtColor(
        image, cv2.COLOR_RGB2HSV
    )

    # Extract saturation channel
    saturation = hsv[:, :, 1]

    # Automatically calculate threshold
    threshold_value, mask = cv2.threshold(
        saturation,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Ignore very small saturation variations
    threshold_value = max(20, threshold_value)

    _, mask = cv2.threshold(
        saturation,
        threshold_value,
        255,
        cv2.THRESH_BINARY
    )

    # Remove small noise and fill small gaps
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Keep the largest connected component
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(mask)
    )

    if count > 1:
        largest = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest, 255, 0
        ).astype(np.uint8)

    # Extract leaf using mask
    extracted = cv2.bitwise_and(
        image,
        image,
        mask=mask
    )

    # Display results
    axes[row, 0].imshow(image)
    axes[row, 0].set_title(
        folder.name + " - Original"
    )

    axes[row, 1].imshow(mask, cmap="gray")
    axes[row, 1].set_title("Binary Mask")

    axes[row, 2].imshow(extracted)
    axes[row, 2].set_title("Extracted Leaf")

    for ax in axes[row]:
        ax.axis("off")

    print("\nClass:", folder.name)
    print("Image:", image_path.name)
    print("Original dimensions:", image.shape[:2])
    print("Otsu threshold:", threshold_value)

plt.tight_layout()
plt.show()
