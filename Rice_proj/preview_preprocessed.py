
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Preprocessed_Dataset"

CLASSES = [
    "Healthy",
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut"
]

fig, axes = plt.subplots(
    1, 4,
    figsize=(16, 5)
)

for ax, class_name in zip(axes, CLASSES):

    folder = DATASET_DIR / class_name

    images = sorted(folder.glob("*.png"))

    if not images:
        ax.set_title(f"{class_name}\nNo images")
        ax.axis("off")
        continue

    image = cv2.imread(str(images[0]))
    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    ax.imshow(image)
    ax.set_title(class_name)
    ax.axis("off")

    print(
        class_name,
        "Image dimensions:",
        image.shape
    )

plt.tight_layout()
plt.show()
