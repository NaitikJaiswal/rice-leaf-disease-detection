
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

DATASET_PATH = Path("Dataset")

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, folder in zip(axes, DATASET_PATH.iterdir()):

    if not folder.is_dir():
        continue

    images = [
        p for p in folder.iterdir()
        if p.suffix.lower() in extensions
    ]

    if not images:
        ax.set_title(f"{folder.name}: No images")
        ax.axis("off")
        continue

    image_path = images[0]

    with Image.open(image_path) as img:
        print("\nClass:", folder.name)
        print("Image:", image_path.name)
        print("Dimensions:", img.size)
        print("Image mode:", img.mode)

        ax.imshow(img.convert("RGB"))

    ax.set_title(folder.name)
    ax.axis("off")

plt.tight_layout()
plt.show()
