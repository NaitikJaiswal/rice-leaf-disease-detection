
from pathlib import Path
from PIL import Image
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "Dataset"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Expected classes
CLASSES = [
    "Healthy",
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

records = []

print("\n========== DATASET INSPECTION ==========\n")

total_valid = 0
total_invalid = 0

for class_name in CLASSES:

    folder = DATASET_DIR / class_name

    if not folder.exists():
        print(f"ERROR: Missing folder: {class_name}")
        continue

    images = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    valid = 0
    invalid = 0
    dimensions = set()

    for image_path in images:

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode

            valid += 1
            dimensions.add((width, height))

            records.append({
                "image": image_path.name,
                "path": str(image_path.relative_to(BASE_DIR)),
                "class": class_name,
                "width": width,
                "height": height,
                "mode": mode
            })

        except Exception as error:
            invalid += 1
            print("Invalid image:", image_path.name, error)

    total_valid += valid
    total_invalid += invalid

    print(f"Class: {class_name}")
    print(f"Valid images: {valid}")
    print(f"Invalid images: {invalid}")
    print(f"Different image sizes: {len(dimensions)}")
    print("-" * 40)

# Save report
df = pd.DataFrame(records)

report_path = OUTPUT_DIR / "dataset_report.csv"
df.to_csv(report_path, index=False)

print("\n========== FINAL REPORT ==========")
print("Total valid images:", total_valid)
print("Total invalid images:", total_invalid)

if not df.empty:
    print("\nClass distribution:")
    print(df["class"].value_counts())

print("\nReport saved at:", report_path)
print("\nDataset inspection completed!")
