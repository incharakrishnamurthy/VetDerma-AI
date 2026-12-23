from pathlib import Path
import shutil
import random

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    PROJECT_ROOT
    / "training"
    / "raw_data"
    / "cow"
    / "Cows datasets"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "cow"
)

CLASSES = [
    "foot-and-mouth",
    "healthy",
    "lumpy"
]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

print("================================")
print("PREPARING COW DATASET")
print("================================")

print()
print("Source:", SOURCE_DIR)
print("Output:", OUTPUT_DIR)

# Check source folder
if not SOURCE_DIR.exists():
    raise FileNotFoundError(
        f"Source folder not found: {SOURCE_DIR}"
    )

# Create output folders
for split in ["train", "validation", "test"]:
    for class_name in CLASSES:
        folder = OUTPUT_DIR / split / class_name
        folder.mkdir(
            parents=True,
            exist_ok=True
        )

print()
print("Collecting images...")

total_images = 0

for class_name in CLASSES:

    source_class_dir = SOURCE_DIR / class_name

    if not source_class_dir.exists():
        raise FileNotFoundError(
            f"Class folder not found: {source_class_dir}"
        )

    images = [
        file
        for file in source_class_dir.iterdir()
        if file.is_file()
        and file.suffix.lower()
        in [".jpg", ".jpeg", ".png", ".webp"]
    ]

    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_RATIO)
    validation_count = int(
        total * VALIDATION_RATIO
    )

    train_images = images[
        :train_count
    ]

    validation_images = images[
        train_count:
        train_count + validation_count
    ]

    test_images = images[
        train_count + validation_count:
    ]

    print()
    print(class_name)
    print("Total:", total)
    print("Train:", len(train_images))
    print("Validation:", len(validation_images))
    print("Test:", len(test_images))

    for image in train_images:
        shutil.copy2(
            image,
            OUTPUT_DIR
            / "train"
            / class_name
            / image.name
        )

    for image in validation_images:
        shutil.copy2(
            image,
            OUTPUT_DIR
            / "validation"
            / class_name
            / image.name
        )

    for image in test_images:
        shutil.copy2(
            image,
            OUTPUT_DIR
            / "test"
            / class_name
            / image.name
        )

    total_images += total

print()
print("================================")
print("DATASET PREPARATION COMPLETE")
print("================================")

print()
print("Total images:", total_images)

print()
print("Dataset location:")

print(OUTPUT_DIR)

print()
print("Created folders:")

print("train/")
print("validation/")
print("test/")