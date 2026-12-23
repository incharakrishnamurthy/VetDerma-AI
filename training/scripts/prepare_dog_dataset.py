import json
import shutil
import random
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

JSON_FILE = (
    PROJECT_ROOT
    / "training"
    / "raw_data"
    / "dog"
    / "paligemma_dataset.jsonl"
)

IMAGE_ROOT = (
    PROJECT_ROOT
    / "training"
    / "raw_data"
    / "dog"
    / "extracted"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "dog"
)


# ============================================================
# SETTINGS
# ============================================================

TEST_SIZE = 0.15
RANDOM_SEED = 42


# ============================================================
# READ JSONL
# ============================================================

print("Reading dog dataset...")

records = []

with open(JSON_FILE, "r", encoding="utf-8") as file:

    for line in file:

        if line.strip():

            records.append(
                json.loads(line)
            )


print("Total records:", len(records))


# ============================================================
# CHECK IMAGES
# ============================================================

valid_records = []

for record in records:

    image_path = IMAGE_ROOT / record["image"]

    if image_path.exists():

        valid_records.append(record)

    else:

        print("Missing image:", image_path)


print("Valid images:", len(valid_records))


# ============================================================
# GET ORIGINAL TRAIN / VALIDATION
# ============================================================

original_train = [
    record
    for record in valid_records
    if record["split"].lower() == "train"
]

original_validation = [
    record
    for record in valid_records
    if record["split"].lower() in ["valid", "validation"]
]


print("Original training:", len(original_train))
print("Original validation:", len(original_validation))


# ============================================================
# CREATE TEST SET
# ============================================================
# We split the original training data separately inside
# each disease class so every class is represented.
# ============================================================

random.seed(RANDOM_SEED)

records_by_class = {}

for record in original_train:

    disease = record["class"]

    if disease not in records_by_class:

        records_by_class[disease] = []

    records_by_class[disease].append(record)


train_records = []
test_records = []


for disease, class_records in records_by_class.items():

    random.shuffle(class_records)

    test_count = round(
        len(class_records) * TEST_SIZE
    )

    class_test = class_records[:test_count]

    class_train = class_records[test_count:]

    test_records.extend(class_test)

    train_records.extend(class_train)


# Shuffle final lists
random.shuffle(train_records)
random.shuffle(test_records)


print()
print("Final training:", len(train_records))
print("Final validation:", len(original_validation))
print("Final testing:", len(test_records))


# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

for split_name in [
    "train",
    "validation",
    "test"
]:

    folder = OUTPUT_ROOT / split_name

    folder.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# COPY IMAGES
# ============================================================

def copy_images(records, split_name):

    print()
    print("Creating:", split_name)

    count = 0

    for record in records:

        source = IMAGE_ROOT / record["image"]

        disease = record["class"]

        destination_folder = (
            OUTPUT_ROOT
            / split_name
            / disease
        )

        destination_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        destination = (
            destination_folder
            / source.name
        )

        shutil.copy2(
            source,
            destination
        )

        count += 1

    print("Copied:", count)


# ============================================================
# PREPARE DATASET
# ============================================================

copy_images(
    train_records,
    "train"
)

copy_images(
    original_validation,
    "validation"
)

copy_images(
    test_records,
    "test"
)


# ============================================================
# SHOW CLASS COUNTS
# ============================================================

print()
print("==============================")
print("DOG DATASET PREPARATION DONE")
print("==============================")


for split_name in [
    "train",
    "validation",
    "test"
]:

    print()
    print(split_name.upper())

    split_folder = (
        OUTPUT_ROOT / split_name
    )

    for disease_folder in sorted(
        split_folder.iterdir()
    ):

        if disease_folder.is_dir():

            image_count = len(
                list(
                    disease_folder.glob("*")
                )
            )

            print(
                disease_folder.name,
                ":",
                image_count
            )


print()
print("Dataset location:")
print(OUTPUT_ROOT)