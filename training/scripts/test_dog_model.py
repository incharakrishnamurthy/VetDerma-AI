import tensorflow as tf
from pathlib import Path
import numpy as np


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_DIR = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "dog"
    / "test"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "training"
    / "models"
    / "dog_model.keras"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "training"
    / "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. SETTINGS
# ============================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

CLASS_NAMES = [
    "demodicosis",
    "Dermatitis",
    "Fungal_infections",
    "Healthy",
    "Hypersensitivity",
    "ringworm"
]


# ============================================================
# 3. LOAD TEST DATA
# ============================================================

test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(

    preprocessing_function=
    tf.keras.applications.mobilenet_v2.preprocess_input
)


test_generator = test_datagen.flow_from_directory(

    TEST_DIR,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    classes=CLASS_NAMES,

    class_mode="categorical",

    shuffle=False
)


# ============================================================
# 4. PRINT TEST DATA INFORMATION
# ============================================================

print()
print("================================")
print("DOG MODEL TESTING")
print("================================")

print(
    "Test images:",
    test_generator.samples
)

print()

print("Class order:")

for index, class_name in enumerate(CLASS_NAMES):

    print(
        index,
        "=",
        class_name
    )


# ============================================================
# 5. LOAD TRAINED MODEL
# ============================================================

print()
print("Loading trained dog model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ============================================================
# 6. TEST MODEL
# ============================================================

print()
print("================================")
print("STARTING DOG MODEL TEST")
print("================================")

test_loss, test_accuracy = model.evaluate(

    test_generator,

    verbose=1
)


# ============================================================
# 7. PRINT TEST RESULTS
# ============================================================

print()
print("================================")
print("TEST RESULTS")
print("================================")

print(
    "Test Loss:",
    test_loss
)

print(
    "Test Accuracy:",
    test_accuracy
)

print(
    "Test Accuracy Percentage:",
    round(test_accuracy * 100, 2),
    "%"
)


# ============================================================
# 8. GENERATE PREDICTIONS
# ============================================================

print()
print("Generating predictions...")

predictions = model.predict(
    test_generator,
    verbose=1
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)

true_classes = test_generator.classes


# ============================================================
# 9. CORRECT / INCORRECT PREDICTIONS
# ============================================================

correct_predictions = np.sum(
    predicted_classes == true_classes
)

incorrect_predictions = np.sum(
    predicted_classes != true_classes
)


print()
print("================================")
print("PREDICTION SUMMARY")
print("================================")

print(
    "Correct predictions:",
    correct_predictions
)

print(
    "Incorrect predictions:",
    incorrect_predictions
)

print(
    "Total test images:",
    len(true_classes)
)


# ============================================================
# 10. CREATE CONFUSION MATRIX
# ============================================================

print()
print("================================")
print("CONFUSION MATRIX")
print("================================")

num_classes = len(CLASS_NAMES)

cm = np.zeros(
    (num_classes, num_classes),
    dtype=int
)


for true_label, predicted_label in zip(
    true_classes,
    predicted_classes
):

    cm[
        true_label,
        predicted_label
    ] += 1


print()

print(
    "Rows = True Classes"
)

print(
    "Columns = Predicted Classes"
)

print()

# Print column numbers
print(
    "      ",
    end=""
)

for i in range(num_classes):

    print(
        f"{i:8}",
        end=""
    )

print()

for i in range(num_classes):

    print(
        f"{i:5} ",
        end=""
    )

    for j in range(num_classes):

        print(
            f"{cm[i, j]:8}",
            end=""
        )

    print()


# ============================================================
# 11. CALCULATE PRECISION, RECALL AND F1-SCORE
# ============================================================

print()
print("================================")
print("CLASSIFICATION REPORT")
print("================================")

print()

print(
    f"{'Class':<25}"
    f"{'Precision':>12}"
    f"{'Recall':>12}"
    f"{'F1-score':>12}"
    f"{'Support':>12}"
)

print("-" * 77)


all_precision = []

all_recall = []

all_f1 = []

all_support = []


for i, class_name in enumerate(
    CLASS_NAMES
):

    # True Positive
    true_positive = cm[i, i]

    # False Positive
    false_positive = (
        np.sum(cm[:, i])
        - true_positive
    )

    # False Negative
    false_negative = (
        np.sum(cm[i, :])
        - true_positive
    )

    # Number of actual samples
    support = np.sum(cm[i, :])


    # Precision
    if (
        true_positive
        + false_positive
    ) > 0:

        precision = (
            true_positive
            /
            (
                true_positive
                + false_positive
            )
        )

    else:

        precision = 0.0


    # Recall
    if (
        true_positive
        + false_negative
    ) > 0:

        recall = (
            true_positive
            /
            (
                true_positive
                + false_negative
            )
        )

    else:

        recall = 0.0


    # F1 Score
    if (
        precision
        + recall
    ) > 0:

        f1 = (
            2
            * precision
            * recall
            /
            (
                precision
                + recall
            )
        )

    else:

        f1 = 0.0


    all_precision.append(
        precision
    )

    all_recall.append(
        recall
    )

    all_f1.append(
        f1
    )

    all_support.append(
        support
    )


    print(
        f"{class_name:<25}"
        f"{precision:>12.4f}"
        f"{recall:>12.4f}"
        f"{f1:>12.4f}"
        f"{support:>12}"
    )


# ============================================================
# 12. MACRO AVERAGE
# ============================================================

macro_precision = np.mean(
    all_precision
)

macro_recall = np.mean(
    all_recall
)

macro_f1 = np.mean(
    all_f1
)


print("-" * 77)

print(
    f"{'Macro Average':<25}"
    f"{macro_precision:>12.4f}"
    f"{macro_recall:>12.4f}"
    f"{macro_f1:>12.4f}"
    f"{len(true_classes):>12}"
)


# ============================================================
# 13. WEIGHTED AVERAGE
# ============================================================

total_support = np.sum(
    all_support
)

weighted_precision = (
    np.sum(
        np.array(all_precision)
        * np.array(all_support)
    )
    /
    total_support
)

weighted_recall = (
    np.sum(
        np.array(all_recall)
        * np.array(all_support)
    )
    /
    total_support
)

weighted_f1 = (
    np.sum(
        np.array(all_f1)
        * np.array(all_support)
    )
    /
    total_support
)


print(
    f"{'Weighted Average':<25}"
    f"{weighted_precision:>12.4f}"
    f"{weighted_recall:>12.4f}"
    f"{weighted_f1:>12.4f}"
    f"{total_support:>12}"
)


# ============================================================
# 14. SAVE CLASSIFICATION REPORT
# ============================================================

report_path = (
    RESULTS_DIR
    / "dog_classification_report.txt"
)


with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "DOG SKIN DISEASE CLASSIFICATION REPORT\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Test images: "
        f"{len(true_classes)}\n"
    )

    file.write(
        f"Correct predictions: "
        f"{correct_predictions}\n"
    )

    file.write(
        f"Incorrect predictions: "
        f"{incorrect_predictions}\n"
    )

    file.write(
        f"Test accuracy: "
        f"{test_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Test loss: "
        f"{test_loss:.4f}\n\n"
    )


    file.write(
        f"{'Class':<25}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>12}\n"
    )

    file.write(
        "-" * 77
        + "\n"
    )


    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        file.write(
            f"{class_name:<25}"
            f"{all_precision[i]:>12.4f}"
            f"{all_recall[i]:>12.4f}"
            f"{all_f1[i]:>12.4f}"
            f"{all_support[i]:>12}\n"
        )


    file.write(
        "\n"
    )

    file.write(
        f"{'Macro Average':<25}"
        f"{macro_precision:>12.4f}"
        f"{macro_recall:>12.4f}"
        f"{macro_f1:>12.4f}"
        f"{total_support:>12}\n"
    )


    file.write(
        f"{'Weighted Average':<25}"
        f"{weighted_precision:>12.4f}"
        f"{weighted_recall:>12.4f}"
        f"{weighted_f1:>12.4f}"
        f"{total_support:>12}\n"
    )


    file.write(
        "\n\n"
    )

    file.write(
        "CONFUSION MATRIX\n"
    )

    file.write(
        "================\n"
    )

    file.write(
        "Rows = True Classes\n"
    )

    file.write(
        "Columns = Predicted Classes\n\n"
    )


    # Column headers
    file.write(
        "      "
    )

    for i in range(num_classes):

        file.write(
            f"{i:8}"
        )

    file.write(
        "\n"
    )


    for i in range(num_classes):

        file.write(
            f"{i:5} "
        )

        for j in range(num_classes):

            file.write(
                f"{cm[i, j]:8}"
            )

        file.write(
            "\n"
        )


print()
print(
    "Classification report saved to:"
)

print(
    report_path
)


# ============================================================
# 15. SAVE CONFUSION MATRIX AS CSV
# ============================================================

matrix_path = (
    RESULTS_DIR
    / "dog_confusion_matrix.csv"
)


np.savetxt(
    matrix_path,
    cm,
    delimiter=",",
    fmt="%d"
)


print()
print(
    "Confusion matrix saved to:"
)

print(
    matrix_path
)


# ============================================================
# 16. SAVE CLASS NAMES
# ============================================================

class_names_path = (
    RESULTS_DIR
    / "dog_class_names.txt"
)


with open(
    class_names_path,
    "w",
    encoding="utf-8"
) as file:

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        file.write(
            f"{index} = {class_name}\n"
        )


print()
print(
    "Class names saved to:"
)

print(
    class_names_path
)


# ============================================================
# 17. FINAL RESULT
# ============================================================

print()
print("================================")
print("DOG MODEL EVALUATION COMPLETE")
print("================================")

print()

print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Correct Predictions: "
    f"{correct_predictions}"
)

print(
    f"Incorrect Predictions: "
    f"{incorrect_predictions}"
)

print()

print(
    "Results saved in:"
)

print(
    RESULTS_DIR
)