import tensorflow as tf
from pathlib import Path
import numpy as np


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_DIR = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "cow"
    / "test"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "training"
    / "models"
    / "cow_model.keras"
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


# ==========================================
# SETTINGS
# ==========================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

CLASS_NAMES = [
    "foot-and-mouth",
    "healthy",
    "lumpy"
]

NUM_CLASSES = len(CLASS_NAMES)


# ==========================================
# DATA GENERATOR
# ==========================================

test_datagen = (
    tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=
        tf.keras.applications.mobilenet_v2.preprocess_input
    )
)

test_generator = (
    test_datagen.flow_from_directory(
        TEST_DIR,

        target_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        classes=CLASS_NAMES,

        class_mode="categorical",

        shuffle=False
    )
)


# ==========================================
# TEST INFORMATION
# ==========================================

print()
print("================================")
print("COW MODEL TESTING")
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


# ==========================================
# LOAD MODEL
# ==========================================

print()
print("Loading trained cow model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ==========================================
# MODEL TEST
# ==========================================

print()
print("================================")
print("STARTING COW MODEL TEST")
print("================================")

test_loss, test_accuracy = model.evaluate(
    test_generator,
    verbose=1
)


# ==========================================
# TEST RESULTS
# ==========================================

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


# ==========================================
# PREDICTIONS
# ==========================================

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


# ==========================================
# PREDICTION SUMMARY
# ==========================================

correct_predictions = np.sum(
    predicted_classes == true_classes
)

incorrect_predictions = np.sum(
    predicted_classes != true_classes
)

total_images = len(true_classes)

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
    total_images
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

confusion_matrix = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=int
)

for true_class, predicted_class in zip(
    true_classes,
    predicted_classes
):
    confusion_matrix[
        true_class,
        predicted_class
    ] += 1


print()
print("================================")
print("CONFUSION MATRIX")
print("================================")

print()
print("Rows = True Classes")
print("Columns = Predicted Classes")

print()

header = "          "

for index in range(NUM_CLASSES):
    header += f"{index:>10}"

print(header)

for index, row in enumerate(confusion_matrix):

    row_text = f"{index:>5}     "

    for value in row:
        row_text += f"{value:>10}"

    print(row_text)


# ==========================================
# PER-CLASS METRICS
# ==========================================

precision_values = []
recall_values = []
f1_values = []
support_values = []

for class_index in range(NUM_CLASSES):

    true_positive = confusion_matrix[
        class_index,
        class_index
    ]

    false_positive = (
        np.sum(confusion_matrix[:, class_index])
        - true_positive
    )

    false_negative = (
        np.sum(confusion_matrix[class_index, :])
        - true_positive
    )

    support = np.sum(
        confusion_matrix[class_index, :]
    )

    if (
        true_positive + false_positive
        > 0
    ):
        precision = (
            true_positive
            /
            (true_positive + false_positive)
        )
    else:
        precision = 0.0

    if (
        true_positive + false_negative
        > 0
    ):
        recall = (
            true_positive
            /
            (true_positive + false_negative)
        )
    else:
        recall = 0.0

    if (
        precision + recall
        > 0
    ):
        f1_score = (
            2
            *
            precision
            *
            recall
            /
            (precision + recall)
        )
    else:
        f1_score = 0.0

    precision_values.append(precision)
    recall_values.append(recall)
    f1_values.append(f1_score)
    support_values.append(support)


# ==========================================
# MACRO AVERAGE
# ==========================================

macro_precision = np.mean(
    precision_values
)

macro_recall = np.mean(
    recall_values
)

macro_f1 = np.mean(
    f1_values
)


# ==========================================
# WEIGHTED AVERAGE
# ==========================================

total_support = np.sum(
    support_values
)

weighted_precision = (
    np.sum(
        np.array(precision_values)
        *
        np.array(support_values)
    )
    /
    total_support
)

weighted_recall = (
    np.sum(
        np.array(recall_values)
        *
        np.array(support_values)
    )
    /
    total_support
)

weighted_f1 = (
    np.sum(
        np.array(f1_values)
        *
        np.array(support_values)
    )
    /
    total_support
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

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
    f"{'Support':>10}"
)

print("-" * 73)

for index, class_name in enumerate(CLASS_NAMES):

    print(
        f"{class_name:<25}"
        f"{precision_values[index]:>12.4f}"
        f"{recall_values[index]:>12.4f}"
        f"{f1_values[index]:>12.4f}"
        f"{support_values[index]:>10}"
    )

print("-" * 73)

print(
    f"{'Macro Average':<25}"
    f"{macro_precision:>12.4f}"
    f"{macro_recall:>12.4f}"
    f"{macro_f1:>12.4f}"
    f"{total_support:>10}"
)

print(
    f"{'Weighted Average':<25}"
    f"{weighted_precision:>12.4f}"
    f"{weighted_recall:>12.4f}"
    f"{weighted_f1:>12.4f}"
    f"{total_support:>10}"
)


# ==========================================
# SAVE CLASSIFICATION REPORT
# ==========================================

report_path = (
    RESULTS_DIR
    / "cow_classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "COW SKIN DISEASE CLASSIFICATION REPORT\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Test images: {total_images}\n"
    )

    file.write(
        f"Test accuracy: {test_accuracy:.4f}\n"
    )

    file.write(
        f"Test accuracy percentage: "
        f"{test_accuracy * 100:.2f}%\n\n"
    )

    file.write(
        f"{'Class':<25}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>10}\n"
    )

    file.write("-" * 73 + "\n")

    for index, class_name in enumerate(CLASS_NAMES):

        file.write(
            f"{class_name:<25}"
            f"{precision_values[index]:>12.4f}"
            f"{recall_values[index]:>12.4f}"
            f"{f1_values[index]:>12.4f}"
            f"{support_values[index]:>10}\n"
        )

    file.write("-" * 73 + "\n")

    file.write(
        f"{'Macro Average':<25}"
        f"{macro_precision:>12.4f}"
        f"{macro_recall:>12.4f}"
        f"{macro_f1:>12.4f}"
        f"{total_support:>10}\n"
    )

    file.write(
        f"{'Weighted Average':<25}"
        f"{weighted_precision:>12.4f}"
        f"{weighted_recall:>12.4f}"
        f"{weighted_f1:>12.4f}"
        f"{total_support:>10}\n"
    )


# ==========================================
# SAVE CONFUSION MATRIX
# ==========================================

confusion_matrix_path = (
    RESULTS_DIR
    / "cow_confusion_matrix.csv"
)

np.savetxt(
    confusion_matrix_path,
    confusion_matrix,
    delimiter=",",
    fmt="%d"
)


# ==========================================
# SAVE CLASS NAMES
# ==========================================

class_names_path = (
    RESULTS_DIR
    / "cow_class_names.txt"
)

with open(
    class_names_path,
    "w",
    encoding="utf-8"
) as file:

    for index, class_name in enumerate(CLASS_NAMES):

        file.write(
            f"{index} = {class_name}\n"
        )


# ==========================================
# FINAL OUTPUT
# ==========================================

print()
print("Classification report saved to:")
print(report_path)

print()
print("Confusion matrix saved to:")
print(confusion_matrix_path)

print()
print("Class names saved to:")
print(class_names_path)

print()
print("================================")
print("COW MODEL EVALUATION COMPLETE")
print("================================")

print()
print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    "Correct Predictions:",
    correct_predictions
)

print(
    "Incorrect Predictions:",
    incorrect_predictions
)

print()
print("Results saved in:")
print(RESULTS_DIR)