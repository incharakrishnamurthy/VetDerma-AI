import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "cow"
    / "train"
)

VALIDATION_DIR = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "cow"
    / "validation"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "training"
    / "models"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "training"
    / "results"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    MODEL_DIR
    / "cow_model.keras"
)

# ==========================================
# SETTINGS
# ==========================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 20

CLASS_NAMES = [
    "foot-and-mouth",
    "healthy",
    "lumpy"
]

# ==========================================
# DATA GENERATORS
# ==========================================

train_datagen = (
    tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=
        tf.keras.applications.mobilenet_v2.preprocess_input,

        rotation_range=20,

        zoom_range=0.15,

        width_shift_range=0.10,

        height_shift_range=0.10,

        shear_range=0.10,

        horizontal_flip=True
    )
)

validation_datagen = (
    tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=
        tf.keras.applications.mobilenet_v2.preprocess_input
    )
)

train_generator = (
    train_datagen.flow_from_directory(
        TRAIN_DIR,

        target_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        classes=CLASS_NAMES,

        class_mode="categorical",

        shuffle=True
    )
)

validation_generator = (
    validation_datagen.flow_from_directory(
        VALIDATION_DIR,

        target_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        classes=CLASS_NAMES,

        class_mode="categorical",

        shuffle=False
    )
)

# ==========================================
# DATASET INFORMATION
# ==========================================

print()
print("================================")
print("COW DATASET")
print("================================")

print()
print("Training images:")
print(train_generator.samples)

print()
print("Validation images:")
print(validation_generator.samples)

print()
print("Class order:")

for index, class_name in enumerate(CLASS_NAMES):
    print(
        index,
        "=",
        class_name
    )

# ==========================================
# MOBILE NET V2
# ==========================================

print()
print("================================")
print("LOADING MOBILENETV2")
print("================================")

base_model = (
    tf.keras.applications.MobileNetV2(
        weights="imagenet",

        include_top=False,

        input_shape=(
            224,
            224,
            3
        )
    )
)

# Freeze the base model first
base_model.trainable = False

# ==========================================
# CLASSIFICATION HEAD
# ==========================================

x = base_model.output

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(
    0.4
)(x)

output = tf.keras.layers.Dense(
    len(CLASS_NAMES),
    activation="softmax"
)(x)

model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=output
)

# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)

print()
print("Model created successfully.")

# ==========================================
# CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,

        monitor="val_accuracy",

        save_best_only=True,

        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",

        patience=5,

        restore_best_weights=True,

        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",

        factor=0.2,

        patience=3,

        verbose=1
    )
]

# ==========================================
# TRAINING
# ==========================================

print()
print("================================")
print("STARTING COW MODEL TRAINING")
print("================================")

history = model.fit(
    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=callbacks
)

# ==========================================
# RESULTS
# ==========================================

best_validation_accuracy = max(
    history.history["val_accuracy"]
)

final_training_accuracy = (
    history.history["accuracy"][-1]
)

final_validation_accuracy = (
    history.history["val_accuracy"][-1]
)

print()
print("================================")
print("COW TRAINING RESULTS")
print("================================")

print()
print(
    "Final Training Accuracy:",
    final_training_accuracy
)

print(
    "Final Validation Accuracy:",
    final_validation_accuracy
)

print(
    "Best Validation Accuracy:",
    best_validation_accuracy
)

print()
print("Model saved to:")

print(MODEL_PATH)

# ==========================================
# ACCURACY GRAPH
# ==========================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title(
    "Cow Model Accuracy"
)

plt.legend()

accuracy_path = (
    RESULTS_DIR
    / "cow_accuracy.png"
)

plt.savefig(
    accuracy_path
)

plt.close()

# ==========================================
# LOSS GRAPH
# ==========================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "Cow Model Loss"
)

plt.legend()

loss_path = (
    RESULTS_DIR
    / "cow_loss.png"
)

plt.savefig(
    loss_path
)

plt.close()

print()
print("Accuracy graph saved to:")

print(accuracy_path)

print()
print("Loss graph saved to:")

print(loss_path)

print()
print("================================")
print("COW MODEL TRAINING COMPLETE")
print("================================")