import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "training"
    / "dataset"
    / "dog"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "training"
    / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    MODEL_DIR
    / "dog_model.keras"
)


# ============================================================
# 2. SETTINGS
# ============================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 20

CLASS_NAMES = [
    "demodicosis",
    "Dermatitis",
    "Fungal_infections",
    "Healthy",
    "Hypersensitivity",
    "ringworm"
]


# ============================================================
# 3. DATA AUGMENTATION
# ============================================================

train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(

    preprocessing_function=
    tf.keras.applications.mobilenet_v2.preprocess_input,

    rotation_range=20,

    zoom_range=0.15,

    width_shift_range=0.10,

    height_shift_range=0.10,

    shear_range=0.10,

    horizontal_flip=True
)


valid_datagen = tf.keras.preprocessing.image.ImageDataGenerator(

    preprocessing_function=
    tf.keras.applications.mobilenet_v2.preprocess_input
)


# ============================================================
# 4. LOAD TRAINING DATA
# ============================================================

train_dir = DATA_DIR / "train"

train_generator = train_datagen.flow_from_directory(

    train_dir,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    classes=CLASS_NAMES,

    class_mode="categorical",

    shuffle=True,

    seed=42
)


# ============================================================
# 5. LOAD VALIDATION DATA
# ============================================================

validation_dir = DATA_DIR / "validation"

validation_generator = valid_datagen.flow_from_directory(

    validation_dir,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    classes=CLASS_NAMES,

    class_mode="categorical",

    shuffle=False
)


# ============================================================
# 6. PRINT DATASET INFORMATION
# ============================================================

print()
print("================================")
print("DOG DATASET")
print("================================")

print(
    "Training images:",
    train_generator.samples
)

print(
    "Validation images:",
    validation_generator.samples
)

print()
print("Class order:")

for index, class_name in enumerate(
    CLASS_NAMES
):

    print(
        index,
        "=",
        class_name
    )


# ============================================================
# 7. LOAD MOBILENETV2
# ============================================================

print()
print("Loading MobileNetV2...")


base_model = tf.keras.applications.MobileNetV2(

    weights="imagenet",

    include_top=False,

    input_shape=(224, 224, 3)
)


# Freeze the base model initially

base_model.trainable = False


# ============================================================
# 8. CREATE CLASSIFICATION HEAD
# ============================================================

inputs = tf.keras.Input(
    shape=(224, 224, 3)
)


x = base_model(
    inputs,
    training=False
)


x = tf.keras.layers.GlobalAveragePooling2D()(
    x
)


x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)


x = tf.keras.layers.Dropout(
    0.4
)(x)


outputs = tf.keras.layers.Dense(

    len(CLASS_NAMES),

    activation="softmax"

)(x)


model = tf.keras.Model(

    inputs=inputs,

    outputs=outputs
)


# ============================================================
# 9. COMPILE MODEL
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# 10. CALLBACKS
# ============================================================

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

        patience=2,

        verbose=1
    )
]


# ============================================================
# 11. TRAIN MODEL
# ============================================================

print()
print("================================")
print("STARTING DOG MODEL TRAINING")
print("================================")


history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=callbacks
)


# ============================================================
# 12. RESULTS
# ============================================================

print()
print("================================")
print("TRAINING COMPLETE")
print("================================")


final_train_accuracy = (
    history.history["accuracy"][-1]
)

final_validation_accuracy = (
    history.history["val_accuracy"][-1]
)

best_validation_accuracy = max(
    history.history["val_accuracy"]
)


print(
    "Final training accuracy:",
    final_train_accuracy
)

print(
    "Final validation accuracy:",
    final_validation_accuracy
)

print(
    "Best validation accuracy:",
    best_validation_accuracy
)

print()
print("Model saved at:")

print(MODEL_PATH)


# ============================================================
# 13. ACCURACY GRAPH
# ============================================================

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
    "Dog Skin Disease Model Accuracy"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    PROJECT_ROOT
    / "training"
    / "results"
    / "dog_accuracy.png"
)

plt.show()


# ============================================================
# 14. LOSS GRAPH
# ============================================================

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
    "Dog Skin Disease Model Loss"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    PROJECT_ROOT
    / "training"
    / "results"
    / "dog_loss.png"
)

plt.show()