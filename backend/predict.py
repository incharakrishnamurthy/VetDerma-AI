from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "training" / "models"

DOG_MODEL_PATH = MODEL_DIR / "dog_model.keras"
COW_MODEL_PATH = MODEL_DIR / "cow_model.keras"


# ============================================================
# CLASS NAMES
# ============================================================

DOG_CLASSES = [
    "demodicosis",
    "Dermatitis",
    "Fungal_infections",
    "Healthy",
    "Hypersensitivity",
    "ringworm"
]


COW_CLASSES = [
    "foot-and-mouth",
    "healthy",
    "lumpy"
]


# ============================================================
# MODEL VARIABLES
# ============================================================

dog_model = None
cow_model = None


# ============================================================
# LOAD MODELS
# ============================================================

print()
print("=" * 40)
print("LOADING AI MODELS")
print("=" * 40)

print()
print("Dog model:")
print(DOG_MODEL_PATH)

print()
print("Cow model:")
print(COW_MODEL_PATH)


# ------------------------------------------------------------
# Load dog model
# ------------------------------------------------------------

try:

    if not DOG_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Dog model not found: {DOG_MODEL_PATH}"
        )

    print()
    print("Loading dog model...")

    dog_model = tf.keras.models.load_model(
        DOG_MODEL_PATH
    )

    print("Dog model loaded successfully.")

except Exception as e:

    print()
    print("ERROR loading dog model:")
    print(e)

    dog_model = None


# ------------------------------------------------------------
# Load cow model
# ------------------------------------------------------------

try:

    if not COW_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Cow model not found: {COW_MODEL_PATH}"
        )

    print()
    print("Loading cow model...")

    cow_model = tf.keras.models.load_model(
        COW_MODEL_PATH
    )

    print("Cow model loaded successfully.")

except Exception as e:

    print()
    print("ERROR loading cow model:")
    print(e)

    cow_model = None


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path):

    """
    Load and preprocess an image for MobileNetV2.

    Input:
        image_path -> path to image file

    Output:
        numpy array with shape:
        (1, 224, 224, 3)
    """

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (224, 224)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # MobileNetV2 preprocessing
    image_array = (
        image_array / 127.5
    ) - 1.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(image_path, animal):

    """
    Predict animal skin disease.

    Parameters:
        image_path:
            Path to uploaded image.

        animal:
            "dog" or "cow"

    Returns:
        {
            "animal": "dog",
            "disease": "ringworm",
            "confidence": 89.51
        }
    """

    # --------------------------------------------------------
    # Validate animal
    # --------------------------------------------------------

    animal = str(
        animal
    ).strip().lower()

    if animal not in [
        "dog",
        "cow"
    ]:

        raise ValueError(
            "Animal must be 'dog' or 'cow'."
        )


    # --------------------------------------------------------
    # Select model and classes
    # --------------------------------------------------------

    if animal == "dog":

        model = dog_model

        class_names = DOG_CLASSES

    else:

        model = cow_model

        class_names = COW_CLASSES


    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if model is None:

        raise RuntimeError(
            f"{animal.capitalize()} AI model is not loaded."
        )


    # --------------------------------------------------------
    # Check image
    # --------------------------------------------------------

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )


    # --------------------------------------------------------
    # Preprocess image
    # --------------------------------------------------------

    image_array = preprocess_image(
        image_path
    )


    # --------------------------------------------------------
    # Run model
    # --------------------------------------------------------

    predictions = model.predict(
        image_array,
        verbose=0
    )


    # --------------------------------------------------------
    # Convert prediction to numpy array
    # --------------------------------------------------------

    predictions = np.asarray(
        predictions
    )


    # --------------------------------------------------------
    # Get probabilities
    # --------------------------------------------------------

    probabilities = predictions[0]


    # --------------------------------------------------------
    # Find highest probability
    # --------------------------------------------------------

    predicted_index = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_index] * 100
    )


    # --------------------------------------------------------
    # Get disease name
    # --------------------------------------------------------

    disease = class_names[
        predicted_index
    ]


    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    result = {

        "animal": animal,

        "disease": disease,

        "confidence": round(
            confidence,
            2
        )
    }


    print()
    print("=" * 40)
    print("AI PREDICTION")
    print("=" * 40)
    print("Animal:", animal)
    print("Disease:", disease)
    print(
        "Confidence:",
        round(confidence, 2),
        "%"
    )
    print("=" * 40)


    return result


# ============================================================
# TEST FUNCTION
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 40)
    print("PREDICT.PY TEST")
    print("=" * 40)

    print(
        "predict_image function:",
        callable(predict_image)
    )

    print(
        "Dog model:",
        dog_model is not None
    )

    print(
        "Cow model:",
        cow_model is not None
    )

    print("=" * 40)