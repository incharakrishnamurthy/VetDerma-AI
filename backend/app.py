from pathlib import Path
from datetime import datetime
import sys
import tempfile
import traceback

from flask import Flask, jsonify, request, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text
from werkzeug.security import generate_password_hash, check_password_hash


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
DATABASE_DIR = BASE_DIR / "backend"

DATABASE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMPORT BACKEND PREDICTION MODULE
# ============================================================

# Make sure backend folder is available in Python path.
# This allows "from predict import predict_image" to work
# even when app.py is imported from the project root.

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


try:
    from predict import predict_image

    print("AI prediction module loaded successfully.")

except Exception as e:

    print("=" * 60)
    print("WARNING: Could not import prediction module.")
    print("Reason:", e)
    print("=" * 60)

    predict_image = None


# ============================================================
# FLASK APP
# ============================================================

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path=""
)


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + str(DATABASE_DIR / "vetderma.db")
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# ============================================================
# DATABASE MODELS
# ============================================================

class User(db.Model):

    __tablename__ = "users"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    username = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    email = db.Column(
        db.String(150),
        unique=True,
        nullable=False
    )

    password = db.Column(
        db.String(255),
        nullable=False
    )

    role = db.Column(
        db.String(50),
        nullable=False,
        default="Student"
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )


class Prediction(db.Model):

    __tablename__ = "predictions"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    animal = db.Column(
        db.String(50),
        nullable=False
    )

    disease = db.Column(
        db.String(100),
        nullable=False
    )

    confidence = db.Column(
        db.Float,
        nullable=False
    )

    image_name = db.Column(
        db.String(255),
        nullable=True
    )

    # Email of the user who performed this prediction.
    # Nullable so old prediction records remain valid.
    user_email = db.Column(
        db.String(150),
        nullable=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )


# ============================================================
# DATABASE INITIALIZATION / MIGRATION
# ============================================================

def initialize_database():

    with app.app_context():

        # Create tables if they do not already exist.
        db.create_all()

        inspector = inspect(db.engine)

        # ----------------------------------------------------
        # USERS TABLE
        # ----------------------------------------------------

        user_columns = [
            column["name"]
            for column in inspector.get_columns("users")
        ]

        if "role" not in user_columns:

            print("Adding 'role' column to users table...")

            db.session.execute(
                text(
                    """
                    ALTER TABLE users
                    ADD COLUMN role VARCHAR(50)
                    NOT NULL DEFAULT 'Student'
                    """
                )
            )

            db.session.commit()

            print("Users table updated successfully.")

        # ----------------------------------------------------
        # PREDICTIONS TABLE
        # ----------------------------------------------------

        prediction_columns = [
            column["name"]
            for column in inspector.get_columns("predictions")
        ]

        if "user_email" not in prediction_columns:

            print("Adding 'user_email' column to predictions table...")

            db.session.execute(
                text(
                    """
                    ALTER TABLE predictions
                    ADD COLUMN user_email VARCHAR(150)
                    """
                )
            )

            db.session.commit()

            print("Predictions table updated successfully.")

        print("=" * 60)
        print("DATABASE READY")
        print("=" * 60)

        print(
            "Users:",
            User.query.count()
        )

        print(
            "Predictions:",
            Prediction.query.count()
        )


# Initialize database when application starts.
initialize_database()


# ============================================================
# FRONTEND
# ============================================================

@app.route("/")
def home():

    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )


@app.route("/<path:filename>")
def frontend_files(filename):

    file_path = FRONTEND_DIR / filename

    if file_path.exists() and file_path.is_file():

        return send_from_directory(
            FRONTEND_DIR,
            filename
        )

    return jsonify({
        "success": False,
        "message": "Frontend file not found"
    }), 404


# ============================================================
# API STATUS
# ============================================================

@app.route(
    "/api/status",
    methods=["GET"]
)
def api_status():

    return jsonify({
        "success": True,
        "status": "success",
        "message": "VetDerma AI backend is running"
    })


@app.route(
    "/status",
    methods=["GET"]
)
def status():

    return jsonify({
        "message": "VetDerma AI backend is running"
    })


# ============================================================
# REGISTER
# ============================================================

@app.route(
    "/register",
    methods=["POST"]
)
def register():

    try:

        data = request.get_json(
            silent=True
        ) or {}

        # ----------------------------------------------------
        # USERNAME / NAME
        # ----------------------------------------------------

        username = str(
            data.get("username")
            or data.get("name")
            or ""
        ).strip()

        # ----------------------------------------------------
        # EMAIL
        # ----------------------------------------------------

        email = str(
            data.get("email")
            or ""
        ).strip().lower()

        # ----------------------------------------------------
        # PASSWORD
        # ----------------------------------------------------

        password = str(
            data.get("password")
            or ""
        )

        # ----------------------------------------------------
        # ROLE
        # ----------------------------------------------------

        role = str(
            data.get("role")
            or "Student"
        ).strip()

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not username:

            return jsonify({
                "success": False,
                "message": "Name is required"
            }), 400

        if not email:

            return jsonify({
                "success": False,
                "message": "Email is required"
            }), 400

        if not password:

            return jsonify({
                "success": False,
                "message": "Password is required"
            }), 400

        # ----------------------------------------------------
        # CHECK USERNAME
        # ----------------------------------------------------

        existing_username = User.query.filter_by(
            username=username
        ).first()

        if existing_username:

            return jsonify({
                "success": False,
                "message": "Username already exists"
            }), 409

        # ----------------------------------------------------
        # CHECK EMAIL
        # ----------------------------------------------------

        existing_email = User.query.filter_by(
            email=email
        ).first()

        if existing_email:

            return jsonify({
                "success": False,
                "message": "Email already exists"
            }), 409

        # ----------------------------------------------------
        # HASH PASSWORD
        # ----------------------------------------------------

        hashed_password = generate_password_hash(
            password
        )

        # ----------------------------------------------------
        # CREATE USER
        # ----------------------------------------------------

        user = User(
            username=username,
            email=email,
            password=hashed_password,
            role=role
        )

        db.session.add(user)

        db.session.commit()

        print()
        print("=" * 60)
        print("NEW USER REGISTERED")
        print("Name:", user.username)
        print("Email:", user.email)
        print("Role:", user.role)
        print("=" * 60)

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify({

            "success": True,

            "message": "Registration successful",

            "user": {
                "id": user.id,
                "username": user.username,
                "name": user.username,
                "email": user.email,
                "role": user.role
            }

        }), 201

    except Exception as e:

        db.session.rollback()

        print(
            "REGISTER ERROR:",
            e
        )

        traceback.print_exc()

        return jsonify({

            "success": False,

            "message": "Registration failed",

            "error": str(e)

        }), 500


# ============================================================
# LOGIN
# ============================================================

@app.route(
    "/login",
    methods=["POST"]
)
def login():

    try:

        data = request.get_json(
            silent=True
        ) or {}

        # ----------------------------------------------------
        # LOGIN VALUE
        # ----------------------------------------------------

        username_or_email = str(
            data.get("username")
            or data.get("email")
            or ""
        ).strip()

        password = str(
            data.get("password")
            or ""
        )

        if (
            not username_or_email
            or not password
        ):

            return jsonify({
                "success": False,
                "error": "Username/email and password are required",
                "message": "Username/email and password are required"
            }), 400

        # ----------------------------------------------------
        # FIND USER
        # ----------------------------------------------------

        user = User.query.filter(
            (User.username == username_or_email)
            |
            (User.email == username_or_email.lower())
        ).first()

        if user is None:

            return jsonify({
                "success": False,
                "error": "Invalid username/email or password",
                "message": "Invalid username/email or password"
            }), 401

        # ----------------------------------------------------
        # CHECK PASSWORD
        # ----------------------------------------------------

        if not check_password_hash(
            user.password,
            password
        ):

            return jsonify({
                "success": False,
                "error": "Invalid username/email or password",
                "message": "Invalid username/email or password"
            }), 401

        # ----------------------------------------------------
        # LOGIN SUCCESS
        # ----------------------------------------------------

        print()
        print(
            "User logged in:",
            user.email
        )

        return jsonify({

            "success": True,

            "message": "Login successful",

            "user": {
                "id": user.id,
                "username": user.username,
                "name": user.username,
                "email": user.email,
                "role": user.role
            }

        })

    except Exception as e:

        print(
            "LOGIN ERROR:",
            e
        )

        traceback.print_exc()

        return jsonify({

            "success": False,

            "message": "Login failed",

            "error": str(e)

        }), 500


# ============================================================
# AI PREDICTION
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    temp_path = None

    try:

        # ----------------------------------------------------
        # CHECK AI MODEL
        # ----------------------------------------------------

        if predict_image is None:

            return jsonify({

                "success": False,

                "message":
                    "AI prediction module could not be loaded"

            }), 500

        # ----------------------------------------------------
        # CHECK IMAGE
        # ----------------------------------------------------

        if "image" not in request.files:

            return jsonify({

                "success": False,

                "message":
                    "No image uploaded"

            }), 400

        image_file = request.files["image"]

        if not image_file.filename:

            return jsonify({

                "success": False,

                "message":
                    "No image selected"

            }), 400

        # ----------------------------------------------------
        # ANIMAL
        # ----------------------------------------------------

        animal = request.form.get(
            "animal",
            ""
        ).strip().lower()

        if animal not in [
            "dog",
            "cow"
        ]:

            return jsonify({

                "success": False,

                "message":
                    "Animal must be dog or cow"

            }), 400

        # ----------------------------------------------------
        # USER EMAIL
        # ----------------------------------------------------

        user_email = request.form.get(
            "user_email",
            ""
        ).strip().lower()

        print()
        print("=" * 60)
        print("NEW PREDICTION")
        print("Animal:", animal)
        print("User:", user_email)
        print("Image:", image_file.filename)
        print("=" * 60)

        # ----------------------------------------------------
        # SAVE TEMPORARY IMAGE
        # ----------------------------------------------------

        suffix = Path(
            image_file.filename
        ).suffix.lower()

        if not suffix:

            suffix = ".jpg"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            image_file.save(
                temp_file.name
            )

            temp_path = temp_file.name

        print(
            "Temporary image:",
            temp_path
        )

        # ----------------------------------------------------
        # RUN AI MODEL
        # ----------------------------------------------------

        result = predict_image(
            temp_path,
            animal
        )

        print(
            "AI result:",
            result
        )

        if not result:

            return jsonify({

                "success": False,

                "message":
                    "AI model returned no result"

            }), 500

        # ----------------------------------------------------
        # GET AI RESULT
        # ----------------------------------------------------

        disease = result.get(
            "disease",
            "Unknown"
        )

        confidence = float(
            result.get(
                "confidence",
                0
            )
        )

        # ----------------------------------------------------
        # SAVE PREDICTION
        # ----------------------------------------------------

        prediction = Prediction(

            animal=animal,

            disease=disease,

            confidence=confidence,

            image_name=image_file.filename,

            user_email=user_email

        )

        db.session.add(
            prediction
        )

        db.session.commit()

        print(
            "Prediction saved with ID:",
            prediction.id
        )

        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return jsonify({

            "success": True,

            "animal": animal,

            "disease": disease,

            "confidence": round(
                confidence,
                2
            ),

            "prediction_id":
                prediction.id

        })

    except Exception as e:

        db.session.rollback()

        print()
        print("=" * 60)
        print("PREDICTION ERROR")
        print("=" * 60)

        print(
            str(e)
        )

        traceback.print_exc()

        print("=" * 60)

        return jsonify({

            "success": False,

            "message":
                "Prediction failed",

            "error":
                str(e)

        }), 500

    finally:

        # ----------------------------------------------------
        # DELETE TEMPORARY IMAGE
        # ----------------------------------------------------

        if temp_path:

            try:

                temp_file_path = Path(
                    temp_path
                )

                if temp_file_path.exists():

                    temp_file_path.unlink()

                    print(
                        "Temporary image deleted."
                    )

            except Exception as cleanup_error:

                print(
                    "Temporary file cleanup error:",
                    cleanup_error
                )


# ============================================================
# GET REGISTERED USERS
# ============================================================

@app.route(
    "/users",
    methods=["GET"]
)
def get_users():

    try:

        users = User.query.order_by(
            User.id.desc()
        ).all()

        return jsonify({

            "success": True,

            "users": [

                {
                    "id": user.id,

                    "username": user.username,

                    "name": user.username,

                    "email": user.email,

                    "role": user.role,

                    "created_at": (
                        user.created_at.isoformat()
                        if user.created_at
                        else None
                    )
                }

                for user in users

            ]

        })

    except Exception as e:

        print(
            "GET USERS ERROR:",
            e
        )

        return jsonify({

            "success": False,

            "message":
                "Could not load users",

            "error":
                str(e)

        }), 500


# ============================================================
# GET PREDICTION HISTORY
# ============================================================

@app.route(
    "/predictions",
    methods=["GET"]
)
def get_predictions():

    try:

        # ----------------------------------------------------
        # GET EMAIL FROM QUERY STRING
        # ----------------------------------------------------

        email = request.args.get(
            "email",
            ""
        ).strip().lower()

        # ----------------------------------------------------
        # QUERY
        # ----------------------------------------------------

        query = Prediction.query

        # If email is supplied, show only that user's history.
        if email:

            query = query.filter(
                db.func.lower(
                    Prediction.user_email
                ) == email
            )

        predictions = query.order_by(
            Prediction.id.desc()
        ).all()

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify({

            "success": True,

            "predictions": [

                {

                    "id":
                        prediction.id,

                    "animal":
                        prediction.animal,

                    "disease":
                        prediction.disease,

                    "confidence":
                        round(
                            prediction.confidence,
                            2
                        ),

                    "image_name":
                        prediction.image_name,

                    "user_email":
                        prediction.user_email,

                    "created_at": (
                        prediction.created_at.isoformat()
                        if prediction.created_at
                        else None
                    )

                }

                for prediction in predictions

            ]

        })

    except Exception as e:

        print(
            "GET PREDICTIONS ERROR:",
            e
        )

        return jsonify({

            "success": False,

            "message":
                "Could not load predictions",

            "error":
                str(e)

        }), 500


# ============================================================
# GET SINGLE PREDICTION
# ============================================================

@app.route(
    "/predictions/<int:prediction_id>",
    methods=["GET"]
)
def get_prediction(prediction_id):

    prediction = Prediction.query.get(
        prediction_id
    )

    if prediction is None:

        return jsonify({

            "success": False,

            "message":
                "Prediction not found"

        }), 404

    return jsonify({

        "success": True,

        "prediction": {

            "id":
                prediction.id,

            "animal":
                prediction.animal,

            "disease":
                prediction.disease,

            "confidence":
                round(
                    prediction.confidence,
                    2
                ),

            "image_name":
                prediction.image_name,

            "user_email":
                prediction.user_email,

            "created_at": (
                prediction.created_at.isoformat()
                if prediction.created_at
                else None
            )

        }

    })


# ============================================================
# DELETE PREDICTION
# ============================================================

@app.route(
    "/predictions/<int:prediction_id>",
    methods=["DELETE"]
)
def delete_prediction(prediction_id):

    prediction = Prediction.query.get(
        prediction_id
    )

    if prediction is None:

        return jsonify({

            "success": False,

            "message":
                "Prediction not found"

        }), 404

    db.session.delete(
        prediction
    )

    db.session.commit()

    return jsonify({

        "success": True,

        "message":
            "Prediction deleted"

    })


# ============================================================
# ERROR HANDLER - 404
# ============================================================

@app.errorhandler(404)
def page_not_found(error):

    api_paths = [

        "/predict",

        "/login",

        "/register",

        "/users",

        "/predictions"

    ]

    if (
        request.path.startswith("/api")
        or request.path in api_paths
        or request.path.startswith("/predictions/")
    ):

        return jsonify({

            "success": False,

            "message":
                "API endpoint not found"

        }), 404

    return jsonify({

        "success": False,

        "message":
            "Page not found"

    }), 404


# ============================================================
# ERROR HANDLER - 500
# ============================================================

@app.errorhandler(500)
def internal_server_error(error):

    return jsonify({

        "success": False,

        "message":
            "Internal server error"

    }), 500


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print(
        "VetDerma AI - Cow & Dog Skin Disease Detection"
    )
    print("=" * 60)

    print()
    print("Project directory:")
    print(BASE_DIR)

    print()
    print("Backend directory:")
    print(BACKEND_DIR)

    print()
    print("Frontend directory:")
    print(FRONTEND_DIR)

    print()
    print("Database:")
    print(
        DATABASE_DIR / "vetderma.db"
    )

    print()
    print("Frontend URL:")
    print(
        "http://127.0.0.1:5000/"
    )

    print()
    print("API status:")
    print(
        "http://127.0.0.1:5000/api/status"
    )

    print()
    print("Starting Flask server...")

    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
