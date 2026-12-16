"""
Flask backend for the AI Student Productivity Predictor.
Loads the trained Random Forest model (model.pkl) and exposes GET / and POST /predict.
"""

import math
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

FEATURE_COLUMNS = [
    "sleep_hours",
    "study_hours",
    "mobile_usage",
    "exercise_minutes",
    "stress_level",
    "motivation_level",
]

INPUT_RULES = {
    "sleep_hours": ("Sleep Hours", 0.0, 16.0),
    "study_hours": ("Study Hours", 0.0, 16.0),
    "mobile_usage": ("Mobile Usage Hours", 0.0, 16.0),
    "exercise_minutes": ("Exercise Minutes", 0.0, 180.0),
    "stress_level": ("Stress Level", 1.0, 10.0),
    "motivation_level": ("Motivation Level", 1.0, 10.0),
}


def load_model():
    """Load the trained Scikit-learn pipeline saved by train_model.py."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. Run 'python train_model.py' first."
        )
    return joblib.load(MODEL_PATH)


model = load_model()


def validate_inputs(payload: dict) -> tuple[dict | None, str | None]:
    """Validate the six required numeric inputs and their allowed ranges."""
    if not isinstance(payload, dict):
        return None, "Invalid JSON request body."

    cleaned = {}
    for field, (label, min_val, max_val) in INPUT_RULES.items():
        raw_value = payload.get(field)
        if raw_value is None or raw_value == "" or isinstance(raw_value, bool):
            return None, f"{label} is required."

        try:
            num_value = float(raw_value)
        except (TypeError, ValueError):
            return None, f"{label} must be a valid number."

        if not math.isfinite(num_value):
            return None, f"{label} must be a finite number."

        if num_value < min_val or num_value > max_val:
            min_str = int(min_val) if min_val.is_integer() else min_val
            max_str = int(max_val) if max_val.is_integer() else max_val
            return None, f"{label} must be between {min_str} and {max_str}."

        cleaned[field] = num_value

    return cleaned, None


def get_productivity_category(score: int) -> str:
    """Map predicted productivity score (0-100) to its category."""
    if score <= 39:
        return "Low"
    if score <= 59:
        return "Moderate"
    if score <= 79:
        return "Good"
    return "Excellent"


def generate_suggestions(inputs: dict) -> list[str]:
    """Generate three personalized improvement suggestions from the student's inputs."""
    suggestions = []

    if inputs["mobile_usage"] > 3:
        suggestions.append(
            "Reduce unnecessary mobile usage during study sessions using app timers or Do Not Disturb mode."
        )

    if inputs["sleep_hours"] < 7:
        suggestions.append(
            "Follow a consistent sleep schedule aiming for 7 to 8 hours per night to improve focus."
        )
    elif inputs["sleep_hours"] > 9.5:
        suggestions.append(
            "Keep sleep closer to 7 to 9 hours per night to avoid daytime grogginess."
        )

    if inputs["stress_level"] >= 7:
        suggestions.append(
            "Take regular study breaks and use brief relaxation techniques to lower stress."
        )

    if inputs["exercise_minutes"] < 30:
        suggestions.append(
            "Include physical activity such as a 20 to 30 minute walk in your daily routine."
        )

    if inputs["study_hours"] < 3:
        suggestions.append(
            "Build steady momentum with two distraction-free 45-minute study sessions each day."
        )
    elif inputs["study_hours"] > 10:
        suggestions.append(
            "Take regular study breaks between long study blocks to avoid mental fatigue."
        )

    if inputs["motivation_level"] <= 5:
        suggestions.append(
            "Set one small, clear goal at the start of each study session to boost motivation."
        )

    fallback_suggestions = [
        "Reduce distractions during study sessions by keeping your workspace organized.",
        "Take regular study breaks of 5 to 10 minutes after every 45 minutes of focused work.",
        "Maintain your consistent daily sleep and study routine to sustain steady productivity.",
    ]

    for item in fallback_suggestions:
        if len(suggestions) >= 3:
            break
        if item not in suggestions:
            suggestions.append(item)

    return suggestions[:3]


@app.route("/", methods=["GET"])
def index():
    """Render the existing Stitch frontend page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Validate JSON inputs, run the trained ML model, and return prediction JSON."""
    payload = request.get_json(silent=True)
    cleaned_inputs, error_message = validate_inputs(payload)

    if error_message:
        return jsonify({"error": error_message}), 400

    input_df = pd.DataFrame([cleaned_inputs], columns=FEATURE_COLUMNS)
    raw_prediction = float(model.predict(input_df)[0])
    score = int(round(max(0.0, min(100.0, raw_prediction))))

    category = get_productivity_category(score)
    suggestions = generate_suggestions(cleaned_inputs)

    return jsonify(
        {
            "score": score,
            "category": category,
            "suggestions": suggestions,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
