import json
import joblib
import pandas as pd

from collections import Counter
from flask import Flask, render_template, request, send_file

app = Flask(__name__)

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Load original traffic labels
# Load traffic class labels
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)


@app.route("/")
def home():
    return render_template("index.html")
@app.route("/download")
def download():
    return send_file(
        "predictions.csv",
        as_attachment=True,
        download_name="Network_Traffic_Predictions.csv"
    )

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return "Please upload a CSV file"

    file = request.files["file"]

    if file.filename == "":
        return "Please select a file"

    if not file.filename.lower().endswith(".csv"):
        return "Only CSV files are allowed"

    try:
        # Read uploaded CSV
        data = pd.read_csv(file)

        # Remove label column if present
        if "Label" in data.columns:
            data = data.drop(columns=["Label"])

        # Clean column names
        data.columns = data.columns.str.strip()

        # Get model feature names
        expected_features = list(model.feature_names_in_)

        # Check required columns
        missing_columns = [
            col for col in expected_features
            if col not in data.columns
        ]

        if missing_columns:
            return "CSV is missing required network traffic features."

        # Arrange columns in training order
        data = data[expected_features]

        # Convert values to numeric
        data = data.apply(pd.to_numeric, errors="coerce")

        # Handle infinite and missing values
        data = data.replace(
            [float("inf"), float("-inf")],
            float("nan")
        )
        data = data.fillna(0)

        if data.empty:
            return "The uploaded CSV contains no records."

        # Predict network traffic
        predictions = model.predict(data)

        results = [
            class_names[int(prediction)]
            for prediction in predictions
        ]

        # Create prediction output
        output = data.copy()
        output["Predicted_Label"] = results
        # Save predictions as CSV
        output.to_csv("predictions.csv", index=False)

        # Calculate summary
        total = len(results)
        attacks = sum(label != "BENIGN" for label in results)
        benign = total - attacks

        # Count individual attack types
        attack_counts = Counter(
            label for label in results
            if label != "BENIGN"
        )

        return render_template(
            "index.html",
            results=results[:100],
            total=total,
            attacks=attacks,
            benign=benign,
            attack_counts=dict(attack_counts)
        )

    except Exception as e:
        return f"Error processing CSV: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)
