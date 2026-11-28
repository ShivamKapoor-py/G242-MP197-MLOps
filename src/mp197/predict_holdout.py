
"""Generate validated predictions for the official MP197 holdout dataset."""

# Import libraries required for file handling, data processing and model prediction.
from pathlib import Path
import json

# MLflow is used to load the registered machine learning model.
import mlflow
import mlflow.sklearn

# NumPy and Pandas are used for numerical operations and dataset manipulation.
import numpy as np
import pandas as pd

# Import category normalization function and the model's required input features.
from src.mp197.data_cleaning import normalize_categories
from src.mp197.preprocessing import FEATURE_COLUMNS


# ========================= PROJECT PATHS =========================

# Get the root directory of the project.
ROOT = Path(__file__).resolve().parents[2]

# Location of the official holdout dataset.
INPUT_PATH = ROOT / "data" / "raw" / "holdout_features.csv"

# Location where the generated predictions CSV will be saved.
OUTPUT_PATH = ROOT / "predictions" / "holdout_predictions.csv"

# Location where the prediction validation report will be saved.
REPORT_PATH = ROOT / "reports" / "metrics" / "holdout_prediction_report.json"


# ========================= MLFLOW CONFIGURATION =========================

# Configure MLflow to use a local SQLite database for experiment tracking.
TRACKING_URI = "sqlite:///mlflow.db"

# Name of the registered machine learning model.
MODEL_NAME = "MP197MetroCrowdRegressor"

# Load the model version assigned the champion alias.
MODEL_URI = f"models:/{MODEL_NAME}@champion"

# Name of the column that will contain the predicted values.
TARGET = "prediction"

# Expected number of records in the official holdout dataset.
EXPECTED_ROWS = 250


def predict_holdout():
    """Load the champion model and predict all holdout records."""

    # 1. Load the official holdout dataset.
    # Read the CSV file containing the input features for prediction.
    df = pd.read_csv(INPUT_PATH)

    # Ensure that the dataset contains exactly 250 records.
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} records, found {len(df)}."
        )

    # Prevent target leakage by ensuring the actual target column is absent.
    if "entries_per_hour" in df.columns:
        raise ValueError(
            "Holdout dataset must not contain the target column."
        )

    # 2. Validate required columns.
    # Each record must contain its ID, date and all model input features.
    required_columns = ["record_id", "date"] + FEATURE_COLUMNS
    missing_columns = set(required_columns) - set(df.columns)

    # Stop execution if any required column is missing.
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Check that all required fields contain valid, non-missing values.
    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found in holdout dataset.")

    # Ensure that every record has a unique identifier.
    if df["record_id"].duplicated().any():
        raise ValueError("Duplicate record_id values found.")

    # 3. Normalize categorical values using training rules.
    # Apply the same categorical cleaning rules used during model training.
    cleaned = normalize_categories(df)

    # 4. Select only the eight model input features.
    # Exclude record IDs and other columns that are not model inputs.
    X = cleaned[FEATURE_COLUMNS].copy()

    # Verify that the features are arranged in the expected order.
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError("Unexpected model feature order.")

    # 5. Load the registered champion model.
    # Connect to the local MLflow tracking database.
    mlflow.set_tracking_uri(TRACKING_URI)

    # Retrieve the model registered under the champion alias.
    model = mlflow.sklearn.load_model(MODEL_URI)

    # 6. Generate raw predictions.
    # Pass the cleaned features to the trained model.
    # Convert the returned predictions into a NumPy float array.
    raw_predictions = np.asarray(
        model.predict(X),
        dtype=float
    )

    # Confirm that the model generated one prediction per input record.
    if len(raw_predictions) != len(df):
        raise ValueError(
            "Prediction count does not match holdout row count."
        )

    # Check for invalid numerical values such as NaN and infinity.
    if not np.isfinite(raw_predictions).all():
        raise ValueError("Non-finite predictions detected.")

    # 7. Apply a non-negative output safeguard.
    # Count how many raw predictions are below zero.
    negative_prediction_count = int(
        (raw_predictions < 0).sum()
    )

    # Replace negative predictions with zero using NumPy's maximum function.
    predictions = np.maximum(raw_predictions, 0.0)

    # 8. Prepare the final prediction file.
    # Create a DataFrame containing only record IDs and predicted values.
    output = pd.DataFrame({
       "record_id": df["record_id"],
       TARGET: predictions
    })

    # Verify that the final output contains exactly 250 records.
    if len(output) != EXPECTED_ROWS:
        raise ValueError("Final output does not contain 250 records.")

    # Ensure that no record ID appears more than once.
    if output["record_id"].duplicated().any():
        raise ValueError("Duplicate record IDs in prediction output.")

    # Ensure that every record has a prediction.
    if output[TARGET].isna().any():
        raise ValueError("Missing predictions in final output.")

    # Ensure that all final predictions are non-negative.
    if (output[TARGET] < 0).any():
        raise ValueError("Negative predictions remain after correction.")

    # 9. Save prediction CSV.
    # Create the predictions directory if it does not already exist.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the predictions without adding an extra DataFrame index column.
    output.to_csv(OUTPUT_PATH, index=False)

    # 10. Generate a detailed prediction report.
    # Store model information, prediction statistics and validation results.
    report = {
        "dataset": "holdout_features.csv",
        "model_name": MODEL_NAME,
        "model_alias": "champion",
        "model_uri": MODEL_URI,
        "records_received": int(len(df)),
        "predictions_generated": int(len(predictions)),
        "negative_raw_predictions": negative_prediction_count,
        "postprocessing": "Negative predictions clipped to zero",

        # Calculate basic statistical information about the predictions.
        "prediction_min": float(predictions.min()),
        "prediction_max": float(predictions.max()),
        "prediction_mean": float(predictions.mean()),
        "prediction_median": float(np.median(predictions)),

        # Store the relative path of the generated prediction file.
        "output_file": str(OUTPUT_PATH.relative_to(ROOT)),

        # Record the results of the final validation checks.
        "validation": {
            "expected_records": EXPECTED_ROWS,
            "actual_records": int(len(output)),
            "missing_predictions": int(output[TARGET].isna().sum()),
            "duplicate_record_ids": int(
                output["record_id"].duplicated().sum()
            ),
            "negative_final_predictions": int(
                (output[TARGET] < 0).sum()
            ),
            "passed": True
        }
    }

    # Open the report file and write the report in readable JSON format.
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # 11. Display completion summary.
    # Print a heading indicating that prediction generation is complete.
    print("\n" + "=" * 55)
    print("MP197 HOLDOUT PREDICTION COMPLETED")
    print("=" * 55)

    # Display the complete prediction report.
    print(json.dumps(report, indent=4))

    # Display the first five generated predictions for verification.
    print("\nFirst five predictions:")
    print(output.head().to_string(index=False))

    # Display the locations of both generated output files.
    print(f"\nCSV saved: {OUTPUT_PATH}")
    print(f"Report saved: {REPORT_PATH}")


# Execute the prediction function only when this file is run directly.
if __name__ == "__main__":
    predict_holdout()
