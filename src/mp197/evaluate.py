
# Import Path for handling file and directory paths.
from pathlib import Path

# Import json to save evaluation results in JSON format.
import json

# Import MLflow for model tracking and model loading.
import mlflow
import mlflow.sklearn

# Import Pandas for reading and manipulating datasets.
import pandas as pd

# Import MlflowClient for interacting with the MLflow Model Registry.
from mlflow.tracking import MlflowClient

# Import evaluation metrics to measure regression model performance.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import the function that cleans categorical values in later dataset.
from src.mp197.data_cleaning import clean_later_data

# Import the feature columns required by the trained model.
from src.mp197.preprocessing import FEATURE_COLUMNS


# ======================== PROJECT CONFIGURATION ========================

# Location of the MLflow tracking database.
TRACKING_URI = "sqlite:///mlflow.db"

# Name of the experiment used for recording evaluation results.
EXPERIMENT_NAME = "MP197_Metro_Crowd_Prediction"

# Name of the registered machine learning model.
MODEL_NAME = "MP197MetroCrowdRegressor"

# Actual target column containing hourly passenger entry counts.
TARGET = "entries_per_hour"

# Path of the later dataset used for temporal evaluation.
LATER_PATH = "data/raw/later.csv"


# ======================== CHAMPION MODEL EVALUATION ========================

# Function to evaluate the already-selected champion model on later data.
def evaluate_champion():

    # Connect to the local MLflow tracking database.
    mlflow.set_tracking_uri(TRACKING_URI)

    # Select the experiment where evaluation results will be recorded.
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Clean category spellings without changing the original CSV.
    # This ensures that later data uses the same categorical labels
    # as the data used during model training.
    df = clean_later_data(LATER_PATH)

    # Combine all required input features with the actual target column.
    required_columns = FEATURE_COLUMNS + [TARGET]

    # Identify columns that are missing from the later dataset.
    missing = set(required_columns) - set(df.columns)

    # Stop execution if any required column is missing.
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Check for missing values in all required columns.
    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found in later dataset.")

    # X contains the input features used by the model.
    X = df[FEATURE_COLUMNS]

    # y contains the actual passenger entry counts.
    # These values will be compared with model predictions.
    y = df[TARGET]

    # Load the already-selected champion model.
    # The champion alias points to the best model selected during training.
    model_uri = f"models:/{MODEL_NAME}@champion"

    # Load the trained model from the MLflow Model Registry.
    model = mlflow.sklearn.load_model(model_uri)

    # Generate predictions for the later dataset.
    predictions = model.predict(X)

    # ======================== MODEL EVALUATION ========================

    # Calculate Mean Absolute Error.
    # It measures the average absolute difference between actual and predicted values.
    mae = mean_absolute_error(y, predictions)

    # Calculate Root Mean Squared Error.
    # It gives more importance to larger prediction errors.
    rmse = mean_squared_error(y, predictions) ** 0.5

    # Calculate R-squared.
    # It measures how much variation in actual passenger entries
    # is explained by the model.
    r2 = r2_score(y, predictions)

    # ======================== MLFLOW TRACKING ========================

    # Record temporal evaluation in MLflow.
    # A separate MLflow run is created for this evaluation.
    with mlflow.start_run(run_name="later_temporal_evaluation") as run:

        # Record which dataset was used for evaluation.
        mlflow.log_param("evaluation_dataset", "later.csv")

        # Record the number of evaluated records.
        mlflow.log_param("evaluation_rows", len(df))

        # Record which model alias was evaluated.
        mlflow.log_param("model_alias", "champion")

        # Store the evaluation metrics in MLflow.
        mlflow.log_metric("later_mae", float(mae))
        mlflow.log_metric("later_rmse", float(rmse))
        mlflow.log_metric("later_r2", float(r2))

        # Store the unique ID of this MLflow evaluation run.
        run_id = run.info.run_id

    # ======================== SAVE EVALUATION REPORT ========================

    # Create the directory for evaluation reports if it does not exist.
    output_dir = Path("reports/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare a dictionary containing the evaluation details.
    report = {
        "dataset": "later.csv",
        "rows_evaluated": len(df),
        "model_name": MODEL_NAME,
        "model_alias": "champion",
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mlflow_run_id": run_id,
    }

    # Open the JSON report file and save the evaluation results.
    with open(
        output_dir / "later_evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:

        # Write the report in a readable JSON format.
        json.dump(report, file, indent=4)

    # ======================== SAVE INDIVIDUAL PREDICTIONS ========================

    # Create a DataFrame containing actual and predicted values for every record.
    prediction_output = pd.DataFrame({
        "record_id": df["record_id"],

        # Store the date associated with each passenger entry record.
        "date": df["date"],

        # Store the actual passenger entry count.
        "actual_entries_per_hour": y,

        # Store the model's predicted passenger entry count.
        "predicted_entries_per_hour": predictions,
    })

    # Calculate the absolute prediction error for each individual record.
    # Absolute error = |Actual value - Predicted value|.
    prediction_output["absolute_error"] = (
        prediction_output["actual_entries_per_hour"]
        - prediction_output["predicted_entries_per_hour"]
    ).abs()

    # Save the row-level predictions as a CSV file.
    # This file helps identify records where the model performs poorly.
    prediction_output.to_csv(
        output_dir / "later_predictions.csv",
        index=False,
    )

    # ======================== DISPLAY FINAL RESULTS ========================

    # Display a message indicating that temporal evaluation is complete.
    print("\nTemporal evaluation completed.")

    # Display the total number of records evaluated.
    print(f"Rows evaluated: {len(df)}")

    # Display Mean Absolute Error.
    print(f"MAE: {mae:.4f}")

    # Display Root Mean Squared Error.
    print(f"RMSE: {rmse:.4f}")

    # Display R-squared.
    print(f"R2: {r2:.4f}")

    # Display the unique MLflow run ID.
    print(f"MLflow run ID: {run_id}")

    # Display the location of the generated reports.
    print("Reports saved in reports/metrics/")


# Execute the evaluation function only when this file is run directly.
if __name__ == "__main__":
    evaluate_champion()
