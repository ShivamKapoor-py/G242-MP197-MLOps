
# Import Path for handling file and directory paths.
from pathlib import Path

# Import hashlib to generate a SHA256 hash for dataset verification.
import hashlib

# Import json to save training results in JSON format.
import json

# Import MLflow for experiment tracking and model management.
import mlflow
import mlflow.sklearn

# Import Pandas for reading and manipulating datasets.
import pandas as pd

# Infer the model input and output structure automatically.
from mlflow.models import infer_signature

# MlflowClient allows interaction with the MLflow Model Registry.
from mlflow.tracking import MlflowClient

# Import three different regression algorithms for model comparison.
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
)

# Import evaluation metrics to measure model performance.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import train_test_split to divide data into training and testing sets.
from sklearn.model_selection import train_test_split

# Pipeline combines preprocessing and model training into one workflow.
from sklearn.pipeline import Pipeline

# Import our project's preprocessing function and feature list.
from src.mp197.preprocessing import build_preprocessor, FEATURE_COLUMNS


# ======================== PROJECT CONFIGURATION ========================

# Path of the cleaned dataset used for model training.
DATA_PATH = Path("data/processed/train_clean.csv")

# Path of the original dataset used for dataset verification.
RAW_DATA_PATH = Path("data/raw/train.csv")

# Configure MLflow to store experiment information in a local SQLite database.
TRACKING_URI = "sqlite:///mlflow.db"

# Name of the MLflow experiment where training runs will be stored.
EXPERIMENT_NAME = "MP197_Metro_Crowd_Prediction"

# Name under which trained models will be registered in MLflow.
REGISTERED_MODEL_NAME = "MP197MetroCrowdRegressor"

# Target column that the regression models need to predict.
TARGET = "entries_per_hour"

# Fixed random seed to make the train-test split and model results reproducible.
RANDOM_STATE = 42


# ======================== DATASET HASHING ========================

# Function to calculate the SHA256 hash of a dataset file.
def calculate_sha256(file_path):

    # Create a SHA256 hashing object.
    sha256 = hashlib.sha256()

    # Open the dataset in binary read mode.
    with open(file_path, "rb") as file:

        # Read the file in chunks of 8192 bytes.
        # This avoids loading the entire file into memory at once.
        for chunk in iter(lambda: file.read(8192), b""):

            # Update the hash using the current chunk.
            sha256.update(chunk)

    # Return the final SHA256 hash as a hexadecimal string.
    return sha256.hexdigest()


# ======================== LOAD AND VALIDATE DATA ========================

# Function to load and validate the cleaned training dataset.
def load_data():

    # Check whether the cleaned dataset exists.
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    # Check whether the original raw dataset exists.
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Original dataset not found: {RAW_DATA_PATH}")

    # Read the cleaned training dataset into a Pandas DataFrame.
    df = pd.read_csv(DATA_PATH)

    # Combine all required input features with the target column.
    required_columns = FEATURE_COLUMNS + [TARGET]

    # Identify columns that are missing from the dataset.
    missing_columns = set(required_columns) - set(df.columns)

    # Stop execution if any required columns are missing.
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    # Check whether any required column contains missing values.
    if df[required_columns].isnull().any().any():
        raise ValueError("Missing values found in training data.")

    # X contains the input features used for making predictions.
    X = df[FEATURE_COLUMNS]

    # y contains the actual target values that the model learns to predict.
    y = df[TARGET]

    # Generate a SHA256 hash of the original dataset.
    # This helps identify and verify which raw dataset was used for training.
    data_sha256 = calculate_sha256(RAW_DATA_PATH)

    # Return input features, target values and dataset hash.
    return X, y, data_sha256


# ======================== MODEL CONFIGURATION ========================

# Function to create and return three regression models.
def get_models():

    # Return all models in a dictionary for easy iteration.
    return {

        # Random Forest combines predictions from multiple decision trees.
        "random_forest": RandomForestRegressor(
            n_estimators=300,       # Build 300 decision trees.
            max_depth=None,         # Allow trees to grow without a fixed depth limit.
            min_samples_split=2,    # Minimum samples required to split a node.
            random_state=RANDOM_STATE,  # Keep results reproducible.
            n_jobs=-1,              # Use all available CPU cores.
        ),

        # Extra Trees uses randomized decision tree splitting.
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300,       # Build 300 randomized decision trees.
            max_depth=None,         # No fixed maximum tree depth.
            min_samples_split=2,    # Minimum samples needed to split a node.
            random_state=RANDOM_STATE,  # Ensure reproducibility.
            n_jobs=-1,              # Use all available CPU cores.
        ),

        # Gradient Boosting builds trees sequentially.
        # Each new tree attempts to correct errors made by previous trees.
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=150,       # Build 150 boosting stages.
            learning_rate=0.05,     # Controls the contribution of each tree.
            max_depth=3,             # Maximum depth of each individual tree.
            random_state=RANDOM_STATE,  # Ensure reproducibility.
        ),
    }


# ======================== MODEL TRAINING AND TRACKING ========================

# Main function responsible for training, evaluating and registering models.
def train_and_track():

    # Set the MLflow tracking database location.
    mlflow.set_tracking_uri(TRACKING_URI)

    # Set the experiment where all model training runs will be recorded.
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load input features, target values and dataset hash.
    X, y, data_sha256 = load_data()

    # Divide the dataset into training and testing subsets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,                  # Input features.
        y,                  # Target values.
        test_size=0.20,     # Reserve 20% of data for testing.
        random_state=RANDOM_STATE,  # Ensure the same split every time.
    )

    # Create an empty list to store the results of all models.
    results = []

    # Loop through each model returned by get_models().
    for model_name, estimator in get_models().items():

        # Create a machine learning pipeline.
        # First preprocessing is performed, then the regression model is trained.
        pipeline = Pipeline(
            steps=[
                # Convert categorical features and prepare numerical features.
                ("preprocessor", build_preprocessor()),

                # Apply the selected regression algorithm.
                ("regressor", estimator),
            ]
        )

        # Start a separate MLflow tracking run for each model.
        with mlflow.start_run(run_name=model_name) as run:

            # Train the complete pipeline using training data.
            pipeline.fit(X_train, y_train)

            # Generate predictions using the unseen testing data.
            predictions = pipeline.predict(X_test)

            # Calculate Mean Absolute Error.
            # It measures the average absolute difference between actual and predicted values.
            mae = mean_absolute_error(y_test, predictions)

            # Calculate Root Mean Squared Error.
            # Squaring errors makes larger mistakes contribute more heavily.
            rmse = mean_squared_error(y_test, predictions) ** 0.5

            # Calculate R-squared.
            # It measures how much variation in the target is explained by the model.
            r2 = r2_score(y_test, predictions)

            # Log the model name as an MLflow parameter.
            mlflow.log_param("model_name", model_name)

            # Log the random seed used during training.
            mlflow.log_param("random_state", RANDOM_STATE)

            # Log the percentage of data reserved for testing.
            mlflow.log_param("test_size", 0.20)

            # Log the dataset hash for reproducibility and data verification.
            mlflow.log_param("data_sha256", data_sha256)

            # Log model evaluation metrics in MLflow.
            mlflow.log_metric("mae", float(mae))
            mlflow.log_metric("rmse", float(rmse))
            mlflow.log_metric("r2", float(r2))

            # Automatically determine the expected input and output structure.
            # This signature helps MLflow validate model inputs and outputs.
            signature = infer_signature(
                X_train,
                pipeline.predict(X_train),
            )

            # Save the trained pipeline in MLflow.
            # Also register the model in the Model Registry.
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,                 # Complete trained pipeline.
                name="model",                      # Artifact name.
                signature=signature,               # Input-output structure.
                input_example=X_train.head(3),     # First three training records as an example.
                registered_model_name=REGISTERED_MODEL_NAME,
                serialization_format="cloudpickle",
            )

            # Get the registered model version created by MLflow.
            version = model_info.registered_model_version

            # Store the evaluation results and model details in the results list.
            results.append(
                {
                    "model_name": model_name,
                    "mae": float(mae),
                    "rmse": float(rmse),
                    "r2": float(r2),
                    "run_id": run.info.run_id,
                    "model_version": str(version),
                }
            )

            # Print the evaluation results of the current model.
            print(
                f"{model_name}: MAE={mae:.4f}, "
                f"RMSE={rmse:.4f}, R2={r2:.4f}"
            )

    # ======================== BEST MODEL SELECTION ========================

    # Select the model with the lowest MAE.
    # Lower MAE means smaller average prediction errors.
    best_model = min(results, key=lambda item: item["mae"])

    # Create an MLflow client to manage registered models and aliases.
    client = MlflowClient()

    # Assign the champion alias to the best-performing model version.
    # Other scripts can load this model using the champion alias.
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        best_model["model_version"],
    )

    # ======================== SAVE TRAINING REPORT ========================

    # Create the metrics directory if it does not already exist.
    Path("reports/metrics").mkdir(parents=True, exist_ok=True)

    # Define the location of the training results JSON report.
    report_path = Path("reports/metrics/training_results.json")

    # Open the report file and save the results in JSON format.
    with open(report_path, "w", encoding="utf-8") as file:

        # Save the dataset hash, all model results and the best model details.
        json.dump(
            {
                "data_sha256": data_sha256,
                "models": results,
                "best_model": best_model,
            },
            file,
            indent=4,
        )

    # ======================== FINAL SUMMARY ========================

    # Display a message indicating that model training is complete.
    print("\nTraining completed.")

    # Display the name of the best-performing model.
    print(f"Best model: {best_model['model_name']}")

    # Display its Mean Absolute Error.
    print(f"Best MAE: {best_model['mae']:.4f}")

    # Display the registered champion model version.
    print(f"Champion version: {best_model['model_version']}")

    # Display where the training results report has been saved.
    print(f"Results saved to: {report_path}")


# Execute the training function only when this Python file is run directly.
if __name__ == "__main__":
    train_and_track()
