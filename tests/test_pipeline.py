
# Import Path for checking whether required dataset files exist.
from pathlib import Path

# Import pytest for writing and executing automated test cases.
import pytest

# Import Pandas for creating and manipulating test datasets.
import pandas as pd

# Import Random Forest regression algorithm for testing model training.
from sklearn.ensemble import RandomForestRegressor

# Import Pipeline to combine preprocessing and model training.
from sklearn.pipeline import Pipeline

# Import the training data cleaning function.
from src.mp197.data_cleaning import clean_training_data

# Import the preprocessing function and required model features.
from src.mp197.preprocessing import build_preprocessor, FEATURE_COLUMNS


# ======================== TEST 1: TRAINING DATA CLEANING ========================

# skipif skips this test if the original training dataset is unavailable.
# This is useful in CI environments where the full dataset may not be present.
@pytest.mark.skipif(
    not Path("data/raw/train.csv").exists(),
    reason="Full training dataset is unavailable in this CI environment",
)

# Test whether the training dataset is cleaned correctly.
def test_training_data_cleaning():

    # Execute the cleaning pipeline on the original training dataset.
    df, report = clean_training_data("data/raw/train.csv")

    # Verify that the cleaned dataset contains exactly 1000 rows.
    assert len(df) == 1000

    # Verify that exactly 55 duplicate rows were removed.
    assert report["duplicate_rows_removed"] == 55

    # Verify that exactly 117 sensor readings were corrected.
    assert report["sensor_values_corrected"] == 117

    # Ensure that no duplicate records remain after cleaning.
    assert not df.duplicated().any()

    # Ensure that the cleaned dataset contains no missing values.
    assert df.isna().sum().sum() == 0


# ======================== TEST 2: CATEGORY NORMALIZATION ========================

# Skip this test if the original training dataset is unavailable.
@pytest.mark.skipif(
    not Path("data/raw/train.csv").exists(),
    reason="Full training dataset is unavailable in this CI environment",
)

# Test whether categorical values are standardized correctly.
def test_categories_are_normalized():

    # Clean the original training dataset.
    # The underscore ignores the cleaning report returned by the function.
    df, _ = clean_training_data("data/raw/train.csv")

    # Verify that only three standardized day-type categories exist.
    # They must be weekday, weekend and holiday.
    assert set(df["day_type"].unique()) == {
        "weekday", "weekend", "holiday"
    }


# ======================== TEST 3: PREPROCESSOR OUTPUT ========================

# Test whether the preprocessing function correctly transforms input features.
def test_preprocessor_output():

    # Create a small sample dataset containing all eight model input features.
    # This sample is created specifically for testing.
    sample = pd.DataFrame({

        # Numerical features.
        "hour": [8, 9],
        "nearby_offices": [5, 7],
        "temp_c": [26.5, 28.0],
        "rain_mm": [0.0, 2.0],
        "feeder_buses": [3, 4],
        "ticket_price_rs": [25, 30],

        # Categorical features.
        "day_type": ["weekday", "weekend"],
        "line": ["Blue Line", "Red Line"],
    })

    # Fit the preprocessor on the sample data and transform the features.
    # OneHotEncoder converts categorical values into numerical columns.
    transformed = build_preprocessor().fit_transform(sample)

    # Verify that both original sample records are preserved.
    assert transformed.shape[0] == 2

    # Verify that the transformed feature count is greater than eight.
    # This happens because OneHotEncoder creates additional columns
    # for the different categorical values.
    assert transformed.shape[1] > len(FEATURE_COLUMNS)


# ======================== TEST 4: MODEL PREDICTION PIPELINE ========================

# Skip this test if the original training dataset is unavailable.
@pytest.mark.skipif(
    not Path("data/raw/train.csv").exists(),
    reason="Full training dataset is unavailable in this CI environment",
)

# Test whether preprocessing and model prediction work together correctly.
def test_model_prediction_pipeline():

    # Clean the original training dataset.
    df, _ = clean_training_data("data/raw/train.csv")

    # Select the first 50 records and their eight input features.
    X = df[FEATURE_COLUMNS].head(50)

    # Select the corresponding actual target values.
    y = df["entries_per_hour"].head(50)

    # Create a complete machine learning pipeline.
    # First, features are preprocessed.
    # Then, the Random Forest regression model is trained.
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),

        # Use a smaller Random Forest model for faster testing.
        ("regressor", RandomForestRegressor(
            n_estimators=10,  # Build 10 decision trees.
            random_state=42,  # Make results reproducible.
        )),
    ])

    # Train the complete pipeline using the 50 selected records.
    pipeline.fit(X, y)

    # Generate predictions using the trained pipeline.
    predictions = pipeline.predict(X)

    # Verify that the model generates exactly 50 predictions.
    assert len(predictions) == 50

    # Ensure that none of the predictions contain missing values.
    assert pd.Series(predictions).notna().all()

    # Ensure that all predicted passenger counts are non-negative.
    assert (predictions >= 0).all()
