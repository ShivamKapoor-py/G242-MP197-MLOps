
# Import Path for handling file and directory paths.
from pathlib import Path

# Import json to save the drift analysis report in JSON format.
import json

# NumPy is used for numerical calculations and creating histogram bins.
import numpy as np

# Pandas is used for loading, cleaning and analyzing datasets.
import pandas as pd

# Import the Kolmogorov-Smirnov two-sample test.
# It checks whether two numerical datasets follow the same distribution.
from scipy.stats import ks_2samp

# Import functions for cleaning training and later datasets.
from src.mp197.data_cleaning import (
    clean_training_data,
    clean_later_data,
)

# Import numerical and categorical feature lists.
from src.mp197.preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


# ======================== PROJECT CONFIGURATION ========================

# Path of the original training dataset.
TRAIN_PATH = "data/raw/train.csv"

# Path of the later dataset used for drift comparison.
LATER_PATH = "data/raw/later.csv"

# Location where the final drift analysis report will be saved.
REPORT_PATH = Path("reports/metrics/drift_report.json")


# ======================== NUMERICAL FEATURE PSI ========================

# Function to calculate Population Stability Index (PSI).
# PSI measures how much a feature's distribution has changed
# between the training dataset and the later dataset.
def calculate_psi(expected, actual, bins=10):
    """Calculate PSI using training-data quantile bins."""

    # Convert both inputs into Pandas Series.
    # Remove missing values and convert remaining values into floats.
    expected = pd.Series(expected).dropna().astype(float)
    actual = pd.Series(actual).dropna().astype(float)

    # Generate quantile positions to divide the training data into bins.
    # For 10 bins, we calculate the internal boundaries at 10%, 20%, etc.
    quantiles = np.linspace(0, 1, bins + 1)[1:-1]

    # Calculate bin boundaries using only the training data.
    # np.unique removes repeated boundaries.
    internal_edges = np.unique(expected.quantile(quantiles).to_numpy())

    # Add negative and positive infinity as the first and last boundaries.
    # This ensures that all numerical values are included in the bins.
    edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))

    # Count how many training records fall into each bin.
    expected_counts = np.histogram(expected, bins=edges)[0]

    # Count how many later records fall into the same bins.
    actual_counts = np.histogram(actual, bins=edges)[0]

    # Convert training counts into proportions.
    # These represent the percentage distribution in each bin.
    expected_pct = expected_counts / len(expected)

    # Convert later dataset counts into proportions.
    actual_pct = actual_counts / len(actual)

    # Small smoothing value prevents division by zero.
    # It also prevents the logarithm from receiving a zero value.
    expected_pct = np.clip(expected_pct, 0.0001, None)
    actual_pct = np.clip(actual_pct, 0.0001, None)

    # Calculate PSI using the formula:
    # PSI = Sum((Actual % - Expected %) * ln(Actual % / Expected %))
    # A larger PSI indicates a greater change in feature distribution.
    return float(
        np.sum(
            (actual_pct - expected_pct)
            * np.log(actual_pct / expected_pct)
        )
    )


# ======================== CATEGORICAL FEATURE PSI ========================

# Function to calculate PSI for categorical feature distributions.
# This is used for features such as day_type and line.
def calculate_categorical_psi(expected, actual):
    """Calculate PSI for categorical feature distributions."""

    # Convert categorical values into strings for consistent comparison.
    expected = expected.astype(str)
    actual = actual.astype(str)

    # Combine all unique categories from both datasets.
    # This ensures that categories appearing in only one dataset are included.
    categories = sorted(set(expected) | set(actual))

    # Calculate the percentage distribution of each category in training data.
    # reindex ensures that both datasets use the same category order.
    # fill_value=0 assigns zero to categories that do not exist in training data.
    expected_pct = (
        expected.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    # Calculate the percentage distribution of each category in later data.
    actual_pct = (
        actual.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    # Apply smoothing to prevent zero values in PSI calculations.
    expected_pct = expected_pct.clip(lower=0.0001)
    actual_pct = actual_pct.clip(lower=0.0001)

    # Calculate and return the categorical PSI value.
    return float(
        ((actual_pct - expected_pct)
         * np.log(actual_pct / expected_pct)).sum()
    )


# ======================== PSI INTERPRETATION ========================

# Function to classify the severity of feature drift based on PSI.
def interpret_psi(value):

    # PSI below 0.10 indicates low distribution change.
    if value < 0.10:
        return "low"

    # PSI between 0.10 and 0.20 indicates moderate distribution change.
    if value < 0.20:
        return "moderate"

    # PSI of 0.20 or higher indicates high distribution change.
    return "high"


# ======================== COMPLETE DRIFT ANALYSIS ========================

# Main function responsible for detecting feature drift.
def run_drift_analysis():

    # Load and clean the original training dataset.
    # The underscore ignores the cleaning report returned by the function.
    train_df, _ = clean_training_data(TRAIN_PATH)

    # Load the later dataset and normalize its categorical values.
    later_df = clean_later_data(LATER_PATH)

    # Dictionary to store drift analysis results for every feature.
    results = {}

    # ======================== NUMERICAL FEATURE DRIFT ========================

    # Iterate through all numerical features.
    for column in NUMERIC_FEATURES:

        # Extract non-missing values from the training dataset.
        train_values = train_df[column].dropna()

        # Extract non-missing values from the later dataset.
        later_values = later_df[column].dropna()

        # Calculate PSI to measure the change in numerical distribution.
        psi = calculate_psi(train_values, later_values)

        # Perform the Kolmogorov-Smirnov two-sample test.
        # ks_stat measures the maximum difference between empirical CDFs.
        # ks_pvalue indicates whether the observed difference is statistically significant.
        ks_stat, ks_pvalue = ks_2samp(
            train_values,
            later_values,
        )

        # Store descriptive statistics and drift results for this feature.
        results[column] = {

            # Identify this feature as numerical.
            "feature_type": "numeric",

            # Calculate the average value in the training dataset.
            "train_mean": float(train_values.mean()),

            # Calculate the average value in the later dataset.
            "later_mean": float(later_values.mean()),

            # Minimum and maximum values in the training dataset.
            "train_min": float(train_values.min()),
            "train_max": float(train_values.max()),

            # Minimum and maximum values in the later dataset.
            "later_min": float(later_values.min()),
            "later_max": float(later_values.max()),

            # Store the Population Stability Index.
            "psi": psi,

            # Convert PSI into a low, moderate or high severity label.
            "psi_severity": interpret_psi(psi),

            # Store the KS test statistic.
            "ks_statistic": float(ks_stat),

            # Store the p-value from the KS test.
            "ks_pvalue": float(ks_pvalue),

            # Check whether the KS test is statistically significant at 5%.
            # A p-value below 0.05 indicates evidence of a distribution difference.
            "ks_significant_at_0_05": bool(ks_pvalue < 0.05),
        }

    # ======================== CATEGORICAL FEATURE DRIFT ========================

    # Iterate through all categorical features.
    for column in CATEGORICAL_FEATURES:

        # Calculate PSI by comparing category proportions
        # between the training and later datasets.
        psi = calculate_categorical_psi(
            train_df[column],
            later_df[column],
        )

        # Store categorical drift results for the current feature.
        results[column] = {

            # Identify this feature as categorical.
            "feature_type": "categorical",

            # Store the percentage distribution of training categories.
            "train_distribution": (
                train_df[column]
                .value_counts(normalize=True)
                .to_dict()
            ),

            # Store the percentage distribution of later categories.
            "later_distribution": (
                later_df[column]
                .value_counts(normalize=True)
                .to_dict()
            ),

            # Store the calculated PSI value.
            "psi": psi,

            # Classify the severity of categorical feature drift.
            "psi_severity": interpret_psi(psi),
        }

    # ======================== IDENTIFY DRIFTED FEATURES ========================

    # Collect the names of features having high drift.
    high_drift_features = [
        name
        for name, values in results.items()
        if values["psi_severity"] == "high"
    ]

    # Collect the names of features having moderate drift.
    moderate_drift_features = [
        name
        for name, values in results.items()
        if values["psi_severity"] == "moderate"
    ]

    # ======================== GENERATE FINAL REPORT ========================

    # Create a report containing dataset information and all drift results.
    report = {

        # Training data acts as the reference distribution.
        "reference_dataset": "cleaned train.csv",

        # Later data is compared against the training distribution.
        "comparison_dataset": "later.csv",

        # Total number of training records.
        "training_rows": len(train_df),

        # Total number of later dataset records.
        "later_rows": len(later_df),

        # Store the results for every numerical and categorical feature.
        "features": results,

        # List all features classified as having high drift.
        "high_drift_features": high_drift_features,

        # List all features classified as having moderate drift.
        "moderate_drift_features": moderate_drift_features,
    }

    # Create the report directory if it does not already exist.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Open the JSON report file and save the drift analysis results.
    with open(REPORT_PATH, "w", encoding="utf-8") as file:

        # Write the report in a readable JSON format.
        json.dump(report, file, indent=4)

    # ======================== DISPLAY DRIFT RESULTS ========================

    # Display a message indicating that feature drift analysis is complete.
    print("\nFeature drift analysis completed.")

    # Display the PSI results for each feature.
    print("\nFeature-wise PSI results:")

    # Iterate through all features and display their PSI values and severity.
    for name, values in results.items():
        print(
            f"{name}: PSI={values['psi']:.4f}, "
            f"severity={values['psi_severity']}"
        )

    # Display features with high drift.
    print("\nHigh drift:", high_drift_features)

    # Display features with moderate drift.
    print("Moderate drift:", moderate_drift_features)

    # Display the location of the generated drift report.
    print(f"\nReport saved to: {REPORT_PATH}")


# Execute the drift analysis only when this Python file is run directly.
if __name__ == "__main__":
    run_drift_analysis()
