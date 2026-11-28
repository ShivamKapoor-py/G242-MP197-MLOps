
"""Data cleaning pipeline for G242 MP197."""

# Import Path for handling file and directory paths.
from pathlib import Path

# Import json to generate the cleaning report in JSON format.
import json

# Import Pandas for reading, cleaning and manipulating datasets.
import pandas as pd


# Target column representing the hourly passenger entry count.
TARGET = "entries_per_hour"

# Date and temperature values associated with the identified sensor issue.
# During this period, the temperature sensor was stuck at the same value.
STUCK_START = pd.Timestamp("2026-05-07")
STUCK_END = pd.Timestamp("2026-05-28")
STUCK_VALUE = 42.7

# Standardize inconsistent day-type labels into common categories.
# For example, "hol." is converted into "holiday".
DAY_TYPE_MAPPING = {
    "weekday": "weekday",
    "weekend": "weekend",
    "holiday": "holiday",
    "hol.": "holiday",
    "wee.": "weekend",
}


# ======================== CATEGORY NORMALIZATION ========================

# Function to standardize categorical columns in the dataset.
def normalize_categories(df):
    """Standardize categorical values."""

    # Create a copy to avoid modifying the original DataFrame.
    df = df.copy()

    # Convert day-type values to lowercase, remove whitespace, and map labels.
    # This ensures that inconsistent spellings have a common representation.
    df["day_type"] = (
        df["day_type"]
        .astype("string")       # Convert values to Pandas string type.
        .str.strip()            # Remove leading and trailing spaces.
        .str.lower()            # Convert text to lowercase.
        .map(DAY_TYPE_MAPPING)  # Replace values using the mapping dictionary.
    )

    # Reject missing or unsupported day-type categories.
    # If a category is not present in the mapping dictionary, it becomes NaN.
    if df["day_type"].isna().any():
        raise ValueError("Unknown or missing day_type category found.")

    # Standardize line names by removing extra whitespace.
    df["line"] = df["line"].astype("string").str.strip()

    # Return the normalized DataFrame.
    return df


# ======================== TRAINING DATA CLEANING ========================

# Function to clean training data without modifying the source file.
def clean_training_data(input_path):
    """Clean training data without modifying the source file."""

    # Load the raw dataset and record the original number of rows.
    df = pd.read_csv(input_path)
    original_rows = len(df)

    # Store statistics about the cleaning operations performed.
    # These statistics will be included in the final cleaning report.
    report = {
        "original_rows": original_rows,
        "duplicate_rows_removed": 0,
        "sensor_values_corrected": 0,
        "categories_normalized": False,
    }

    # 1. Remove exact duplicate rows.
    # duplicated() identifies rows that are identical to previous rows.
    duplicate_count = int(df.duplicated().sum())

    # drop_duplicates() removes duplicate records.
    # copy() creates a separate DataFrame after removal.
    df = df.drop_duplicates().copy()

    # Store the number of duplicate rows removed in the report.
    report["duplicate_rows_removed"] = duplicate_count

    # 2. Normalize category spelling.
    # Apply the same category standardization rules throughout the project.
    df = normalize_categories(df)

    # Mark category normalization as successfully completed.
    report["categories_normalized"] = True

    # Convert the date column to datetime format for date-based filtering.
    # errors="raise" ensures invalid dates generate an error.
    df["date"] = pd.to_datetime(df["date"], errors="raise")

    # 3. Identify the known stuck sensor period.
    # A record is affected only when both conditions are true:
    # Its date falls within the identified period AND temperature equals 42.7.
    affected = (
        df["date"].between(STUCK_START, STUCK_END)
        & df["temp_c"].eq(STUCK_VALUE)
    )

    # Count the records identified as affected by the sensor issue.
    affected_count = int(affected.sum())

    # Use unaffected records as the reference dataset for temperature estimation.
    # The ~ operator reverses the Boolean condition.
    # Therefore, only records without the identified sensor issue are selected.
    reference = df.loc[~affected].copy()

    # Calculate median temperature separately for each metro line.
    # Median is used because it is less sensitive to extreme temperature values.
    line_medians = reference.groupby("line")["temp_c"].median()

    # Ensure that a temperature reference exists for every line.
    if line_medians.isna().any():
        raise ValueError(
            "Unable to calculate temperature median for every line."
        )

    # Correct the affected temperature readings using their line-specific median.
    # map() matches each affected record's metro line with its calculated median.
    df.loc[affected, "temp_c"] = (
        df.loc[affected, "line"].map(line_medians)
    )

    # Record the number of corrected readings and replacement medians.
    report["sensor_values_corrected"] = affected_count

    # Convert median values into standard Python floats for JSON serialization.
    report["temperature_medians_by_line"] = {
        str(line): float(value)
        for line, value in line_medians.items()
    }

    # 4. Final quality checks.

    # Ensure that no duplicate records remain after cleaning.
    if df.duplicated().any():
        raise ValueError("Duplicate rows remain after cleaning.")

    # Ensure the cleaned dataset contains no missing values.
    if df.isna().any().any():
        raise ValueError("Missing values found after cleaning.")

    # Verify that the day-type categories are standardized.
    # Only weekday, weekend and holiday should be present.
    if set(df["day_type"].unique()) != {
        "weekday",
        "weekend",
        "holiday",
    }:
        raise ValueError("Unexpected day_type categories.")

    # Validate the expected number of affected sensor readings.
    # This acts as a safeguard to detect unexpected changes in the dataset.
    if affected_count != 117:
        raise ValueError(
            f"Expected 117 stuck readings after deduplication, "
            f"found {affected_count}."
        )

    # Add final dataset size and row-removal statistics to the report.
    report["final_rows"] = len(df)
    report["rows_removed"] = original_rows - len(df)

    # Return both the cleaned dataset and its cleaning report.
    return df, report


# ======================== LATER DATA CLEANING ========================

# Function to normalize categories in the clean later dataset.
# This dataset receives category normalization without the training-specific
# sensor correction process.
def clean_later_data(input_path):
    """Normalize categories in the clean later dataset."""

    # Load the later dataset and apply the same category normalization rules.
    df = pd.read_csv(input_path)
    df = normalize_categories(df)

    # Return the normalized dataset.
    return df


# ======================== SAVE CLEANING OUTPUTS ========================

# Function to save the cleaned dataset and its JSON cleaning report.
def save_cleaning_outputs(df, report, output_dir="data/processed"):
    """Save processed data and a JSON cleaning report."""

    # Create the output directory if it does not exist.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save the cleaned dataset as a CSV file.
    # index=False prevents Pandas from adding an extra index column.
    df.to_csv(output_path / "train_clean.csv", index=False)

    # Save the cleaning statistics in JSON format.
    # encoding="utf-8" supports standard Unicode text.
    with open(
        output_path / "cleaning_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        # Convert the report dictionary into a readable JSON file.
        json.dump(report, file, indent=4)

    # Display a success message after saving the outputs.
    print("Cleaning completed successfully.")

    # Display the complete cleaning report.
    print(json.dumps(report, indent=4))


# ======================== MAIN EXECUTION ========================

# Check whether this Python file is being executed directly.
# This prevents the cleaning pipeline from running automatically when imported.
if __name__ == "__main__":

    # Execute the cleaning pipeline using the original training dataset.
    cleaned_df, cleaning_report = clean_training_data(
        "data/raw/train.csv"
    )

    # Save the cleaned dataset and its cleaning report.
    save_cleaning_outputs(cleaned_df, cleaning_report)
