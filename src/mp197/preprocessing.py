
# Import tools for applying transformations to selected columns.
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# Numerical features are passed to the model as numeric values.
# These features already contain numbers, so they do not require encoding.
NUMERIC_FEATURES = [
    "hour",
    "nearby_offices",
    "temp_c",
    "rain_mm",
    "feeder_buses",
    "ticket_price_rs",
]

# Categorical features contain text-based categories.
# These need to be converted into numerical representations before training.
CATEGORICAL_FEATURES = [
    "day_type",
    "line",
]

# Combine both feature groups into the complete model input feature list.
# The model will use all 8 features for making predictions.
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor():
    # ColumnTransformer allows different preprocessing for different columns.
    # It applies separate transformations to numerical and categorical features.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                # Convert categorical values into numerical indicator columns.
                # OneHotEncoder creates separate binary columns for each category.
                "categorical",
                OneHotEncoder(
                    # Ignore categories that were not seen during training.
                    # This prevents errors when new categories appear in test data.
                    handle_unknown="ignore",

                    # Return the encoded output as a regular NumPy array.
                    sparse_output=False
                ),
                # Apply OneHotEncoder only to these categorical columns.
                CATEGORICAL_FEATURES,
            ),
            (
                # Keep numerical features in their original numerical form.
                # Passthrough means no transformation is applied to these columns.
                "numeric",
                "passthrough",
                # Apply passthrough to all numerical feature columns.
                NUMERIC_FEATURES,
            ),
        ],
        # Drop columns that are not explicitly included in the transformers.
        remainder="drop",
    )

    # Return the preprocessing pipeline for use during training and prediction.
    return preprocessor
