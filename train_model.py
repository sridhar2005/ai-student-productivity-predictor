"""
Train a Random Forest Regressor on the student productivity dataset and save it as model.pkl.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATASET_FILE = "dataset.csv"
MODEL_FILE = "model.pkl"

FEATURE_COLUMNS = [
    "sleep_hours",
    "study_hours",
    "mobile_usage",
    "exercise_minutes",
    "stress_level",
    "motivation_level",
]
TARGET_COLUMN = "productivity_score"


def load_and_prepare_data(filepath: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load CSV data, validate columns, and handle missing target rows."""
    df = pd.read_csv(filepath)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Convert columns to numeric, coercing invalid strings to NaN for clean handling
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    initial_rows = len(df)
    df = df.dropna(subset=[TARGET_COLUMN])
    dropped_rows = initial_rows - len(df)
    if dropped_rows > 0:
        print(f"Dropped {dropped_rows} row(s) with missing '{TARGET_COLUMN}'.")

    if len(df) < 10:
        raise ValueError("Dataset must contain at least 10 valid rows to train the model.")

    missing_feature_count = int(df[FEATURE_COLUMNS].isna().sum().sum())
    if missing_feature_count > 0:
        print(f"Found {missing_feature_count} missing feature value(s); imputing with median during preprocessing.")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X, y


def train_and_evaluate() -> None:
    """Train Random Forest Regressor (80/20 split), evaluate metrics, and save model.pkl."""
    X, y = load_and_prepare_data(DATASET_FILE)

    # 80% training and 20% testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Pipeline handles missing values via median imputation before Random Forest training
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=4,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Evaluate on the held-out 20% test set
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    print("Model Evaluation Results (20% Test Set):")
    print(f"  Samples (Train / Test): {len(X_train)} / {len(X_test)}")
    print(f"  MAE : {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R^2 : {r2:.4f}")

    joblib.dump(pipeline, MODEL_FILE)
    print(f"Trained model saved successfully to '{MODEL_FILE}'.")


if __name__ == "__main__":
    train_and_evaluate()
