"""
train_model.py
--------------
Preprocesses the EV battery consumption dataset, trains both:
    1. Linear Regression (baseline model)
    2. Random Forest Regression (non-linear ensemble model)

Evaluates both models using MAE, RMSE, R^2 score, and 5-fold CV R^2,
selects the best-performing model (lowest test RMSE), saves the complete
pipeline + evaluation metadata to models/trained_model.joblib, and saves
summary evaluation charts into screenshots/.
"""

from pathlib import Path
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Use non-interactive backend so charts save cleanly in any environment
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Project Paths & Feature Definitions (Single Source of Truth)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "ev_dataset.csv"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_OUTPUT_PATH = MODELS_DIR / "trained_model.joblib"
SCREENSHOTS_DIR = PROJECT_DIR / "screenshots"

# Exact feature names and order used for BOTH training and prediction.
# Note: current_battery_pct is NOT an input feature for energy consumption;
# it is subtracted from the model's predicted consumption in predict.py.
NUMERIC_FEATURES = ["distance_km", "avg_speed_kmh", "vehicle_load_kg"]
CATEGORICAL_FEATURES = ["road_condition", "weather_condition"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "battery_consumption_pct"

ROAD_CATEGORIES = ["Smooth", "Mixed", "Rough"]
WEATHER_CATEGORIES = ["Normal", "Hot", "Rainy"]

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_and_validate_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the CSV dataset with Pandas and perform basic data quality checks."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run 'python generate_dataset.py' first."
        )

    df = pd.read_csv(csv_path)

    # Verify required columns exist
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Remove any duplicate rows or rows with missing target/feature values
    initial_rows = len(df)
    df = df.dropna(subset=required_cols).drop_duplicates().reset_index(drop=True)
    removed_rows = initial_rows - len(df)
    if removed_rows > 0:
        print(f"Cleaned dataset: removed {removed_rows} missing/duplicate row(s).")

    # Ensure no negative consumption targets remain
    df = df[df[TARGET_COLUMN] > 0].reset_index(drop=True)

    return df


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """
    Create a ColumnTransformer that preprocesses numeric and categorical features.

    - Categorical features are One-Hot Encoded (fixed category order).
    - Linear Regression benefits from StandardScaler on numeric columns.
    - Random Forest does not require scaling, so numeric features pass through.
    """
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    categorical_transformer = OneHotEncoder(
        categories=[ROAD_CATEGORIES, WEATHER_CATEGORIES],
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate standard regression evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {
        "mae": round(float(mae), 3),
        "rmse": round(rmse, 3),
        "r2": round(float(r2), 4),
    }


def extract_grouped_feature_importance(rf_pipeline: Pipeline) -> dict:
    """
    Extract Random Forest feature importances and sum one-hot columns back
    to their original readable feature names (e.g., road_condition).
    """
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    regressor = rf_pipeline.named_steps["regressor"]

    encoded_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    grouped = {col: 0.0 for col in FEATURE_COLUMNS}
    for name, importance in zip(encoded_names, importances):
        if name.startswith("num__"):
            raw_name = name.replace("num__", "", 1)
            grouped[raw_name] += float(importance)
        elif name.startswith("cat__"):
            rest = name.replace("cat__", "", 1)
            for cat_col in CATEGORICAL_FEATURES:
                if rest.startswith(cat_col + "_"):
                    grouped[cat_col] += float(importance)
                    break

    # Sort descending and round nicely
    sorted_grouped = dict(
        sorted(
            ((k, round(v, 4)) for k, v in grouped.items()),
            key=lambda item: item[1],
            reverse=True,
        )
    )
    return sorted_grouped


def save_evaluation_charts(
    metrics: dict,
    y_test: np.ndarray,
    predictions: dict,
    feature_importances: dict,
    best_model_name: str,
) -> None:
    """Save clean Matplotlib charts showing model comparison and evaluation."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Chart 1: Model Comparison & Actual vs Predicted ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    model_names = list(metrics.keys())
    mae_vals = [metrics[m]["mae"] for m in model_names]
    rmse_vals = [metrics[m]["rmse"] for m in model_names]
    x = np.arange(len(model_names))
    width = 0.34

    bars1 = axes[0].bar(x - width / 2, mae_vals, width, label="MAE (%)", color="#0ea5e9")
    bars2 = axes[0].bar(x + width / 2, rmse_vals, width, label="RMSE (%)", color="#10b981")
    axes[0].set_title("Model Error Comparison (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Error (Percentage Points)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, fontsize=9)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].bar_label(bars1, fmt="%.2f", padding=3, fontsize=9)
    axes[0].bar_label(bars2, fmt="%.2f", padding=3, fontsize=9)

    best_preds = predictions[best_model_name]
    axes[1].scatter(y_test, best_preds, alpha=0.55, color="#0d9488", edgecolor="white", s=45)
    min_val = min(float(np.min(y_test)), float(np.min(best_preds)))
    max_val = max(float(np.max(y_test)), float(np.max(best_preds)))
    axes[1].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
    axes[1].set_title(f"Actual vs. Predicted ({best_model_name})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Actual Battery Consumption (%)")
    axes[1].set_ylabel("Predicted Battery Consumption (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "model_evaluation.png", dpi=150)
    plt.close(fig)

    # --- Chart 2: Feature Importance (Random Forest) ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("white")

    pretty_names = {
        "distance_km": "Distance (km)",
        "avg_speed_kmh": "Average Speed (km/h)",
        "vehicle_load_kg": "Vehicle Load (kg)",
        "road_condition": "Road Condition",
        "weather_condition": "Weather Condition",
    }
    labels = [pretty_names.get(name, name) for name in feature_importances.keys()][::-1]
    vals = [v * 100 for v in feature_importances.values()][::-1]

    bars = ax.barh(labels, vals, color="#059669", height=0.55)
    ax.set_title("Random Forest Feature Importance (Grouped)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Relative Importance (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18)

    plt.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Run full training, evaluation, model selection, and artifact saving."""
    df = load_and_validate_dataset(DATASET_PATH)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Split into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Define both candidate models as scikit-learn Pipelines
    # (ensures identical preprocessing at training and prediction time)
    candidate_models = {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("regressor", LinearRegression()),
            ]
        ),
        "Random Forest Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=14,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    trained_pipelines = {}
    metrics = {}
    test_predictions = {}

    print("=" * 68)
    print("MODEL TRAINING & EVALUATION (HELD-OUT 20% TEST SET)")
    print("=" * 68)
    print(f"Dataset size   : {len(df)} records ({len(X_train)} train / {len(X_test)} test)")
    print(f"Input features : {FEATURE_COLUMNS}")
    print(f"Target column  : {TARGET_COLUMN}")
    print("-" * 68)

    for name, pipeline in candidate_models.items():
        # Fit model on training data
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline

        # Predict on held-out test set
        y_pred = pipeline.predict(X_test)
        test_predictions[name] = y_pred

        # Compute held-out test metrics
        model_metrics = evaluate_predictions(y_test.to_numpy(), y_pred)

        # Also run 5-fold cross-validation R^2 on training set for robustness
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")
        model_metrics["cv_r2_mean"] = round(float(cv_scores.mean()), 4)
        model_metrics["cv_r2_std"] = round(float(cv_scores.std()), 4)

        metrics[name] = model_metrics

        print(f"\nModel: {name}")
        print(f"  MAE         : {model_metrics['mae']:.3f} % points")
        print(f"  RMSE        : {model_metrics['rmse']:.3f} % points")
        print(f"  Test R^2    : {model_metrics['r2']:.4f}")
        print(f"  5-Fold CV R^2: {model_metrics['cv_r2_mean']:.4f} (+/- {model_metrics['cv_r2_std']:.4f})")

    # Select best model strictly based on evaluation results (lowest RMSE, tie-break highest R^2)
    best_model_name = min(
        metrics.keys(),
        key=lambda m: (metrics[m]["rmse"], -metrics[m]["r2"]),
    )
    best_pipeline = trained_pipelines[best_model_name]

    print("\n" + "=" * 68)
    print(f"SELECTED MODEL : {best_model_name} (Lowest Test RMSE)")
    print("=" * 68)

    # Extract grouped feature importances from Random Forest for interpretation
    rf_importances = extract_grouped_feature_importance(
        trained_pipelines["Random Forest Regression"]
    )
    print("\nRandom Forest Feature Importances:")
    for feat, imp in rf_importances.items():
        print(f"  {feat:<20}: {imp * 100:.1f}%")

    # Store training feature ranges so predict.py can warn on extrapolation
    data_ranges = {
        col: {
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
        }
        for col in NUMERIC_FEATURES
    }

    # Bundle the trained model pipeline together with its metadata & metrics
    artifact = {
        "model": best_pipeline,
        "best_model_name": best_model_name,
        "selection_criterion": "Lowest Test RMSE (tie-breaker: highest Test R²)",
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": {
            "road_condition": ROAD_CATEGORIES,
            "weather_condition": WEATHER_CATEGORIES,
        },
        "target_column": TARGET_COLUMN,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "dataset_is_synthetic": True,
        "metrics": metrics,
        "best_metrics": metrics[best_model_name],
        "feature_importances": rf_importances,
        "test_actual": [round(float(v), 2) for v in y_test.to_numpy()],
        "test_predicted": {
            name: [round(float(v), 2) for v in preds]
            for name, preds in test_predictions.items()
        },
        "data_ranges": data_ranges,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUTPUT_PATH)
    print(f"\nSaved model artifact to: {MODEL_OUTPUT_PATH}")

    # Save visual evaluation charts into screenshots/
    save_evaluation_charts(
        metrics=metrics,
        y_test=y_test.to_numpy(),
        predictions=test_predictions,
        feature_importances=rf_importances,
        best_model_name=best_model_name,
    )
    print(f"Saved evaluation charts to: {SCREENSHOTS_DIR}")


if __name__ == "__main__":
    main()
