"""
predict.py
----------
Loads the trained model artifact (models/trained_model.joblib), validates
user inputs, predicts EV battery consumption for a planned journey, computes
remaining battery and achievable driving range (with configurable safety
reserve), and generates helpful travel alerts and recommendations.

Can be imported by app.py OR run directly from the terminal for quick tests.
"""

import math
from pathlib import Path
import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "trained_model.joblib"

VALID_ROADS = ("Smooth", "Mixed", "Rough")
VALID_WEATHERS = ("Normal", "Hot", "Rainy")

# Hard validation limits (prevents impossible inputs)
MIN_BATTERY_PCT = 0.0
MAX_BATTERY_PCT = 100.0
MIN_DISTANCE_KM = 0.5
MAX_DISTANCE_KM = 250.0
MIN_SPEED_KMH = 10.0
MAX_SPEED_KMH = 120.0
MIN_LOAD_KG = 30.0
MAX_LOAD_KG = 250.0
MIN_RESERVE_PCT = 0.0
MAX_RESERVE_PCT = 50.0


def load_model_artifact(model_path: Path = MODEL_PATH) -> dict:
    """Load the saved Joblib dictionary containing the trained pipeline and metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python train_model.py' first."
        )
    return joblib.load(model_path)


def _check_finite_number(value, name: str) -> float:
    """Convert value to float and reject booleans, strings, NaN, or infinity."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric value, not a boolean.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number (not NaN or infinity).")
    return num


def validate_inputs(
    current_battery_pct: float,
    distance_km: float,
    avg_speed_kmh: float,
    vehicle_load_kg: float,
    road_condition: str,
    weather_condition: str,
    safety_reserve_pct: float = 15.0,
) -> dict:
    """
    Validate all user inputs and return a cleaned dictionary.
    Raises ValueError with a clear message if any input is invalid.
    """
    battery = _check_finite_number(current_battery_pct, "Current battery percentage")
    distance = _check_finite_number(distance_km, "Planned journey distance")
    speed = _check_finite_number(avg_speed_kmh, "Average riding speed")
    load = _check_finite_number(vehicle_load_kg, "Vehicle load")
    reserve = _check_finite_number(safety_reserve_pct, "Safety reserve percentage")

    if not (MIN_BATTERY_PCT <= battery <= MAX_BATTERY_PCT):
        raise ValueError(
            f"Current battery percentage must be between {MIN_BATTERY_PCT:.0f}% and {MAX_BATTERY_PCT:.0f}%."
        )
    if not (MIN_DISTANCE_KM <= distance <= MAX_DISTANCE_KM):
        raise ValueError(
            f"Planned journey distance must be between {MIN_DISTANCE_KM:.1f} km and {MAX_DISTANCE_KM:.0f} km."
        )
    if not (MIN_SPEED_KMH <= speed <= MAX_SPEED_KMH):
        raise ValueError(
            f"Average riding speed must be between {MIN_SPEED_KMH:.0f} km/h and {MAX_SPEED_KMH:.0f} km/h."
        )
    if not (MIN_LOAD_KG <= load <= MAX_LOAD_KG):
        raise ValueError(
            f"Vehicle load must be between {MIN_LOAD_KG:.0f} kg and {MAX_LOAD_KG:.0f} kg."
        )
    if not (MIN_RESERVE_PCT <= reserve <= MAX_RESERVE_PCT):
        raise ValueError(
            f"Safety reserve must be between {MIN_RESERVE_PCT:.0f}% and {MAX_RESERVE_PCT:.0f}%."
        )

    road = str(road_condition).strip().title()
    weather = str(weather_condition).strip().title()
    if road not in VALID_ROADS:
        raise ValueError(
            f"Invalid road condition '{road_condition}'. Choose from: {', '.join(VALID_ROADS)}."
        )
    if weather not in VALID_WEATHERS:
        raise ValueError(
            f"Invalid weather condition '{weather_condition}'. Choose from: {', '.join(VALID_WEATHERS)}."
        )

    return {
        "current_battery_pct": battery,
        "distance_km": distance,
        "avg_speed_kmh": speed,
        "vehicle_load_kg": load,
        "road_condition": road,
        "weather_condition": weather,
        "safety_reserve_pct": reserve,
    }


def _check_training_range_warnings(cleaned: dict, data_ranges: dict) -> list:
    """Warn if numeric inputs fall outside the range seen during model training."""
    warnings = []
    labels = {
        "distance_km": ("Journey distance", "km"),
        "avg_speed_kmh": ("Average speed", "km/h"),
        "vehicle_load_kg": ("Vehicle load", "kg"),
    }
    for col, bounds in data_ranges.items():
        val = cleaned[col]
        low, high = bounds["min"], bounds["max"]
        label, unit = labels.get(col, (col, ""))
        if val < low or val > high:
            warnings.append(
                f"{label} ({val:.1f} {unit}) is outside the training data range "
                f"({low:.1f}–{high:.1f} {unit}). Prediction accuracy may be reduced "
                "because ML models are less reliable when extrapolating."
            )
    return warnings


def _build_recommendations(
    cleaned: dict,
    status: str,
    battery_shortage_pct: float,
    extra_for_safe_pct: float,
) -> list:
    """Generate practical, honest travel recommendations without guaranteeing savings."""
    recs = []

    if cleaned["current_battery_pct"] <= 0:
        recs.append("Charge the EV immediately — the battery is currently depleted (0%).")
        return recs

    if status == "Not Achievable":
        recs.append(
            f"Charge your EV before starting. You are projected to be short by about "
            f"{battery_shortage_pct:.1f}% (or ~{extra_for_safe_pct:.1f}% to also keep your "
            f"{cleaned['safety_reserve_pct']:.0f}% safety reserve)."
        )
        recs.append("Consider postponing the trip or choosing a shorter route / charging stop.")
    elif status == "Borderline":
        recs.append(
            f"Your trip may finish, but it dips into your {cleaned['safety_reserve_pct']:.0f}% "
            f"safety reserve. Adding at least ~{extra_for_safe_pct:.1f}% extra charge before "
            "leaving provides a safer buffer."
        )
        recs.append("Keep a charging point in mind along or near your route just in case.")
    else:
        recs.append(
            "Your available charge looks sufficient for this journey, including your "
            "selected safety reserve."
        )

    if cleaned["current_battery_pct"] < 25:
        recs.append("Low starting battery: avoid unnecessary detours and verify charger availability.")

    if cleaned["avg_speed_kmh"] > 45:
        recs.append(
            "Maintain a moderate riding speed (around 30–40 km/h where safe). Lower speeds "
            "generally reduce aerodynamic drag and may help extend range."
        )
    elif cleaned["avg_speed_kmh"] < 22:
        recs.append(
            "Very slow stop-and-go riding can reduce efficiency slightly; smooth throttle "
            "control helps keep consumption steady."
        )

    if cleaned["vehicle_load_kg"] > 100:
        recs.append(
            "Avoid unnecessary cargo or extra load when possible, as heavier weight generally "
            "requires more energy to accelerate and climb slopes."
        )

    if cleaned["road_condition"] == "Rough":
        recs.append(
            "Rough road surfaces typically increase rolling resistance. Consider a smoother "
            "alternative route if available."
        )

    if cleaned["weather_condition"] == "Rainy":
        recs.append(
            "Rainy conditions can increase energy draw and reduce traction. Allow extra time, "
            "ride cautiously, and keep a larger battery buffer."
        )
    elif cleaned["weather_condition"] == "Hot":
        recs.append(
            "Hot weather can increase thermal stress on the battery. Avoid parking or charging "
            "in direct midday sun when possible."
        )

    return recs


def predict_journey(
    current_battery_pct: float,
    distance_km: float,
    avg_speed_kmh: float,
    vehicle_load_kg: float,
    road_condition: str,
    weather_condition: str,
    safety_reserve_pct: float = 15.0,
    artifact: dict | None = None,
) -> dict:
    """
    Run the complete EV battery & range prediction workflow.

    Returns a dictionary containing:
        - validated inputs
        - predicted consumption (% and %/km)
        - remaining battery (raw and clamped display value)
        - estimated achievable range (safe range with reserve + theoretical max)
        - journey feasibility status & alert level
        - smart travel recommendations
        - extrapolation warnings (if inputs exceed training range)
        - step-by-step calculation breakdown
    """
    if artifact is None:
        artifact = load_model_artifact()

    cleaned = validate_inputs(
        current_battery_pct=current_battery_pct,
        distance_km=distance_km,
        avg_speed_kmh=avg_speed_kmh,
        vehicle_load_kg=vehicle_load_kg,
        road_condition=road_condition,
        weather_condition=weather_condition,
        safety_reserve_pct=safety_reserve_pct,
    )

    # Build a single-row DataFrame using the EXACT feature names & order used in training
    feature_columns = artifact["feature_columns"]
    model = artifact["model"]
    input_df = pd.DataFrame(
        [[cleaned[col] for col in feature_columns]],
        columns=feature_columns,
    )

    # Predict battery consumption (%) and guard against negative/zero outputs
    raw_pred = float(model.predict(input_df)[0])
    predicted_consumption_pct = max(0.1, raw_pred)

    # Derived battery & range calculations
    distance = cleaned["distance_km"]
    current_battery = cleaned["current_battery_pct"]
    reserve = cleaned["safety_reserve_pct"]

    consumption_per_km = predicted_consumption_pct / distance
    remaining_battery_raw_pct = current_battery - predicted_consumption_pct
    remaining_battery_display_pct = max(0.0, min(100.0, remaining_battery_raw_pct))
    battery_shortage_pct = max(0.0, -remaining_battery_raw_pct)

    usable_battery_pct = max(0.0, current_battery - reserve)
    estimated_max_range_km = current_battery / consumption_per_km
    estimated_safe_range_km = usable_battery_pct / consumption_per_km

    range_gap_safe_km = estimated_safe_range_km - distance
    range_gap_max_km = estimated_max_range_km - distance
    extra_for_safe_pct = max(0.0, (predicted_consumption_pct + reserve) - current_battery)

    # Determine journey feasibility status (never treat 0% as a safe target!)
    if current_battery <= 0:
        status = "Not Achievable"
        alert_level = "error"
        status_message = (
            "Battery is empty (0%). The journey cannot be started without charging first."
        )
    elif remaining_battery_raw_pct < 0:
        status = "Not Achievable"
        alert_level = "error"
        status_message = (
            f"Insufficient battery! This journey is estimated to require "
            f"{predicted_consumption_pct:.1f}%, which exceeds your {current_battery:.1f}% "
            f"charge by {battery_shortage_pct:.1f}%."
        )
    elif remaining_battery_raw_pct < reserve:
        status = "Borderline"
        alert_level = "warning"
        status_message = (
            f"Caution: You may reach your destination with ~{remaining_battery_display_pct:.1f}% "
            f"remaining, which is below your {reserve:.0f}% safety reserve. "
            f"Safe estimated range is {estimated_safe_range_km:.1f} km."
        )
    else:
        status = "Achievable"
        alert_level = "success"
        status_message = (
            f"Journey is likely achievable! You are estimated to arrive with "
            f"~{remaining_battery_display_pct:.1f}% battery remaining "
            f"(above your {reserve:.0f}% safety reserve)."
        )

    extrapolation_warnings = _check_training_range_warnings(
        cleaned, artifact.get("data_ranges", {})
    )
    if predicted_consumption_pct > 100:
        extrapolation_warnings.append(
            "Estimated energy required exceeds 100% of one full battery pack, meaning "
            "at least one mid-journey recharge would be needed even if starting at 100%."
        )

    recommendations = _build_recommendations(
        cleaned=cleaned,
        status=status,
        battery_shortage_pct=battery_shortage_pct,
        extra_for_safe_pct=extra_for_safe_pct,
    )

    # Clear step-by-step explanation matching the UI and presentation needs
    calculation_steps = [
        f"1. ML Predicted Consumption = {predicted_consumption_pct:.2f}% for {distance:.1f} km",
        f"2. Consumption per km = {predicted_consumption_pct:.2f}% ÷ {distance:.1f} km = {consumption_per_km:.3f}%/km",
        f"3. Remaining Battery = {current_battery:.1f}% − {predicted_consumption_pct:.2f}% = {remaining_battery_raw_pct:.2f}%"
        + (" (deficit -> shown as 0.0% remaining)" if remaining_battery_raw_pct < 0 else ""),
        f"4. Usable Battery (after {reserve:.0f}% reserve) = max(0, {current_battery:.1f}% − {reserve:.0f}%) = {usable_battery_pct:.1f}%",
        f"5. Safe Achievable Range = {usable_battery_pct:.1f}% ÷ {consumption_per_km:.3f}%/km = {estimated_safe_range_km:.1f} km",
        f"6. Theoretical Max Range (to 0%) = {current_battery:.1f}% ÷ {consumption_per_km:.3f}%/km = {estimated_max_range_km:.1f} km",
    ]

    return {
        "inputs": cleaned,
        "model_name": artifact.get("best_model_name", "Trained ML Model"),
        "predicted_consumption_pct": round(predicted_consumption_pct, 2),
        "consumption_per_km": round(consumption_per_km, 3),
        "remaining_battery_raw_pct": round(remaining_battery_raw_pct, 2),
        "remaining_battery_display_pct": round(remaining_battery_display_pct, 2),
        "battery_shortage_pct": round(battery_shortage_pct, 2),
        "usable_battery_pct": round(usable_battery_pct, 2),
        "estimated_safe_range_km": round(estimated_safe_range_km, 1),
        "estimated_max_range_km": round(estimated_max_range_km, 1),
        "range_gap_safe_km": round(range_gap_safe_km, 1),
        "range_gap_max_km": round(range_gap_max_km, 1),
        "extra_for_safe_pct": round(extra_for_safe_pct, 2),
        "status": status,
        "alert_level": alert_level,
        "status_message": status_message,
        "extrapolation_warnings": extrapolation_warnings,
        "recommendations": recommendations,
        "calculation_steps": calculation_steps,
    }


def predict_speed_curve(
    distance_km: float,
    vehicle_load_kg: float,
    road_condition: str,
    weather_condition: str,
    artifact: dict | None = None,
    speeds: list | None = None,
) -> pd.DataFrame:
    """
    Predict battery consumption across a range of average speeds while holding
    all other journey parameters fixed. Used for the UI speed-sensitivity chart.
    """
    if artifact is None:
        artifact = load_model_artifact()
    if speeds is None:
        speeds = [15, 25, 35, 45, 55, 65, 75]

    feature_columns = artifact["feature_columns"]
    rows = [
        {
            "distance_km": float(distance_km),
            "avg_speed_kmh": float(spd),
            "vehicle_load_kg": float(vehicle_load_kg),
            "road_condition": str(road_condition),
            "weather_condition": str(weather_condition),
        }
        for spd in speeds
    ]
    batch_df = pd.DataFrame(rows, columns=feature_columns)
    preds = [max(0.1, float(p)) for p in artifact["model"].predict(batch_df)]

    return pd.DataFrame(
        {
            "avg_speed_kmh": speeds,
            "predicted_consumption_pct": [round(p, 2) for p in preds],
        }
    )


if __name__ == "__main__":
    sample = predict_journey(
        current_battery_pct=70,
        distance_km=35,
        avg_speed_kmh=42,
        vehicle_load_kg=85,
        road_condition="Mixed",
        weather_condition="Normal",
        safety_reserve_pct=15,
    )
    print("=" * 60)
    print("SAMPLE PREDICTION TEST")
    print("=" * 60)
    print(f"Model                 : {sample['model_name']}")
    print(f"Predicted Consumption : {sample['predicted_consumption_pct']:.2f}% ({sample['consumption_per_km']:.3f}%/km)")
    print(f"Remaining Battery     : {sample['remaining_battery_display_pct']:.2f}%")
    print(f"Safe Estimated Range  : {sample['estimated_safe_range_km']:.1f} km")
    print(f"Theoretical Max Range : {sample['estimated_max_range_km']:.1f} km")
    print(f"Status                : {sample['status']}")
    print(f"Message               : {sample['status_message']}")
