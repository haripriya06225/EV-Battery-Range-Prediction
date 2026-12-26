"""
generate_dataset.py
-------------------
Creates a clearly labeled SYNTHETIC dataset representing electric vehicle
(light EV / electric two-wheeler) battery consumption across varied trips.

Why synthetic data?
Real-world EV telemetry requires vehicle sensors or proprietary fleet logs.
For this software-only academic prototype, we simulate realistic consumption
using simple physics-inspired relationships plus random noise to represent
unmeasured factors (traffic stops, slight slopes, wind, and riding style).

Output file:
    dataset/ev_dataset.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Fixed random seed so anyone running this script gets the exact same dataset.
RANDOM_SEED = 42
NUM_RECORDS = 1200

# Project paths (works regardless of which folder the command is run from)
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_CSV = DATASET_DIR / "ev_dataset.csv"

# ---------------------------------------------------------------------------
# Documented Synthetic Data Assumptions (Light EV / Electric Two-Wheeler)
# ---------------------------------------------------------------------------
# Reference condition:
#   - 32 km/h steady urban speed, 70 kg total load, Smooth road, Normal weather
#   - Base consumption rate: ~0.85% battery per km (~117 km ideal full-charge range)
BASE_CONSUMPTION_PER_KM = 0.85

# Road surface multipliers (higher rolling resistance increases battery use)
ROAD_FACTORS = {
    "Smooth": 1.00,
    "Mixed": 1.12,
    "Rough": 1.26,
}

# Weather multipliers (thermal stress in heat; wet roads/wind in rain)
WEATHER_FACTORS = {
    "Normal": 1.00,
    "Hot": 1.10,
    "Rainy": 1.18,
}

# Realistic trip ranges for the simulated light EV
DISTANCE_RANGE_KM = (2.0, 70.0)
SPEED_RANGE_KMH = (15.0, 75.0)
LOAD_RANGE_KG = (50.0, 160.0)


def compute_speed_factor(speed_kmh: np.ndarray) -> np.ndarray:
    """
    Model speed effect on energy consumption.

    - Around 32 km/h is the most efficient cruising speed (factor ~ 1.0).
    - Below 32 km/h, consumption rises gently due to stop-and-go inefficiency.
    - Above 32 km/h, consumption rises quadratically due to aerodynamic drag.
    """
    optimal_speed = 32.0
    delta = speed_kmh - optimal_speed
    factor = np.where(
        delta >= 0,
        1.0 + 0.00028 * (delta ** 2),
        1.0 + 0.00045 * (delta ** 2),
    )
    return factor


def generate_ev_dataset(num_records: int = NUM_RECORDS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a synthetic DataFrame of EV journeys and battery consumption."""
    rng = np.random.default_rng(seed)

    # 1. Sample journey input features
    distance_km = rng.uniform(DISTANCE_RANGE_KM[0], DISTANCE_RANGE_KM[1], num_records)
    avg_speed_kmh = rng.uniform(SPEED_RANGE_KMH[0], SPEED_RANGE_KMH[1], num_records)
    vehicle_load_kg = rng.uniform(LOAD_RANGE_KG[0], LOAD_RANGE_KG[1], num_records)

    # Sample categorical conditions with realistic urban/regional frequencies
    road_condition = rng.choice(
        ["Smooth", "Mixed", "Rough"],
        size=num_records,
        p=[0.35, 0.45, 0.20],
    )
    weather_condition = rng.choice(
        ["Normal", "Hot", "Rainy"],
        size=num_records,
        p=[0.50, 0.28, 0.22],
    )

    # 2. Calculate physics-inspired multiplicative factors
    speed_factor = compute_speed_factor(avg_speed_kmh)

    # Heavier load increases rolling resistance and acceleration energy
    load_factor = 1.0 + 0.0026 * (vehicle_load_kg - 70.0)

    road_factor = np.array([ROAD_FACTORS[r] for r in road_condition])
    weather_factor = np.array([WEATHER_FACTORS[w] for w in weather_condition])

    # 3. Compute expected consumption rate (% per km) and total trip consumption (%)
    consumption_rate_per_km = (
        BASE_CONSUMPTION_PER_KM
        * speed_factor
        * load_factor
        * road_factor
        * weather_factor
    )
    ideal_consumption_pct = distance_km * consumption_rate_per_km

    # 4. Add realistic unmeasured noise (traffic, gentle slopes, wind, riding style)
    #    - Multiplicative noise (~6% standard deviation)
    #    - Small additive sensor/traffic noise (~0.8 percentage points std dev)
    multiplicative_noise = rng.normal(loc=1.0, scale=0.06, size=num_records)
    additive_noise = rng.normal(loc=0.0, scale=0.8, size=num_records)
    battery_consumption_pct = ideal_consumption_pct * multiplicative_noise + additive_noise

    # Prevent impossible negative or near-zero consumption values
    battery_consumption_pct = np.clip(battery_consumption_pct, 0.5, None)

    # Note: Values above 100% are intentionally NOT capped because a long trip
    # under harsh conditions can require more than one full battery charge.
    df = pd.DataFrame(
        {
            "distance_km": np.round(distance_km, 2),
            "avg_speed_kmh": np.round(avg_speed_kmh, 2),
            "vehicle_load_kg": np.round(vehicle_load_kg, 1),
            "road_condition": road_condition,
            "weather_condition": weather_condition,
            "battery_consumption_pct": np.round(battery_consumption_pct, 2),
        }
    )
    return df


def main() -> None:
    """Generate the synthetic dataset and save it to dataset/ev_dataset.csv."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_ev_dataset()
    df.to_csv(OUTPUT_CSV, index=False)

    print("=" * 65)
    print("SYNTHETIC EV BATTERY CONSUMPTION DATASET GENERATED")
    print("=" * 65)
    print(f"Saved to       : {OUTPUT_CSV}")
    print(f"Total records  : {len(df)}")
    print(f"Columns        : {list(df.columns)}")
    print(f"Missing values : {int(df.isna().sum().sum())}")
    print("\nSummary Statistics (Numeric Columns):")
    print(df.describe().round(2).to_string())
    print("\nNote: This dataset is SYNTHETIC (simulated for academic use).")
    print("Values > 100% indicate journeys requiring more than one full charge.")


if __name__ == "__main__":
    main()
