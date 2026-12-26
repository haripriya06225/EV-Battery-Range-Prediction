# AI-Based EV Battery Consumption and Range Prediction System

An interactive, beginner-friendly Machine Learning web application built with **Python**, **Scikit-learn**, and **Streamlit** for the **Edunet Foundation Skills4Future EV + AI Showcase**.

This software-only prototype helps electric vehicle (EV) riders estimate battery consumption for a planned journey, calculate safe achievable driving range (with a configurable safety reserve), identify potential battery shortages, and receive practical travel recommendations.

---

## Problem Statement

Electric vehicle riders often experience uncertainty regarding available battery range and whether the remaining charge is sufficient to complete an intended journey. Conventional EV battery indicators provide approximate range estimates that may not accurately reflect variations in travel distance, riding speed, road conditions, vehicle load, and weather. This can lead to unexpected battery depletion, travel interruptions, and range anxiety.

This project uses Machine Learning regression models to predict real-world-style battery consumption and evaluate journey feasibility before the trip begins, helping riders make informed travel decisions.

---

## Project Overview & Objectives

- Predict journey **battery consumption percentage** from trip parameters using trained ML models.
- Compare a baseline **Linear Regression** model against **Random Forest Regression** using MAE, RMSE, R², and 5-fold cross-validation.
- Calculate **remaining battery percentage**, **safe achievable range** (with configurable safety reserve), and **theoretical maximum range**.
- Provide clear **feasibility alerts** (*Achievable*, *Borderline*, *Not Achievable*) and **smart travel recommendations**.
- Present predictions, charts, model evaluation metrics, and dataset insights in a clean **Streamlit** dashboard.

---

## Technologies Used

| Technology | Purpose |
| --- | --- |
| **Python** | Main programming language |
| **Pandas** | Dataset loading, cleaning, and tabular processing |
| **NumPy** | Numerical calculations and synthetic data generation |
| **Scikit-learn** | Preprocessing pipelines, Linear Regression, Random Forest Regression, and evaluation metrics |
| **Streamlit** | Interactive web application dashboard |
| **Matplotlib** | Charts and data visualizations |
| **Joblib** | Saving and loading the trained ML pipeline and metadata |
| **GitHub** | Source code hosting and documentation |

---

## Project Structure

```text
EV_Battery_Range_Prediction/
├── app.py                      # Streamlit web dashboard
├── generate_dataset.py         # Synthetic EV dataset generator
├── train_model.py              # Preprocessing, model training, evaluation & saving
├── predict.py                  # Input validation, ML inference, range math & alerts
├── requirements.txt            # Python package dependencies
├── README.md                   # Project documentation
├── dataset/
│   └── ev_dataset.csv          # Generated synthetic dataset (1,200 trips)
├── models/
│   └── trained_model.joblib    # Saved best ML pipeline + metadata & metrics
└── screenshots/
    ├── model_evaluation.png    # Model error comparison & Actual vs. Predicted plot
    └── feature_importance.png  # Grouped Random Forest feature importance chart
```

---

## Architecture & Workflow

```text
generate_dataset.py
        │
        ▼
dataset/ev_dataset.csv  (1,200 synthetic EV trips)
        │
        ▼
train_model.py
  • OneHotEncoder for categorical features
  • 80/20 train-test split
  • Linear Regression vs. Random Forest Regression
  • Automatic selection by lowest Test RMSE
        │
        ▼
models/trained_model.joblib  (Pipeline + metadata + metrics)
        │
        ▼
predict.py
  • Validates inputs & warns on extrapolation
  • Predicts trip battery consumption (%)
  • Computes remaining battery & safe/max range
  • Generates alerts & travel recommendations
        │
        ▼
app.py  (Streamlit Web Dashboard)
```

> **Key ML Design Note:** `current_battery_pct` is **not** passed as an input feature to the ML model. Energy consumption for a trip depends on distance, speed, load, road quality, and weather. After the model predicts consumption, `current_battery_pct` is used to compute remaining charge, safe range, and feasibility.

---

## Machine Learning Details & Evaluation Results

### Dataset Information (Synthetic)

`dataset/ev_dataset.csv` contains **1,200 synthetic records** generated with a fixed random seed (`42`) to simulate a light EV / electric two-wheeler.

| Column | Type | Range / Categories | Description |
| --- | --- | --- | --- |
| `distance_km` | Numeric | 2.0 – 70.0 km | Planned trip distance |
| `avg_speed_kmh` | Numeric | 15.0 – 75.0 km/h | Average riding speed |
| `vehicle_load_kg` | Numeric | 50.0 – 160.0 kg | Total rider + passenger/cargo load |
| `road_condition` | Categorical | `Smooth`, `Mixed`, `Rough` | Road surface quality |
| `weather_condition` | Categorical | `Normal`, `Hot`, `Rainy` | Ambient riding weather |
| `battery_consumption_pct` | Target | ≥ 0.5% | Estimated battery percentage consumed |

**Synthetic Simulation Assumptions:**
- Reference base rate: `0.85% / km` at ~32 km/h, 70 kg load, smooth road, and normal weather (~117 km ideal full-charge range).
- Speed curve: minimal near 32 km/h; rises quadratically at higher speeds (aerodynamic drag) and gently at very low speeds (stop-and-go inefficiency).
- Road multipliers: Smooth `1.00`, Mixed `1.12`, Rough `1.26`.
- Weather multipliers: Normal `1.00`, Hot `1.10`, Rainy `1.18`.
- Load factor: `1.0 + 0.0026 × (load_kg − 70)`.
- Real-world noise: ~6% multiplicative + 0.8 percentage point additive Gaussian noise to represent traffic, slopes, wind, and riding style.
- Values above 100% are intentionally **not capped** because long journeys under harsh conditions can require more than one full battery charge.

### Model Comparison (Held-Out 20% Test Set: 240 Records)

| Model | Role | MAE (% pts) | RMSE (% pts) | Test R² | 5-Fold CV R² |
| --- | --- | :---: | :---: | :---: | :---: |
| Linear Regression | Baseline | 4.628 | 5.931 | 0.9449 | 0.9390 ± 0.0022 |
| **Random Forest Regression** | **Selected** | **3.513** | **4.749** | **0.9647** | **0.9581 ± 0.0088** |

**Why Random Forest Regression was selected:** It achieved lower MAE, lower RMSE, and higher R² than the Linear Regression baseline because EV battery consumption involves nonlinear speed effects and multiplicative interactions across distance, load, road, and weather.

**Grouped Random Forest Feature Importances:**
- Distance (`distance_km`): **87.8%**
- Average Speed (`avg_speed_kmh`): **6.7%**
- Vehicle Load (`vehicle_load_kg`): **2.5%**
- Road Condition (`road_condition`): **1.8%**
- Weather Condition (`weather_condition`): **1.2%**

---

## Application Features

- **User Input Dashboard:** Battery percentage, distance, speed, load, road condition, weather condition, and configurable safety reserve (%).
- **Visual Battery Bar:** Shows remaining charge, trip consumption, and safety reserve threshold.
- **KPI Result Cards:** Predicted consumption (% and %/km), remaining battery, safe & theoretical max range, and feasibility status.
- **Smart Alerts & Recommendations:** Tailored warnings for insufficient/borderline battery, extrapolation outside training ranges, and general efficiency guidelines (without claiming guaranteed savings).
- **Interactive Visualizations:** Battery requirement vs. available charge, planned distance vs. estimated range, and speed-sensitivity consumption curve.
- **Transparent Calculations:** Expandable step-by-step formula breakdown using your exact numbers.
- **Model & Dataset Tabs:** Full evaluation metrics, actual vs. predicted plot, feature importances, sample records, summary stats, and consumption-rate heatmap.

---

## Installation Instructions

1. **Clone or download the repository:**
   ```bash
   git clone <your-github-repo-url>
   cd EV_Battery_Range_Prediction
   ```

2. **Install required Python packages:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Execution Commands

Run the scripts in this order:

1. **Generate the synthetic dataset:**
   ```bash
   python generate_dataset.py
   ```

2. **Train, evaluate, and save the best model:**
   ```bash
   python train_model.py
   ```

3. **(Optional) Test a sample prediction in the terminal:**
   ```bash
   python predict.py
   ```

4. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

The dashboard will open in your browser at `http://localhost:8501`.

---

## Screenshots

### Model Evaluation & Actual vs. Predicted
![Model Evaluation](screenshots/model_evaluation.png)

### Random Forest Feature Importance
![Feature Importance](screenshots/feature_importance.png)

*(Tip: Add live browser screenshots of your Streamlit dashboard tabs into `screenshots/` before your final submission.)*

---

## Limitations

- Trained on a **synthetic dataset** rather than real-world EV telemetry logs.
- Models one generalized light-EV profile; real vehicles differ in battery capacity, motor efficiency, and battery aging/health (SoH).
- Does not account for road elevation/hills, wind direction, tire pressure, regenerative braking settings, or live traffic.
- Tree-based models like Random Forest cannot extrapolate reliably beyond their training ranges (the app warns users when inputs exceed training bounds).
- Travel recommendations are general guidelines and do not guarantee specific energy savings.

---

## Future Enhancements

- Retrain the pipeline on real anonymized EV driving-cycle or fleet datasets.
- Add selectable vehicle profiles (e-scooter, e-bike, electric car) and Battery State of Health (SoH).
- Incorporate route elevation/gradient and traffic stop-density features.
- Add trip history tracking and downloadable PDF/CSV trip reports.
- Deploy the Streamlit app online for mobile-friendly access.
