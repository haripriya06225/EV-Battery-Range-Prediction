"""
app.py
------
Streamlit Web Application for the
AI-Based EV Battery Consumption and Range Prediction System.

Built for the Edunet Foundation Skills4Future EV + AI Showcase.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from predict import (
    load_model_artifact,
    predict_journey,
    predict_speed_curve,
)

# ---------------------------------------------------------------------------
# Page Configuration & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Battery & Range Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "ev_dataset.csv"
MODEL_PATH = PROJECT_DIR / "models" / "trained_model.joblib"

PRETTY_FEATURE_LABELS = {
    "distance_km": "Distance (km)",
    "avg_speed_kmh": "Average Speed (km/h)",
    "vehicle_load_kg": "Vehicle Load (kg)",
    "road_condition": "Road Condition",
    "weather_condition": "Weather Condition",
}

# ---------------------------------------------------------------------------
# Subtle EV-Themed Styling (Clean & Compatible with Light/Dark Themes)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #064e3b 0%, #0f766e 55%, #0284c7 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(6, 78, 59, 0.18);
    }
    .hero-box h1 {
        color: #ffffff;
        font-size: 1.85rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-box p {
        color: #e6fffa;
        font-size: 0.98rem;
        margin: 0;
        line-height: 1.45;
    }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0d9488;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        text-align: left;
        height: 100%;
    }
    .kpi-card.ok { border-top-color: #10b981; }
    .kpi-card.warn { border-top-color: #f59e0b; }
    .kpi-card.danger { border-top-color: #ef4444; }
    .kpi-label {
        font-size: 0.80rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #64748b;
        margin-top: 0.3rem;
    }
    .battery-wrap {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1rem;
    }
    .battery-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.45rem;
    }
    .battery-track {
        width: 100%;
        height: 22px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        position: relative;
        display: flex;
    }
    .seg-remaining { background: #10b981; height: 100%; }
    .seg-remaining-warn { background: #f59e0b; height: 100%; }
    .seg-used { background: #0284c7; height: 100%; }
    .seg-shortage { background: #ef4444; height: 100%; }
    .battery-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        margin-top: 0.45rem;
        font-size: 0.80rem;
        color: #475569;
    }
    .dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 5px;
    }
    .sidebar-note {
        font-size: 0.80rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_artifact():
    """Load and cache the trained ML model bundle once."""
    return load_model_artifact(MODEL_PATH)


@st.cache_data
def get_dataset():
    """Load and cache the synthetic CSV dataset for inspection and charts."""
    if not DATASET_PATH.exists():
        return None
    return pd.read_csv(DATASET_PATH)


# ---------------------------------------------------------------------------
# Chart Helper Functions (Matplotlib)
# ---------------------------------------------------------------------------
def plot_battery_breakdown(result: dict):
    """Horizontal bar comparing available charge vs required charge + reserve."""
    inp = result["inputs"]
    available = inp["current_battery_pct"]
    required = result["predicted_consumption_pct"]
    reserve = inp["safety_reserve_pct"]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    fig.patch.set_facecolor("white")

    y_labels = ["Required +\nSafety Reserve", "Available\nBattery"]
    y_pos = np.arange(len(y_labels))

    ax.barh(y_pos[1], available, height=0.52, color="#10b981", label="Available Charge")
    ax.barh(y_pos[0], required, height=0.52, color="#0284c7", label="Predicted Trip Use")
    ax.barh(
        y_pos[0],
        reserve,
        left=required,
        height=0.52,
        color="#f59e0b",
        alpha=0.85,
        label="Safety Reserve",
    )

    max_x = max(100.0, available, required + reserve) * 1.16
    ax.set_xlim(0, max_x)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Battery Percentage (%)")
    ax.set_title("Battery Requirement vs. Available Charge", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.axvline(100, color="#64748b", linestyle=":", linewidth=1.2, label="Full Pack (100%)")

    ax.text(available + 1.5, y_pos[1], f"{available:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.text(
        required + reserve + 1.5,
        y_pos[0],
        f"{required + reserve:.1f}%",
        va="center",
        fontsize=9,
        fontweight="bold",
    )

    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig


def plot_range_comparison(result: dict):
    """Bar chart comparing planned trip distance against safe and max ranges."""
    distance = result["inputs"]["distance_km"]
    safe_range = result["estimated_safe_range_km"]
    max_range = result["estimated_max_range_km"]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    fig.patch.set_facecolor("white")

    labels = ["Planned Trip", "Safe Range\n(with Reserve)", "Max Range\n(to 0%)"]
    values = [distance, safe_range, max_range]
    colors = ["#0284c7", "#10b981" if safe_range >= distance else "#ef4444", "#94a3b8"]

    bars = ax.bar(labels, values, color=colors, width=0.52)
    ax.set_ylabel("Distance (km)")
    ax.set_title("Planned Distance vs. Estimated Range", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.bar_label(bars, fmt="%.1f km", padding=4, fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(values + [10.0]) * 1.24)

    plt.tight_layout()
    return fig


def plot_speed_sensitivity(artifact: dict, result: dict):
    """Line chart showing predicted battery consumption across average speeds."""
    inp = result["inputs"]
    curve_df = predict_speed_curve(
        distance_km=inp["distance_km"],
        vehicle_load_kg=inp["vehicle_load_kg"],
        road_condition=inp["road_condition"],
        weather_condition=inp["weather_condition"],
        artifact=artifact,
    )

    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    fig.patch.set_facecolor("white")

    ax.plot(
        curve_df["avg_speed_kmh"],
        curve_df["predicted_consumption_pct"],
        marker="o",
        linewidth=2.3,
        color="#0d9488",
        label="Predicted Consumption",
    )
    ax.scatter(
        [inp["avg_speed_kmh"]],
        [result["predicted_consumption_pct"]],
        color="#ef4444",
        s=95,
        zorder=5,
        label=f"Your Trip ({inp['avg_speed_kmh']:.0f} km/h -> {result['predicted_consumption_pct']:.1f}%)",
    )
    ax.axhline(
        inp["current_battery_pct"],
        color="#10b981",
        linestyle="--",
        linewidth=1.6,
        label=f"Current Battery ({inp['current_battery_pct']:.0f}%)",
    )

    ax.set_title(
        f"How Riding Speed Affects Battery Consumption ({inp['distance_km']:.1f} km, "
        f"{inp['road_condition']} Road, {inp['weather_condition']} Weather)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Average Riding Speed (km/h)")
    ax.set_ylabel("Predicted Battery Consumption (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.8)
    plt.tight_layout()
    return fig


def render_battery_bar(result: dict) -> None:
    """Render a clean visual battery indicator showing used vs remaining charge."""
    inp = result["inputs"]
    current = inp["current_battery_pct"]
    consumed = result["predicted_consumption_pct"]
    remaining_raw = result["remaining_battery_raw_pct"]
    remaining_disp = result["remaining_battery_display_pct"]
    reserve = inp["safety_reserve_pct"]

    if current <= 0:
        used_w, rem_w, rem_class = 0.0, 0.0, "seg-remaining-warn"
        status_tag = "0.0% Available"
    elif remaining_raw < 0:
        used_w = min(100.0, current)
        rem_w = 0.0
        rem_class = "seg-shortage"
        status_tag = f"Short by {result['battery_shortage_pct']:.1f}%"
    else:
        used_w = min(current, consumed)
        rem_w = max(0.0, remaining_disp)
        rem_class = "seg-remaining" if remaining_raw >= reserve else "seg-remaining-warn"
        status_tag = f"{remaining_disp:.1f}% Left After Trip"

    # Optional visual marker line for the safety reserve percentage
    reserve_left = min(100.0, max(0.0, reserve))

    st.markdown(
        f"""
        <div class="battery-wrap">
            <div class="battery-header">
                <span>🔋 Current Charge: {current:.1f}%</span>
                <span>{status_tag}</span>
            </div>
            <div class="battery-track">
                <div class="{rem_class}" style="width:{rem_w:.1f}%;"></div>
                <div class="seg-used" style="width:{used_w:.1f}%;"></div>
                <div style="position:absolute; left:{reserve_left:.1f}%; top:0; bottom:0;
                            width:2px; background:#0f172a; opacity:0.75;"
                     title="Safety Reserve Threshold ({reserve:.0f}%)"></div>
            </div>
            <div class="battery-legend">
                <span><span class="dot" style="background:{'#10b981' if remaining_raw >= reserve else '#f59e0b'};"></span>Remaining ({remaining_disp:.1f}%)</span>
                <span><span class="dot" style="background:#0284c7;"></span>Trip Consumption ({consumed:.1f}%)</span>
                <span><span class="dot" style="background:#0f172a;"></span>Safety Reserve Line ({reserve:.0f}%)</span>
                <span><span class="dot" style="background:#e2e8f0; border:1px solid #94a3b8;"></span>Empty Capacity</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Guard: Verify Model & Dataset Exist
# ---------------------------------------------------------------------------
try:
    artifact = get_model_artifact()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `python generate_dataset.py` followed by `python train_model.py`, then refresh this page.")
    st.stop()

dataset_df = get_dataset()

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>⚡ AI-Based EV Battery Consumption &amp; Range Predictor</h1>
        <p>
            Estimate trip battery usage, safe driving range, and journey feasibility
            using machine learning trained on simulated light-EV trip data.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: Journey Inputs & Predict Button
# ---------------------------------------------------------------------------
st.sidebar.header("Journey Inputs")
st.sidebar.caption("Enter your EV battery status and planned trip details.")

current_battery = st.sidebar.slider(
    "Current Battery Percentage (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0,
    step=1.0,
    help="Your EV's current state of charge before starting the trip.",
)

distance_km = st.sidebar.number_input(
    "Planned Journey Distance (km)",
    min_value=0.5,
    max_value=250.0,
    value=32.0,
    step=1.0,
    help="Training dataset range: 2–70 km.",
)

avg_speed_kmh = st.sidebar.slider(
    "Average Riding Speed (km/h)",
    min_value=10.0,
    max_value=120.0,
    value=40.0,
    step=1.0,
    help="Training dataset range: 15–75 km/h. Moderate speeds (30–40 km/h) are usually most efficient.",
)

vehicle_load_kg = st.sidebar.slider(
    "Vehicle Load (kg)",
    min_value=30.0,
    max_value=250.0,
    value=80.0,
    step=5.0,
    help="Total rider + passenger + cargo weight. Training range: 50–160 kg.",
)

road_condition = st.sidebar.selectbox(
    "Road Condition",
    options=["Smooth", "Mixed", "Rough"],
    index=1,
)

weather_condition = st.sidebar.selectbox(
    "Weather Condition",
    options=["Normal", "Hot", "Rainy"],
    index=0,
)

safety_reserve_pct = st.sidebar.slider(
    "Safety Reserve (%)",
    min_value=0.0,
    max_value=50.0,
    value=15.0,
    step=1.0,
    help="Buffer battery kept for unexpected traffic, slopes, or finding a charger.",
)

predict_clicked = st.sidebar.button("⚡ Predict Battery & Range", type="primary", width="stretch")

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Selected ML Model:** {artifact['best_model_name']}  \n"
    f"**Test R²:** `{artifact['best_metrics']['r2']:.4f}`  \n"
    f"**Test RMSE:** `{artifact['best_metrics']['rmse']:.2f}%`  \n"
    f"**Dataset:** {artifact['dataset_size']} synthetic records"
)

current_inputs_tuple = (
    float(current_battery),
    float(distance_km),
    float(avg_speed_kmh),
    float(vehicle_load_kg),
    road_condition,
    weather_condition,
    float(safety_reserve_pct),
)

# Run an initial sample prediction once so the dashboard looks complete on load
if "last_result" not in st.session_state:
    try:
        st.session_state["last_result"] = predict_journey(*current_inputs_tuple, artifact=artifact)
        st.session_state["last_inputs"] = current_inputs_tuple
        st.session_state["last_error"] = None
    except ValueError as err:
        st.session_state["last_result"] = None
        st.session_state["last_error"] = str(err)

if predict_clicked:
    try:
        st.session_state["last_result"] = predict_journey(*current_inputs_tuple, artifact=artifact)
        st.session_state["last_inputs"] = current_inputs_tuple
        st.session_state["last_error"] = None
    except ValueError as err:
        st.session_state["last_error"] = str(err)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_model, tab_dataset, tab_about = st.tabs(
    [
        "🧭 Prediction Dashboard",
        "📊 Model Performance",
        "🗂️ Dataset & Insights",
        "📘 About & Guide",
    ]
)

# =========================== TAB 1: PREDICTION ==============================
with tab_predict:
    if st.session_state.get("last_error"):
        st.error(f"Input Validation Error: {st.session_state['last_error']}")

    result = st.session_state.get("last_result")
    if result is None:
        st.info("Adjust the journey inputs in the sidebar and click **Predict Battery & Range**.")
    else:
        # Notify if user changed sidebar inputs without clicking Predict yet
        if st.session_state.get("last_inputs") != current_inputs_tuple:
            st.info(
                "You changed one or more inputs in the sidebar. Click **Predict Battery & Range** "
                "to refresh the prediction below."
            )

        # Status banner alert
        if result["alert_level"] == "success":
            st.success(f"**{result['status']}** — {result['status_message']}")
        elif result["alert_level"] == "warning":
            st.warning(f"**{result['status']}** — {result['status_message']}")
        else:
            st.error(f"**{result['status']}** — {result['status_message']}")

        # Extrapolation / extreme-value warnings
        for w in result["extrapolation_warnings"]:
            st.warning(f"⚠️ {w}")

        # Visual battery bar
        render_battery_bar(result)

        # KPI Result Cards
        card_class = {
            "success": "ok",
            "warning": "warn",
            "error": "danger",
        }.get(result["alert_level"], "ok")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Predicted Consumption</div>
                    <div class="kpi-value">{result['predicted_consumption_pct']:.1f}%</div>
                    <div class="kpi-sub">{result['consumption_per_km']:.2f}% per km</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            rem_sub = (
                f"Short by {result['battery_shortage_pct']:.1f}% battery"
                if result["remaining_battery_raw_pct"] < 0
                else f"Safety reserve: {result['inputs']['safety_reserve_pct']:.0f}%"
            )
            st.markdown(
                f"""
                <div class="kpi-card {card_class}">
                    <div class="kpi-label">Estimated Remaining</div>
                    <div class="kpi-value">{result['remaining_battery_display_pct']:.1f}%</div>
                    <div class="kpi-sub">{rem_sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Safe Achievable Range</div>
                    <div class="kpi-value">{result['estimated_safe_range_km']:.1f} km</div>
                    <div class="kpi-sub">Max (to 0%): {result['estimated_max_range_km']:.1f} km</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            gap = result["range_gap_safe_km"]
            gap_text = f"+{gap:.1f} km buffer" if gap >= 0 else f"{abs(gap):.1f} km short"
            st.markdown(
                f"""
                <div class="kpi-card {card_class}">
                    <div class="kpi-label">Journey Feasibility</div>
                    <div class="kpi-value" style="font-size:1.35rem;">{result['status']}</div>
                    <div class="kpi-sub">{gap_text} vs safe range</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")

        # Charts Row
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            fig1 = plot_battery_breakdown(result)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)

        with chart_col2:
            fig2 = plot_range_comparison(result)
            st.pyplot(fig2, width="stretch")
            plt.close(fig2)

        # Speed Sensitivity Chart
        fig3 = plot_speed_sensitivity(artifact, result)
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)

        # Smart Travel Recommendations + Calculation Breakdown
        rec_col, calc_col = st.columns([1.15, 1.0])
        with rec_col:
            st.subheader("Smart Travel Recommendations")
            for rec in result["recommendations"]:
                st.markdown(f"- {rec}")
            st.caption(
                "Note: Recommendations are practical guidelines based on EV efficiency "
                "principles and do not guarantee specific energy savings."
            )

        with calc_col:
            st.subheader("Calculation Breakdown")
            with st.expander("View step-by-step formulas & numbers", expanded=True):
                for step in result["calculation_steps"]:
                    st.markdown(f"- {step}")
                st.caption(
                    "Design note: `current_battery_pct` is not passed into the ML model "
                    "because energy consumption for a trip depends on distance, speed, load, "
                    "road, and weather. It is used afterward to compute remaining battery and range."
                )


# ======================== TAB 2: MODEL PERFORMANCE ==========================
with tab_model:
    st.subheader("Machine Learning Model Comparison")
    st.success(
        f"**Selected Model:** {artifact['best_model_name']}  \n"
        f"**Selection Criterion:** {artifact['selection_criterion']}  \n"
        f"**Split:** {artifact['train_size']} training samples / {artifact['test_size']} held-out test samples"
    )

    metrics = artifact["metrics"]
    rows = []
    for name, m in metrics.items():
        rows.append(
            {
                "Model": name,
                "Selected": "Yes" if name == artifact["best_model_name"] else "Baseline",
                "MAE (% points)": m["mae"],
                "RMSE (% points)": m["rmse"],
                "Test R²": m["r2"],
                "5-Fold CV R² (Mean)": m["cv_r2_mean"],
                "CV Std": m["cv_r2_std"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        fig_err, ax_err = plt.subplots(figsize=(6.0, 4.2))
        fig_err.patch.set_facecolor("white")
        names = list(metrics.keys())
        x = np.arange(len(names))
        w = 0.34
        b1 = ax_err.bar(x - w / 2, [metrics[n]["mae"] for n in names], w, label="MAE (%)", color="#0284c7")
        b2 = ax_err.bar(x + w / 2, [metrics[n]["rmse"] for n in names], w, label="RMSE (%)", color="#10b981")
        ax_err.set_xticks(x)
        ax_err.set_xticklabels(names, fontsize=9)
        ax_err.set_ylabel("Error (Percentage Points)")
        ax_err.set_title("Error Metrics (Lower is Better)", fontweight="bold")
        ax_err.bar_label(b1, fmt="%.2f", padding=3, fontsize=9)
        ax_err.bar_label(b2, fmt="%.2f", padding=3, fontsize=9)
        ax_err.grid(axis="y", linestyle="--", alpha=0.4)
        ax_err.legend()
        plt.tight_layout()
        st.pyplot(fig_err, width="stretch")
        plt.close(fig_err)

    with col_m2:
        actual = np.array(artifact["test_actual"])
        best_name = artifact["best_model_name"]
        pred = np.array(artifact["test_predicted"][best_name])
        fig_avp, ax_avp = plt.subplots(figsize=(6.0, 4.2))
        fig_avp.patch.set_facecolor("white")
        ax_avp.scatter(actual, pred, alpha=0.55, color="#0d9488", edgecolor="white", s=45)
        lo = min(float(actual.min()), float(pred.min()))
        hi = max(float(actual.max()), float(pred.max()))
        ax_avp.plot([lo, hi], [lo, hi], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
        ax_avp.set_title(f"Actual vs. Predicted ({best_name})", fontweight="bold")
        ax_avp.set_xlabel("Actual Battery Consumption (%)")
        ax_avp.set_ylabel("Predicted Battery Consumption (%)")
        ax_avp.grid(True, linestyle="--", alpha=0.4)
        ax_avp.legend()
        plt.tight_layout()
        st.pyplot(fig_avp, width="stretch")
        plt.close(fig_avp)

    # Feature importance chart
    st.subheader("Feature Importance (Random Forest Regression)")
    importances = artifact["feature_importances"]
    fi_labels = [PRETTY_FEATURE_LABELS.get(k, k) for k in importances.keys()][::-1]
    fi_vals = [v * 100 for v in importances.values()][::-1]

    fig_fi, ax_fi = plt.subplots(figsize=(8.8, 3.6))
    fig_fi.patch.set_facecolor("white")
    bars = ax_fi.barh(fi_labels, fi_vals, color="#059669", height=0.55)
    ax_fi.set_xlabel("Relative Importance (%)")
    ax_fi.set_title("Which Factors Drive Predicted Battery Consumption?", fontweight="bold")
    ax_fi.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax_fi.set_xlim(0, max(fi_vals) * 1.18)
    ax_fi.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig_fi, width="stretch")
    plt.close(fig_fi)

    st.info(
        "**Why Random Forest outperforms Linear Regression here:** EV energy consumption "
        "depends on multiplicative and nonlinear interactions (for example, aerodynamic drag "
        "grows with speed squared, and road/weather penalties multiply across longer distances). "
        "Random Forest captures those nonlinear relationships better than a straight-line model."
    )


# ========================= TAB 3: DATASET & INSIGHTS ========================
with tab_dataset:
    st.subheader("Dataset Overview (Synthetic Prototype Data)")
    st.warning(
        "**Important Transparency Note:** `dataset/ev_dataset.csv` is a **SYNTHETIC dataset** "
        "generated mathematically to simulate a light EV / electric two-wheeler (~0.85%/km base "
        "consumption at ~32 km/h on smooth roads in normal weather). It is intended for academic "
        "demonstration, not as certified real-vehicle telemetry."
    )

    if dataset_df is None:
        st.error("Dataset file `dataset/ev_dataset.csv` not found. Run `python generate_dataset.py`.")
    else:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Records", f"{len(dataset_df):,}")
        d2.metric("Input Features", f"{len(artifact['feature_columns'])}")
        d3.metric("Missing Values", f"{int(dataset_df.isna().sum().sum())}")
        d4.metric("Target Range", f"{dataset_df['battery_consumption_pct'].min():.1f}% – {dataset_df['battery_consumption_pct'].max():.1f}%")

        st.markdown("**Sample Records (First 15 Rows)**")
        st.dataframe(dataset_df.head(15), hide_index=True, width="stretch")

        st.markdown("**Summary Statistics**")
        st.dataframe(dataset_df.describe().round(2), width="stretch")

        # Visual insights
        ds_col1, ds_col2 = st.columns(2)
        with ds_col1:
            fig_d1, ax_d1 = plt.subplots(figsize=(6.0, 4.0))
            fig_d1.patch.set_facecolor("white")
            road_colors = {"Smooth": "#10b981", "Mixed": "#0284c7", "Rough": "#ef4444"}
            for road, color in road_colors.items():
                sub = dataset_df[dataset_df["road_condition"] == road]
                ax_d1.scatter(
                    sub["distance_km"],
                    sub["battery_consumption_pct"],
                    alpha=0.45,
                    s=24,
                    color=color,
                    label=road,
                )
            ax_d1.set_title("Distance vs. Battery Consumption by Road", fontweight="bold")
            ax_d1.set_xlabel("Distance (km)")
            ax_d1.set_ylabel("Battery Consumption (%)")
            ax_d1.legend(title="Road")
            ax_d1.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_d1, width="stretch")
            plt.close(fig_d1)

        with ds_col2:
            df_rate = dataset_df.copy()
            df_rate["pct_per_km"] = df_rate["battery_consumption_pct"] / df_rate["distance_km"]
            pivot = df_rate.pivot_table(
                index="road_condition",
                columns="weather_condition",
                values="pct_per_km",
                aggfunc="mean",
            ).reindex(index=["Smooth", "Mixed", "Rough"], columns=["Normal", "Hot", "Rainy"])

            fig_d2, ax_d2 = plt.subplots(figsize=(6.0, 4.0))
            fig_d2.patch.set_facecolor("white")
            im = ax_d2.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
            ax_d2.set_xticks(np.arange(len(pivot.columns)))
            ax_d2.set_xticklabels(pivot.columns)
            ax_d2.set_yticks(np.arange(len(pivot.index)))
            ax_d2.set_yticklabels(pivot.index)
            for i in range(pivot.shape[0]):
                for j in range(pivot.shape[1]):
                    val = pivot.values[i, j]
                    ax_d2.text(
                        j,
                        i,
                        f"{val:.2f}%/km",
                        ha="center",
                        va="center",
                        color="white" if val > pivot.values.mean() else "#0f172a",
                        fontweight="bold",
                        fontsize=9,
                    )
            ax_d2.set_title("Avg Consumption Rate (%/km)", fontweight="bold")
            fig_d2.colorbar(im, ax=ax_d2, fraction=0.046, pad=0.04)
            plt.tight_layout()
            st.pyplot(fig_d2, width="stretch")
            plt.close(fig_d2)


# ========================== TAB 4: ABOUT & GUIDE ============================
with tab_about:
    st.subheader("Project Overview")
    st.write(
        "Conventional EV dashboard range indicators often estimate remaining distance using "
        "idealized averages that ignore planned riding speed, load, road quality, and weather. "
        "This software-only AI prototype predicts journey battery consumption using Machine Learning "
        "and checks whether your current battery (plus a configurable safety reserve) is sufficient."
    )

    st.subheader("Project File Guide (For Your Showcase Presentation)")
    file_guide = pd.DataFrame(
        [
            ("generate_dataset.py", "Creates 1,200 clearly labeled synthetic EV trip records using physics-inspired formulas."),
            ("dataset/ev_dataset.csv", "Stores the generated training/testing dataset (distance, speed, load, road, weather, consumption)."),
            ("train_model.py", "Preprocesses data, trains Linear Regression & Random Forest, evaluates metrics, and saves the best model."),
            ("models/trained_model.joblib", "Saved scikit-learn pipeline (preprocessing + model) plus evaluation metrics and feature ranges."),
            ("predict.py", "Validates inputs, runs ML inference, calculates range & safety reserve, and builds alerts/recommendations."),
            ("app.py", "Interactive Streamlit web dashboard for live demonstration and visualization."),
        ],
        columns=["File", "Purpose"],
    )
    st.dataframe(file_guide, hide_index=True, width="stretch")

    st.subheader("Limitations & Future Enhancements")
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.markdown(
            "**Current Limitations**\n"
            "- Trained on synthetic data rather than real EV telemetry logs.\n"
            "- Represents one generalized light-EV profile (battery degradation and vehicle models vary).\n"
            "- Does not include road elevation, wind speed, tire pressure, or live traffic.\n"
            "- Tree-based models (Random Forest) lose accuracy when extrapolating far outside training ranges."
        )
    with col_l2:
        st.markdown(
            "**Future Enhancements**\n"
            "- Retrain on real anonymized EV fleet or open-source driving-cycle datasets.\n"
            "- Add vehicle profiles (e-scooter, e-bike, electric car) and battery health (SoH).\n"
            "- Include route elevation/gradient and stop-and-go traffic density features.\n"
            "- Deploy as a cloud web app for easy mobile access."
        )
