import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import json
import os

# Page config
st.set_page_config(
    page_title="RUL Prediction - NASA C-MAPSS",
    page_icon="✈️",
    layout="wide"
)

# Load model and features
@st.cache_resource
def load_model():
    model = xgb.Booster()
    model_path = os.path.join(os.path.dirname(__file__), "api", "engine_model.json")
    model.load_model(model_path)
    return model

@st.cache_data
def load_features():
    features_path = os.path.join(os.path.dirname(__file__), "api", "features.json")
    with open(features_path, "r") as f:
        return json.load(f)

@st.cache_data
def load_sample_data():
    data_path = os.path.join(os.path.dirname(__file__), "data", "test_FD001.txt")
    columns = ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + \
              [f"sensor_{i}" for i in range(1, 22)]
    df = pd.read_csv(data_path, sep=r"\s+", header=None, names=columns)
    return df

# Header
st.title("✈️ Turbofan Engine RUL Prediction")
st.markdown("### NASA C-MAPSS Predictive Health Monitoring")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/airplane-mode-on.png", width=80)
    st.markdown("## About")
    st.markdown("""
    This system uses machine learning to predict the
    **Remaining Useful Life (RUL)** of turbofan engines.

    Built with:
    - NASA C-MAPSS Dataset
    - XGBoost Regressor
    - MLflow for experiment tracking
    """)

    st.markdown("---")
    st.markdown("### Model Performance")
    st.metric("Validation RMSE", "18.5 cycles")
    st.metric("R² Score", "0.78")

    st.markdown("---")
    st.markdown("##### Made by **aezzahir**")
    st.markdown("[GitHub](https://github.com/aezzahir)")

# Main content
tab1, tab2, tab3 = st.tabs(["🔮 Predict RUL", "📊 Data Explorer", "📖 Documentation"])

with tab1:
    st.markdown("### Enter Sensor Readings")

    model = load_model()
    features = load_features()

    col1, col2, col3 = st.columns(3)

    # Default values (typical operational values)
    defaults = {
        "sensor_11": 47.5, "sensor_4": 1400.0, "sensor_12": 521.0,
        "cycle": 150, "sensor_7": 554.0, "sensor_15": 8.4,
        "sensor_21": 23.3, "sensor_20": 39.0, "sensor_17": 392.0,
        "sensor_2": 642.0, "s_11_rolling_mean": 47.0
    }

    input_data = {}

    with col1:
        input_data["sensor_2"] = st.number_input("Sensor 2 (LPC outlet temp)", value=defaults["sensor_2"], format="%.2f")
        input_data["sensor_4"] = st.number_input("Sensor 4 (HPC outlet temp)", value=defaults["sensor_4"], format="%.2f")
        input_data["sensor_7"] = st.number_input("Sensor 7 (HPT outlet temp)", value=defaults["sensor_7"], format="%.2f")
        input_data["sensor_11"] = st.number_input("Sensor 11 (Physical fan speed)", value=defaults["sensor_11"], format="%.2f")

    with col2:
        input_data["sensor_12"] = st.number_input("Sensor 12 (Physical core speed)", value=defaults["sensor_12"], format="%.2f")
        input_data["sensor_15"] = st.number_input("Sensor 15 (Bleed enthalpy)", value=defaults["sensor_15"], format="%.2f")
        input_data["sensor_17"] = st.number_input("Sensor 17 (HPT coolant bleed)", value=defaults["sensor_17"], format="%.2f")
        input_data["sensor_20"] = st.number_input("Sensor 20 (HPT pressure ratio)", value=defaults["sensor_20"], format="%.2f")

    with col3:
        input_data["sensor_21"] = st.number_input("Sensor 21 (LPT pressure ratio)", value=defaults["sensor_21"], format="%.2f")
        input_data["cycle"] = st.number_input("Operating Cycle", value=defaults["cycle"], step=1)
        input_data["s_11_rolling_mean"] = st.number_input("Sensor 11 Rolling Mean (10-cycle)", value=defaults["s_11_rolling_mean"], format="%.2f")

    st.markdown("---")

    if st.button("🚀 Predict Remaining Useful Life", type="primary", use_container_width=True):
        # Prepare data
        df = pd.DataFrame([input_data])
        df = df[features].astype('float64')
        dmatrix = xgb.DMatrix(df)

        # Predict
        prediction = model.predict(dmatrix)[0]

        # Display results
        st.markdown("### Prediction Results")

        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.metric("Predicted RUL", f"{prediction:.0f} cycles")

        with res_col2:
            if prediction < 30:
                status = "🔴 Critical"
                st.error(f"Status: {status}")
            elif prediction < 60:
                status = "🟡 Warning"
                st.warning(f"Status: {status}")
            else:
                status = "🟢 Healthy"
                st.success(f"Status: {status}")

        with res_col3:
            urgency = "Immediate" if prediction < 30 else "Scheduled" if prediction < 60 else "Routine"
            st.metric("Maintenance Type", urgency)

        # Progress bar for RUL
        st.markdown("#### Engine Health")
        health_pct = float(min(prediction / 125, 1.0))
        st.progress(health_pct, text=f"Estimated remaining life: {health_pct*100:.1f}%")

with tab2:
    st.markdown("### NASA C-MAPSS Dataset Explorer")

    try:
        df = load_sample_data()

        col1, col2 = st.columns(2)

        with col1:
            selected_unit = st.selectbox("Select Engine Unit", sorted(df["unit"].unique()))

        with col2:
            st.metric("Total Engines in Test Set", df["unit"].nunique())

        # Filter data for selected unit
        unit_data = df[df["unit"] == selected_unit]

        st.markdown(f"#### Engine {selected_unit} - Sensor Readings Over Time")

        # Sensor selection
        sensors = [f"sensor_{i}" for i in [2, 4, 7, 11, 12, 15, 17, 20, 21]]
        selected_sensor = st.selectbox("Select Sensor to Visualize", sensors)

        # Plot
        st.line_chart(unit_data.set_index("cycle")[selected_sensor])

        st.markdown("#### Raw Data")
        st.dataframe(unit_data.head(20), use_container_width=True)

    except Exception as e:
        st.warning("Sample data not available. Deploy with the data/ folder to enable this feature.")

with tab3:
    st.markdown("""
    ## Project Documentation

    ### Problem Statement
    Predicting the Remaining Useful Life (RUL) of turbofan engines is critical for:
    - **Safety**: Prevent in-flight failures
    - **Cost Reduction**: Optimize maintenance schedules
    - **Efficiency**: Reduce unnecessary part replacements

    ### Dataset
    The NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset contains:
    - **100 training engines** with run-to-failure trajectories
    - **21 sensor measurements** per time cycle
    - **3 operational settings**

    ### Methodology
    1. **Feature Engineering**: Selected top 10 correlated sensors + rolling mean feature
    2. **Model**: XGBoost Regressor with hyperparameter tuning
    3. **Evaluation**: RMSE and R² on held-out validation set (20 engines)

    ### Features Used
    | Feature | Description |
    |---------|-------------|
    | sensor_2 | LPC outlet temperature |
    | sensor_4 | HPC outlet temperature |
    | sensor_7 | HPT outlet temperature |
    | sensor_11 | Physical fan speed |
    | sensor_12 | Physical core speed |
    | sensor_15 | Bleed enthalpy |
    | sensor_17 | HPT coolant bleed |
    | sensor_20 | HPT pressure ratio |
    | sensor_21 | LPT pressure ratio |
    | cycle | Operating cycle number |
    | s_11_rolling_mean | 10-cycle rolling average of sensor 11 |

    ### API Endpoints
    ```
    GET  /           - Health check
    POST /predict    - Predict RUL from sensor readings
    ```

    ### Tech Stack
    - **ML**: XGBoost, scikit-learn
    - **Tracking**: MLflow
    - **API**: FastAPI
    - **Frontend**: Streamlit
    - **Data**: Pandas, NumPy
    """)
