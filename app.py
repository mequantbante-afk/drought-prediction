import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "drought_model.pkl"
ARTIFACTS_PATH = BASE_DIR / "outputs" / "model_artifacts.json"

st.set_page_config(
    page_title="Drought Risk Prediction",
    page_icon="🌾",
    layout="wide",
)

RISK_COLORS = {
    "No Drought": "🟢",
    "Moderate Drought": "🟠",
    "Severe Drought": "🔴",
}


@st.cache_resource
def load_model_and_artifacts():
    if not MODEL_PATH.exists() or not ARTIFACTS_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    with ARTIFACTS_PATH.open("r", encoding="utf-8") as file:
        artifacts = json.load(file)
    return model, artifacts


def make_prediction_record(values, artifacts):
    """Build the same derived input features used by drought.py."""
    record = dict(values)
    spi_ref = artifacts["spi_reference"]

    record["Mean_Temp_C"] = (
        record["Max_Temp_C"] + record["Min_Temp_C"]
    ) / 2
    record["Temperature_Range_C"] = (
        record["Max_Temp_C"] - record["Min_Temp_C"]
    )

    median_rainfall = float(spi_ref["rain_median"])
    if median_rainfall == 0:
        record["Rainfall_Anomaly_pct"] = 0.0
    else:
        record["Rainfall_Anomaly_pct"] = (
            (record["Rainfall_mm"] - median_rainfall)
            / median_rainfall
            * 100
        )

    rainfall_std = float(spi_ref["rain_std"])
    if rainfall_std == 0:
        record["SPI_3_Month"] = 0.0
    else:
        record["SPI_3_Month"] = (
            record["Rainfall_mm"] - float(spi_ref["rain_mean"])
        ) / rainfall_std

    return pd.DataFrame([record])[artifacts["all_features"]]


def get_recommendations(risk, zone, artifacts):
    zone_key = f"{zone}|{risk}"
    crops = artifacts.get("crops_by_zone_risk", {}).get(
        zone_key, artifacts.get("crops_by_risk", {}).get(risk, "Not available")
    )
    actions = artifacts.get("actions_by_risk", {}).get(
        risk, "Not available"
    )
    return crops, actions


st.title("🌾 Drought Risk Prediction System")
st.write(
    "Estimate drought risk from regional weather and soil conditions, "
    "then view crop and agricultural action recommendations."
)

model, artifacts = load_model_and_artifacts()

if model is None or artifacts is None:
    st.error(
        "The trained model files were not found. First run drought.py to "
        "generate outputs/drought_model.pkl and "
        "outputs/model_artifacts.json. See README.md for instructions."
    )
    st.stop()

st.caption(f"Active model: {artifacts.get('best_model_name', 'Trained model')}")

regions = artifacts.get("categorical_options", {}).get("Region", [])
all_zones = artifacts.get("categorical_options", {}).get(
    "Agro_Ecological_Zone", []
)
if not regions or not all_zones:
    st.error("Region or agro-ecological-zone options are missing from model_artifacts.json.")
    st.stop()

st.subheader("Enter environmental information")
with st.form("drought_prediction_form"):
    location_col, zone_col = st.columns(2)
    with location_col:
        region = st.selectbox("Region", regions)
    region_zones = artifacts.get("zones_by_region", {}).get(region, all_zones)
    if not region_zones:
        region_zones = all_zones
    with zone_col:
        zone = st.selectbox("Agro-Ecological Zone", region_zones)

    ranges = artifacts.get("numeric_ranges", {})

    def numeric_input(label, key, default_step=0.1, min_value=None, max_value=None):
        info = ranges.get(key, {})
        default = float(info.get("median", 0.0))
        low = min_value if min_value is not None else float(info.get("min", -1_000_000))
        high = max_value if max_value is not None else float(info.get("max", 1_000_000))
        # Keep the widget's default inside its permitted range.
        default = min(max(default, low), high)
        return st.number_input(
            label,
            min_value=float(low),
            max_value=float(high),
            value=float(default),
            step=float(default_step),
            key=key,
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        rainfall = numeric_input("Rainfall (mm)", "Rainfall_mm", 1, 0)
        max_temp = numeric_input("Maximum temperature (°C)", "Max_Temp_C", 0.5)
    with col2:
        min_temp = numeric_input("Minimum temperature (°C)", "Min_Temp_C", 0.5)
        humidity = numeric_input("Humidity (%)", "Humidity_pct", 1, 0, 100)
    with col3:
        evapotranspiration = numeric_input(
            "Evapotranspiration (mm)", "Evapotranspiration_mm", 0.1, 0
        )
        soil_moisture = numeric_input(
            "Soil moisture (%)", "Soil_Moisture_pct", 1, 0, 100
        )

    submitted = st.form_submit_button(
        "Predict Drought Risk", type="primary", use_container_width=True
    )

if submitted:
    if max_temp < min_temp:
        st.error("Maximum temperature must be greater than or equal to minimum temperature.")
        st.stop()

    input_values = {
        "Region": region,
        "Agro_Ecological_Zone": zone,
        "Rainfall_mm": rainfall,
        "Max_Temp_C": max_temp,
        "Min_Temp_C": min_temp,
        "Humidity_pct": humidity,
        "Evapotranspiration_mm": evapotranspiration,
        "Soil_Moisture_pct": soil_moisture,
    }

    try:
        model_input = make_prediction_record(input_values, artifacts)
        probabilities = model.predict_proba(model_input)[0]
        class_codes = list(model.classes_)
        risk_labels = artifacts["risk_labels"]
        probability_by_risk = {
            risk_labels[int(code)]: float(probability)
            for code, probability in zip(class_codes, probabilities)
        }
        predicted_code = int(model.predict(model_input)[0])
        predicted_risk = risk_labels[predicted_code]
        crops, actions = get_recommendations(predicted_risk, zone, artifacts)

        st.divider()
        st.subheader("Prediction result")
        st.markdown(
            f"## {RISK_COLORS.get(predicted_risk, '🌾')} {predicted_risk}"
        )
        st.write(f"**Region:** {region}  |  **Agro-Ecological Zone:** {zone}")

        st.subheader("Prediction probabilities")
        probability_frame = pd.DataFrame(
            {
                "Drought risk": list(probability_by_risk.keys()),
                "Probability": list(probability_by_risk.values()),
            }
        )
        st.bar_chart(
            probability_frame.set_index("Drought risk"),
            y="Probability",
            y_min=0,
            y_max=1,
        )
        for risk, probability in probability_by_risk.items():
            st.write(f"**{risk}:** {probability:.1%}")

        st.subheader("Agricultural recommendations")
        recommendation_col, action_col = st.columns(2)
        with recommendation_col:
            st.markdown("**Recommended crops**")
            st.write(crops)
        with action_col:
            st.markdown("**Recommended actions**")
            st.write(actions)

        with st.expander("View submitted input values"):
            st.dataframe(pd.DataFrame([input_values]), use_container_width=True)

    except Exception as exc:
        st.exception(exc)

st.divider()
st.subheader("Model evaluation")
metrics = artifacts.get("metrics", [])
if metrics:
    metrics_df = pd.DataFrame(metrics)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
else:
    st.info("Evaluation metrics were not included in the model artifacts.")

st.caption(
    "Research/decision-support output only. SPI_3_Month in the training code "
    "is a rainfall z-score proxy, not an official Standardized Precipitation Index. "
    "Validate predictions with local agricultural and meteorological expertise."
)
