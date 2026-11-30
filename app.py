# -*- coding: utf-8 -*-
"""Professional six-section Streamlit dashboard for drought risk prediction.

Required model artifacts (created by the training notebook):
    outputs/drought_model.pkl
    outputs/model_artifacts.json

Run: streamlit run app.py
"""
import json
import os
import re
import html
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Drought Intelligence | Risk & Crop Advisory",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Theme -----------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #080d0b; color: #edf4ef; }
[data-testid="stSidebar"] { background: #0d1712; border-right: 1px solid #1c3025; }
[data-testid="stSidebar"] * { color: #e7f1e9; }
h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -0.03em; }
.hero {
  padding: 1.5rem 1.7rem; border: 1px solid #234331; border-radius: 18px;
  background: linear-gradient(120deg, #10251a 0%, #0b1510 65%, #17261a 100%);
  margin-bottom: 1.2rem;
}
.hero-kicker { color:#62d98c; text-transform:uppercase; font-size:.76rem;
  letter-spacing:.15em; font-weight:700; }
.hero h1 { margin:.35rem 0 .35rem 0; font-size:2.05rem; color:#f4faf5; }
.hero p { margin:0; color:#b5c9ba; }
.section-label { color:#6cdd95; font-size:.76rem; font-weight:700;
  letter-spacing:.13em; text-transform:uppercase; }
.metric-card {
  background: #101b15; border:1px solid #213a2a; border-radius:14px;
  padding: 1rem 1.1rem; min-height:112px;
}
.metric-label { color:#9eb5a4; font-size:.82rem; }
.metric-value { color:#f4faf5; font-family:'Manrope'; font-size:1.8rem;
  font-weight:800; margin-top:.25rem; }
.metric-note { color:#6cdd95; font-size:.76rem; margin-top:.1rem; }
div[data-testid="stMetric"] { background:#101b15; border:1px solid #213a2a;
  border-radius:14px; padding:14px 16px; }
div[data-testid="stMetricLabel"] { color:#a8bdad; }
div[data-testid="stMetricValue"] { color:#f5faf6; }
.stButton > button[kind="primary"] { background:#0caa58; border:0; color:white;
  border-radius:10px; font-weight:700; }
.stButton > button { border-radius:10px; }
div[data-testid="stDataFrame"] { border:1px solid #213a2a; border-radius:12px; }
div[data-testid="stFileUploader"] { background:#101b15; border:1px dashed #31563d;
  border-radius:12px; padding:10px; }
hr { border-color:#203329; }
.small-muted { color:#9eb5a4; font-size:.86rem; }
</style>
""", unsafe_allow_html=True)

RISK_COLORS = {
    "No Drought": "#22a65b",
    "Moderate Drought": "#e6b93f",
    "Severe Drought": "#e05252",
}
RISK_ICONS = {"No Drought": "🟢", "Moderate Drought": "🟡", "Severe Drought": "🔴"}
FEATURE_HELP = {
    "Rainfall_mm": ("Rainfall (mm)", "Total rainfall for the period."),
    "Max_Temp_C": ("Maximum temperature (°C)", "Average daily maximum temperature."),
    "Min_Temp_C": ("Minimum temperature (°C)", "Average daily minimum temperature."),
    "Humidity_pct": ("Relative humidity (%)", "Average relative humidity."),
    "Evapotranspiration_mm": ("Evapotranspiration (mm/day)", "Water lost from soil and plants."),
    "Soil_Moisture_pct": ("Soil moisture (%)", "Volumetric soil moisture."),
}
BASE_INPUTS = list(FEATURE_HELP.keys())
SKIP_DIRS = {".git", "__pycache__", ".streamlit", "venv", ".venv", "node_modules"}
APP_DIR = os.path.dirname(os.path.abspath(__file__))

def all_repo_files():
    found = []
    for root, dirs, files in os.walk(APP_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            found.append(os.path.relpath(os.path.join(root, name), APP_DIR))
    return sorted(found)

def find_file(name, prefix=None, extensions=()):
    files = all_repo_files()
    exact = [f for f in files if os.path.basename(f) == name]
    if exact:
        return os.path.join(APP_DIR, sorted(exact, key=len)[0])
    if prefix:
        similar = [f for f in files if os.path.basename(f).lower().startswith(prefix.lower())
                   and f.lower().endswith(extensions or (os.path.splitext(name)[1],))]
        if similar:
            return os.path.join(APP_DIR, similar[0])
    if extensions:
        candidates = [f for f in files if f.lower().endswith(extensions)]
        if len(candidates) == 1:
            return os.path.join(APP_DIR, candidates[0])
    return None

@st.cache_resource
def load_model_and_artifacts():
    model_path = find_file("drought_model.pkl", "drought_model", (".pkl", ".joblib"))
    artifacts_path = find_file("model_artifacts.json", "model_artifacts", (".json",))
    if not model_path or not artifacts_path:
        return None, None, model_path, artifacts_path
    model = joblib.load(model_path)
    with open(artifacts_path, "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    return model, artifacts, model_path, artifacts_path

try:
    model, artifacts, model_path, artifacts_path = load_model_and_artifacts()
except Exception as exc:
    st.error(f"Model loading failed: {type(exc).__name__}: {exc}")
    st.info("Check that the scikit-learn and XGBoost versions match the versions used when the model was trained.")
    st.stop()

if model is None or artifacts is None:
    missing = []
    if model_path is None: missing.append("drought_model.pkl")
    if artifacts_path is None: missing.append("model_artifacts.json")
    st.error("Required model artifact(s) not found: " + ", ".join(missing))
    st.warning("Upload both files to an `outputs/` folder in the GitHub repository (or place them beside app.py).")
    with st.expander("Files currently visible to this app"):
        st.code("\n".join(all_repo_files()) or "(no files found)")
    st.stop()

# Artifacts are deliberately used as the source of truth for model options and ranges.
RISK_ORDER = artifacts["risk_labels"]
ALL_FEATURES = artifacts["all_features"]
NUMERIC_RANGES = artifacts["numeric_ranges"]
SPI_REF = artifacts["spi_reference"]
ZONES_BY_REGION = artifacts["zones_by_region"]
REGIONS = artifacts["categorical_options"]["Region"]
ALL_ZONES = artifacts["categorical_options"]["Agro_Ecological_Zone"]
METRICS = pd.DataFrame(artifacts.get("metrics", []))
BEST_NAME = artifacts.get("best_model_name", "Configured model")
best_row = next((m for m in artifacts.get("metrics", []) if m.get("Model") == BEST_NAME), {})

def add_derived_features(frame):
    frame = frame.copy()
    frame["Mean_Temp_C"] = (frame["Max_Temp_C"] + frame["Min_Temp_C"]) / 2
    frame["Temperature_Range_C"] = frame["Max_Temp_C"] - frame["Min_Temp_C"]
    median = float(SPI_REF["rain_median"])
    mean = float(SPI_REF["rain_mean"])
    std = float(SPI_REF["rain_std"])
    frame["Rainfall_Anomaly_pct"] = ((frame["Rainfall_mm"] - median) / median * 100) if median else 0
    if "SPI_3_Month" not in frame.columns:
        frame["SPI_3_Month"] = ((frame["Rainfall_mm"] - mean) / std) if std else 0
    return frame

def predict(frame):
    full = add_derived_features(frame)
    missing = [c for c in ALL_FEATURES if c not in full.columns]
    if missing:
        raise ValueError("The input is missing model features: " + ", ".join(missing))
    proba = model.predict_proba(full[ALL_FEATURES])
    out = full.copy()
    out["Predicted_Risk"] = [RISK_ORDER[i] for i in proba.argmax(axis=1)]
    for i, risk in enumerate(RISK_ORDER):
        out[f"Prob_{risk}"] = proba[:, i].round(4)
    return out

def recommend(risk_label, zone):
    crops = artifacts.get("crops_by_zone_risk", {}).get(
        f"{zone}|{risk_label}", artifacts.get("crops_by_risk", {}).get(risk_label, "-"))
    actions = artifacts.get("actions_by_risk", {}).get(risk_label, "-")
    return crops, actions

def split_items(value):
    if isinstance(value, (list, tuple, set)):
        items = [str(x).strip() for x in value]
    else:
        items = re.split(r"[,;\\n]+", str(value))
        items = [x.strip(" •-*\\t") for x in items]
    return [x for x in items if x and x != "-"]

def plotly_theme(fig, height=330):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dce9df", family="DM Sans"),
        margin=dict(l=18, r=18, t=45, b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#203329", zerolinecolor="#203329")
    fig.update_yaxes(gridcolor="#203329", zerolinecolor="#203329")
    return fig

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{html.escape(str(label))}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div>'
        f'<div class="metric-note">{html.escape(str(note))}</div></div>',
        unsafe_allow_html=True)

def hero(section, title, subtitle):
    st.markdown(f'<div class="hero"><div class="hero-kicker">{html.escape(section)}</div>'
                f'<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)

def input_number(col, key_prefix=""):
    label, help_text = FEATURE_HELP[col]
    r = NUMERIC_RANGES[col]
    low, high = float(r["min"]), float(r["max"])
    pad = (high - low) * 0.25 if high > low else 1.0
    return st.number_input(
        label, min_value=float(round(low-pad, 2)), max_value=float(round(high+pad, 2)),
        value=float(round(float(r["median"]), 2)),
        help=f"{help_text} Training data range: {low:.1f}–{high:.1f}",
        key=f"{key_prefix}{col}")

def render_prediction_result(result, zone):
    risk = result["Predicted_Risk"]
    crops, actions = recommend(risk, zone)
    color = RISK_COLORS.get(risk, "#6b8f78")
    st.markdown(
        f'<div style="padding:18px;border-radius:14px;background:{color};color:#fff;'
        f'text-align:center;font-size:25px;font-weight:800;margin:.5rem 0 1rem 0">'
        f'{RISK_ICONS.get(risk, "🌾")} {html.escape(str(risk))}</div>',
        unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        prob_df = pd.DataFrame({"Risk": RISK_ORDER,
                                "Probability": [float(result[f"Prob_{r}"]) for r in RISK_ORDER]})
        fig = px.bar(prob_df, x="Risk", y="Probability", color="Risk",
                     color_discrete_map=RISK_COLORS, title="Model confidence by risk class")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(plotly_theme(fig, 300), use_container_width=True)
    with c2:
        st.subheader("🌱 Crop recommendation")
        st.write(crops)
        st.subheader("🛠️ Agricultural actions")
        st.write(actions)
    with st.expander("View derived features used by the model"):
        st.json({
            "Mean temperature (°C)": round(float(result["Mean_Temp_C"]), 2),
            "Temperature range (°C)": round(float(result["Temperature_Range_C"]), 2),
            "Rainfall anomaly (%)": round(float(result["Rainfall_Anomaly_pct"]), 1),
            "SPI_3_Month (training-data rainfall z-score proxy)": round(float(result["SPI_3_Month"]), 2),
        })
    out_of_range = [FEATURE_HELP[c][0] for c in BASE_INPUTS
                    if not (NUMERIC_RANGES[c]["min"] <= float(result[c]) <= NUMERIC_RANGES[c]["max"])]
    if out_of_range:
        st.warning("Some inputs are outside the training data range; predictions may be less reliable: "
                   + ", ".join(out_of_range))

# ------------------------------ Navigation -----------------------------------
NAV = [
    "01  Overview Dashboard",
    "02  Drought Prediction",
    "03  Crop Recommendation",
    "04  Agricultural Actions",
    "05  Model Performance",
]
with st.sidebar:
    st.markdown("## 🌾 Drought Intelligence")
    st.caption("Risk prediction & crop advisory")
    page = st.radio("MAIN MENU", NAV, label_visibility="visible")
    st.divider()
    st.markdown("**MODEL STATUS**")
    st.markdown(f"**{BEST_NAME}**")
    if best_row:
        st.caption(f"Test accuracy: {float(best_row.get('Accuracy', 0)):.3f}")
        st.caption(f"Test macro F1: {float(best_row.get('Macro F1', 0)):.3f}")
    st.divider()
    st.caption("SPI_3_Month is a rainfall z-score proxy computed from training data, not the official SPI.")
    st.caption("Predictions are decision-support estimates, not a substitute for local agronomic advice.")

# --------------------------- 01 Overview -------------------------------------
if page == NAV[0]:
    hero("01 / Overview", "Drought Risk Overview", "A decision-support workspace for climate conditions, drought risk and crop planning.")
    m1, m2, m3, m4 = st.columns(4)
    metric_card("Selected model", BEST_NAME, "Best model in training artifacts")
    metric_card("Test accuracy", f"{float(best_row.get('Accuracy', 0)):.3f}" if best_row else "N/A",
                "Evaluation metric from saved artifacts")
    metric_card("Test macro F1", f"{float(best_row.get('Macro F1', 0)):.3f}" if best_row else "N/A",
                "Class-balanced performance metric")
    metric_card("Risk classes", len(RISK_ORDER), "Configured prediction classes")
    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Model comparison snapshot")
        if not METRICS.empty and "Model" in METRICS.columns:
            metric_col = "Macro F1" if "Macro F1" in METRICS.columns else (
                "Accuracy" if "Accuracy" in METRICS.columns else None)
            if metric_col:
                fig = px.bar(METRICS, x="Model", y=metric_col, color="Model",
                             title=f"{metric_col} by model", hover_data=list(METRICS.columns))
                st.plotly_chart(plotly_theme(fig, 350), use_container_width=True)
            else:
                st.info("Model metrics are available, but no Macro F1 or Accuracy column was found.")
        else:
            st.info("Model comparison metrics are not included in the saved artifacts.")
    with right:
        st.subheader("Drought risk classes")
        class_df = pd.DataFrame({"Risk class": RISK_ORDER,
                                 "Class meaning": ["No drought", "Moderate drought", "Severe drought"][:len(RISK_ORDER)]})
        fig = go.Figure()
        for i, row in class_df.iterrows():
            fig.add_trace(go.Scatter(x=[i], y=[0], mode="markers+text",
                                     marker=dict(size=34, color=RISK_COLORS.get(row["Risk class"], "#8aa")),
                                     text=[row["Risk class"]], textposition="bottom center",
                                     hovertemplate="%{text}<extra></extra>", showlegend=False))
        fig.update_xaxes(visible=False, range=[-0.6, len(class_df)-0.4])
        fig.update_yaxes(visible=False, range=[-0.8, 0.8])
        fig.update_layout(title="Explore risk categories", height=300)
        st.plotly_chart(plotly_theme(fig, 300), use_container_width=True)
    st.info("No live regional observations or historical records are bundled with this app. Use Drought Prediction to estimate risk for a specific location.")

# --------------------------- 02 Prediction -----------------------------------
elif page == NAV[1]:
    hero("02 / Prediction", "Drought Prediction", "Enter location, climate and soil conditions to estimate drought risk.")
    with st.form("single_prediction_form"):
        loc, climate, soil = st.columns(3)
        with loc:
            st.subheader("📍 Location")
            region = st.selectbox("Region", REGIONS)
            zone_options = ZONES_BY_REGION.get(region, ALL_ZONES)
            zone = st.selectbox("Agro-ecological zone", zone_options)
        values = {}
        with climate:
            st.subheader("🌦️ Climate")
            for col in ["Rainfall_mm", "Max_Temp_C", "Min_Temp_C"]:
                values[col] = input_number(col, "single_")
        with soil:
            st.subheader("💧 Water & soil")
            for col in ["Humidity_pct", "Evapotranspiration_mm", "Soil_Moisture_pct"]:
                values[col] = input_number(col, "single_")
        submitted = st.form_submit_button("Run drought prediction", type="primary", use_container_width=True)
    if values["Max_Temp_C"] < values["Min_Temp_C"]:
        st.warning("Maximum temperature is lower than minimum temperature. Please check the values.")
    elif submitted:
        try:
            record = pd.DataFrame([{"Region": region, "Agro_Ecological_Zone": zone, **values}])
            result = predict(record).iloc[0]
            st.session_state["last_prediction"] = result.to_dict()
            st.session_state["last_zone"] = zone
            st.divider()
            st.subheader("Prediction result")
            render_prediction_result(result, zone)
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
    elif "last_prediction" in st.session_state:
        st.divider()
        st.subheader("Most recent prediction")
        render_prediction_result(pd.Series(st.session_state["last_prediction"]), st.session_state.get("last_zone", ALL_ZONES[0]))
    else:
        st.caption("The prediction result and interactive probability chart will appear here after you run a prediction.")

# --------------------------- 03 Crop Recommendation --------------------------
elif page == NAV[2]:
    hero("03 / Crop Advisory", "Crop Recommendation", "Review the crop suggestions stored in your model artifacts for a selected drought class and agro-ecological zone.")
    c1, c2 = st.columns(2)
    with c1:
        risk_choice = st.selectbox("Predicted drought-risk class", RISK_ORDER, key="crop_risk")
    with c2:
        region = st.selectbox("Region", REGIONS, key="crop_region")
        zone = st.selectbox("Agro-ecological zone", ZONES_BY_REGION.get(region, ALL_ZONES), key="crop_zone")
    crops, _ = recommend(risk_choice, zone)
    crop_items = split_items(crops)
    st.subheader("Recommended crops")
    if crops == "-" or not crop_items:
        st.info("No crop recommendation is configured for this risk class and zone in model_artifacts.json.")
    else:
        cards = st.columns(min(3, len(crop_items)))
        for i, crop in enumerate(crop_items):
            with cards[i % len(cards)]:
                st.markdown(f"""<div class="metric-card" style="min-height:100px">
                <div class="metric-label">CROP OPTION {i+1:02d}</div>
                <div style="font-family:Manrope;font-size:1.15rem;font-weight:800;margin-top:.6rem">{html.escape(crop)}</div>
                <div class="metric-note">From saved model recommendations</div></div>""", unsafe_allow_html=True)
        # Interactive selector visual: markers are intentionally equal-sized; no suitability scores are fabricated.
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(1, len(crop_items)+1)), y=[1]*len(crop_items),
            mode="markers+text", marker=dict(size=25, color="#28b66b"),
            text=crop_items, textposition="bottom center",
            customdata=crop_items,
            hovertemplate="<b>%{customdata}</b><br>Recommendation option<extra></extra>",
            showlegend=False))
        fig.update_xaxes(visible=False, range=[0, len(crop_items)+1])
        fig.update_yaxes(visible=False, range=[0.5, 1.7])
        fig.update_layout(title="Explore crop options · hover over a marker", height=250)
        st.plotly_chart(plotly_theme(fig, 250), use_container_width=True)
    st.caption("Crop options are displayed as provided by the training artifacts. The app does not assign crop-yield or suitability scores unless those values exist in the source artifacts.")

# --------------------------- 04 Agricultural Actions -------------------------
elif page == NAV[3]:
    hero("04 / Agricultural Actions", "Drought Prevention & Mitigation", "Review the action guidance linked to each predicted drought-risk class.")
    risk_choice = st.selectbox("Select drought-risk class", RISK_ORDER, key="actions_risk")
    actions = artifacts.get("actions_by_risk", {}).get(risk_choice, "-")
    action_items = split_items(actions)
    st.subheader(f"Guidance for {risk_choice}")
    if not action_items:
        st.info("No action guidance is configured for this risk class in model_artifacts.json.")
    else:
        for i, action in enumerate(action_items, 1):
            st.markdown(f"""<div class="metric-card" style="margin-bottom:10px;min-height:unset">
            <span style="color:#6cdd95;font-weight:800;font-size:1.1rem">{i:02d}</span>
            <span style="font-weight:600;margin-left:12px">{html.escape(action)}</span></div>""", unsafe_allow_html=True)
        # Interactive step diagram; positions represent sequence only, not measured impact.
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(1, len(action_items)+1)), y=[0]*len(action_items),
            mode="markers+text", marker=dict(size=30, color="#22a65b"),
            text=[str(i) for i in range(1, len(action_items)+1)],
            textposition="middle center", textfont=dict(color="white"),
            customdata=action_items,
            hovertemplate="<b>Action %{x}</b><br>%{customdata}<extra></extra>",
            showlegend=False))
        fig.update_xaxes(title="Guidance sequence", tickmode="linear", dtick=1, range=[0, len(action_items)+1])
        fig.update_yaxes(visible=False, range=[-0.8, 0.8])
        fig.update_layout(title="Interactive action pathway · hover over each step", height=250)
        st.plotly_chart(plotly_theme(fig, 250), use_container_width=True)
    st.caption("These recommendations are taken from your saved model artifacts. Adapt them to local soil, water availability and extension guidance.")

# --------------------------- 05 Model Performance ----------------------------
elif page == NAV[4]:
    hero("05 / Model Evaluation", "Model Performance", "Inspect the saved test-set metrics, baseline comparison and available model diagnostic plots.")
    if not METRICS.empty:
        st.subheader("Model comparison · test set")
        st.dataframe(METRICS.style.format(precision=4), use_container_width=True, hide_index=True)
        numeric_metrics = [c for c in ["Accuracy", "Balanced Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "CV Macro F1"] if c in METRICS.columns]
        if numeric_metrics and "Model" in METRICS.columns:
            selected_metric = st.selectbox("Metric to visualize", numeric_metrics, index=numeric_metrics.index("Macro F1") if "Macro F1" in numeric_metrics else 0)
            fig = px.bar(METRICS, x="Model", y=selected_metric, color="Model",
                         title=f"{selected_metric} comparison", hover_data=numeric_metrics)
            st.plotly_chart(plotly_theme(fig, 360), use_container_width=True)
    else:
        st.info("Model metrics are not present in model_artifacts.json.")
    st.subheader("Baseline: rainfall-only rule")
    baseline = artifacts.get("baseline_rainfall_only")
    if baseline:
        st.dataframe(pd.DataFrame([baseline]), use_container_width=True, hide_index=True)
    else:
        st.caption("No rainfall-only baseline was saved in the artifacts.")
    st.subheader("Unseen-location check")
    loc = pd.DataFrame(artifacts.get("unseen_location_check", []))
    if not loc.empty:
        st.dataframe(loc, use_container_width=True, hide_index=True)
    else:
        st.caption("No unseen-location evaluation was saved in the artifacts.")
    image_specs = [
        ("01_class_distribution.png", "Class distribution"),
        ("02_rainfall_by_risk.png", "Rainfall by risk class"),
        ("04_model_comparison.png", "Model comparison"),
        ("05_confusion_matrices.png", "Confusion matrices"),
        ("06_feature_importance.png", "Feature importance"),
        ("03_correlation_heatmap.png", "Correlation heatmap"),
    ]
    found = [(find_file(filename), caption) for filename, caption in image_specs if find_file(filename)]
    if found:
        st.subheader("Training diagnostic images")
        st.caption("Hover and zoom are available for the interactive metric charts above. These saved training plots are shown as source images.")
        cols = st.columns(2)
        for i, (path, caption) in enumerate(found):
            cols[i % 2].image(path, caption=caption, use_container_width=True)
    st.warning("Your earlier dashboard showed perfect test scores. Verify there is no target leakage, duplicate overlap, or train/test contamination before reporting these results as final research findings.")
