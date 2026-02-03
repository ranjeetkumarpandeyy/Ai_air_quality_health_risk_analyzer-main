import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import base64

def set_background(image_file):
    """
    Applies a custom background image and adds transparency to the main container
    """
    with open(image_file, "rb") as f:
        encoded_string = base64.b64encode(f.read()).decode()

    bg_css = f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background: url("data:image/png;base64,{encoded_string}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    .block-container {{
        background-color: rgba(255, 255, 255, 0.85);
        padding: 2rem;
        border-radius: 12px;
    }}
    </style>
    """
    st.markdown(bg_css, unsafe_allow_html=True)

# Page configuration must be the first Streamlit command
st.set_page_config(page_title="AQI ML Dashboard", layout="wide")

# Apply custom styling
if os.path.exists("data/raw/background.png"):
    set_background("data/raw/background.png")

st.title("🌍 AI-Based Air Quality Risk Prediction Dashboard")

# Data loading and preprocessing
df = pd.read_csv("data/processed/df_clean.csv", parse_dates=["date"])

# Load the trained machine learning model
model_path = "models/aqi_prediction_model.pkl"
if os.path.exists(model_path):
    model = joblib.load(model_path)
    st.success("ML Model Loaded Successfully")
else:
    st.warning("Model not found. Please run training first.")

# User interface sidebar for data filtering
st.sidebar.header("Filter Data")
city = st.sidebar.selectbox("Select City", df["city"].unique())
feature = st.sidebar.selectbox(
    "Select Feature",
    ["pm25", "pm10", "no2", "so2", "co", "o3", "temperature", "humidity", "wind_speed", "aqi"]
)

filtered_df = df[df["city"] == city]

# Visualization of AQI trends
st.subheader(f"AQI Trend Over Time — {city}")
fig_aqi, ax_aqi = plt.subplots(figsize=(10,4))
ax_aqi.plot(filtered_df["date"], filtered_df["aqi"], color="red")
ax_aqi.set_xlabel("Date")
ax_aqi.set_ylabel("AQI")
st.pyplot(fig_aqi)

# Visualization of specific pollutant or weather feature trends
st.subheader(f"{feature.upper()} Trend Over Time — {city}")
fig_feat, ax_feat = plt.subplots(figsize=(10,4))
ax_feat.plot(filtered_df["date"], filtered_df[feature], color="blue")
ax_feat.set_xlabel("Date")
ax_feat.set_ylabel(feature.upper())
st.pyplot(fig_feat)

# Statistical correlation analysis
st.subheader("Correlation Heatmap")
fig_corr, ax_corr = plt.subplots(figsize=(8,6))
sns.heatmap(filtered_df.corr(numeric_only=True), cmap="coolwarm", ax=ax_corr)
st.pyplot(fig_corr)

# Categorization logic for health risk levels
def get_risk(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy (Sensitive)"
    elif aqi <= 200:
        return "Unhealthy"
    else:
        return "Very Unhealthy"

# Process and display risk distribution
st.subheader("AQI Risk Level Distribution")
filtered_df["risk_level"] = filtered_df["aqi"].apply(get_risk)
risk_counts = filtered_df["risk_level"].value_counts()
st.bar_chart(risk_counts)

# Interactive ML prediction interface
st.subheader("🔮 AQI Prediction Simulator (Machine Learning)")

pm25 = st.slider("PM25", 0, 300, 80)
pm10 = st.slider("PM10", 0, 400, 120)
no2 = st.slider("NO2", 0, 200, 50)
so2 = st.slider("SO2", 0, 100, 20)
co = st.slider("CO", 0, 10, 2)
o3 = st.slider("O3", 0, 200, 60)
temperature = st.slider("Temperature (°C)", -10, 50, 25)
humidity = st.slider("Humidity (%)", 0, 100, 60)
wind_speed = st.slider("Wind Speed", 0, 50, 10)
pm25_7d_avg = st.slider("PM25 7-Day Avg", 0, 300, 90)

# Prepare feature set for model prediction
input_data = pd.DataFrame([{
    "pm25": pm25,
    "pm10": pm10,
    "no2": no2,
    "so2": so2,
    "co": co,
    "o3": o3,
    "temperature": temperature,
    "humidity": humidity,
    "wind_speed": wind_speed,
    "pm25_7d_avg": pm25_7d_avg
}])

if os.path.exists(model_path):
    prediction = model.predict(input_data)[0]
    st.metric("Predicted AQI", round(prediction, 2))
    st.write("Risk Level:", get_risk(prediction))

# Detailed raw data view
st.subheader("Filtered Data Preview")
st.dataframe(filtered_df.head(20))