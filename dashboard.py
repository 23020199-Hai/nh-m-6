import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

# ======================
# PAGE CONFIG
# ======================

st.set_page_config(
    page_title="Smart Herd Guardian",
    page_icon="🐄",
    layout="wide"
)

# ======================
# BASE DIRECTORY
# ======================

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

# ======================
# LOAD MODEL
# ======================

model_path = os.path.join(
    BASE_DIR,
    "model",
    "behavior_model.pkl"
)

scaler_path = os.path.join(
    BASE_DIR,
    "model",
    "scaler.pkl"
)

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# ======================
# TITLE
# ======================

st.title("🐄 Smart Herd Guardian")
st.subheader("AI Livestock Monitoring System")

# ======================
# DATA FOLDER
# ======================

folder_path = os.path.join(
    BASE_DIR,
    "data"
)

files = os.listdir(folder_path)

csv_files = [
    f for f in files
    if f.endswith(".csv")
]

# ======================
# SIDEBAR
# ======================

st.sidebar.title("Dataset Manager")

selected_file = st.sidebar.selectbox(
    "Choose Dataset",
    csv_files
)

# ======================
# LOAD DATA
# ======================

file_path = os.path.join(
    folder_path,
    selected_file
)

df = pd.read_csv(file_path)

st.success(f"Loaded dataset: {selected_file}")

# ======================
# SELECT COW
# ======================

if "cow_num" in df.columns:

    cows = df["cow_num"].unique()

    selected_cow = st.sidebar.selectbox(
        "Select Cow ID",
        cows
    )

    df = df[
        df["cow_num"] == selected_cow
    ]

# ======================
# FEATURE ENGINEERING
# ======================

df["magnitude"] = np.sqrt(
    df["acc_x"]**2 +
    df["acc_y"]**2 +
    df["acc_z"]**2
)

# ======================
# FEATURES
# ======================

X = df[[
    "acc_x",
    "acc_y",
    "acc_z",
    "magnitude"
]]

# ======================
# SCALE
# ======================

X_scaled = scaler.transform(X)

# ======================
# AI PREDICTION
# ======================

predictions = model.predict(X_scaled)

df["predicted_behavior"] = predictions

# ======================
# METRICS
# ======================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Records",
        len(df)
    )

with col2:
    st.metric(
        "Behaviors",
        df["predicted_behavior"].nunique()
    )

with col3:
    st.metric(
        "AI Model",
        "Random Forest"
    )

# ======================
# TABS
# ======================

tab1, tab2, tab3 = st.tabs([
    "Dashboard",
    "Predictions",
    "Anomaly Detection"
])

# ======================
# TAB 1
# ======================

with tab1:

    st.subheader("Sensor Visualization")

    fig = px.line(
        df.head(500),
        y=["acc_x", "acc_y", "acc_z"],
        title="Accelerometer Signals"
    )
st.plotly_chart(
        fig,
        width="stretch"
    )

st.subheader("Dataset Preview")

st.dataframe(df.head(100))

# ======================
# TAB 2
# ======================

with tab2:

    st.subheader("AI Predictions")

    st.dataframe(
        df[[
            "acc_x",
            "acc_y",
            "acc_z",
            "predicted_behavior"
        ]].head(100)
    )

    behavior_counts = (
        df["predicted_behavior"]
        .value_counts()
        .reset_index()
    )

    behavior_counts.columns = [
        "Behavior",
        "Count"
    ]

    fig2 = px.bar(
        behavior_counts,
        x="Behavior",
        y="Count",
        title="Behavior Distribution"
    )

    st.plotly_chart(
        fig2,
        width="stretch"
    )

# ======================
# TAB 3
# ======================

with tab3:

    st.subheader("Anomaly Detection")

    df["movement"] = (
        abs(df["acc_x"]) +
        abs(df["acc_y"]) +
        abs(df["acc_z"])
    )

    abnormal = df[
        df["movement"] < 100
    ]

    st.metric(
        "Abnormal Records",
        len(abnormal)
    )

    if len(abnormal) > 0:

        st.warning(
            "Possible abnormal behavior detected!"
        )

        st.dataframe(
            abnormal.head(50)
        )