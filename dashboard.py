from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="SmartCare Health Dashboard", layout="wide")


@st.cache_data
def load_data(csv_path: str = "smartwatch_health_data.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path).drop_duplicates().copy()
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[49, 59, 69, 79],
        labels=["50–59", "60–69", "70–79"],
    )
    df["HealthTier"] = pd.cut(
        df["WeeklyHealthScore"],
        bins=[-1, 69, 84, 100],
        labels=["Needs Attention (<70)", "Moderate (70–84)", "Good (85–100)"],
    )
    return df.sort_values("PatientID").reset_index(drop=True)


df = load_data()

st.title("SmartCare Smartwatch Health Monitoring (Ages 50+)")
st.caption("Interactive dashboard built with Python & Streamlit for MBI806B Task 1")

# Sidebar interactive filters
st.sidebar.header("Interactive Filters")
age_options = [str(x) for x in df["AgeGroup"].dropna().unique()]
selected_ages = st.sidebar.multiselect("Age Group", age_options, default=age_options)
selected_genders = st.sidebar.multiselect(
    "Gender", sorted(df["Gender"].unique()), default=sorted(df["Gender"].unique())
)
fall_filter = st.sidebar.selectbox("Fall Alerts", ["All", "Fall Alert = 1 Only", "No Fall Alert (0)"])

filtered = df[
    df["AgeGroup"].astype(str).isin(selected_ages) & df["Gender"].isin(selected_genders)
].copy()
if fall_filter == "Fall Alert = 1 Only":
    filtered = filtered[filtered["FallAlerts"] == 1]
elif fall_filter == "No Fall Alert (0)":
    filtered = filtered[filtered["FallAlerts"] == 0]

# Top KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients Shown", len(filtered))
c2.metric("Avg Weekly Health Score", f"{filtered['WeeklyHealthScore'].mean():.1f}" if len(filtered) else "N/A")
c3.metric("Avg Daily Steps", f"{filtered['DailyStepCount'].mean():,.0f}" if len(filtered) else "N/A")
c4.metric("Fall Alerts", int(filtered["FallAlerts"].sum()) if len(filtered) else 0)

if filtered.empty:
    st.warning("No records match the current filter selection.")
    st.stop()

# Row 1: Donut chart & Bar chart
col_l, col_r = st.columns(2)
with col_l:
    tier_df = filtered["HealthTier"].value_counts().reset_index()
    tier_df.columns = ["HealthTier", "Count"]
    fig_donut = px.pie(
        tier_df,
        names="HealthTier",
        values="Count",
        hole=0.45,
        title="Weekly Health Score Tiers",
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col_r:
    bar_df = (
        filtered.groupby(["AgeGroup", "Gender"], observed=False)["WeeklyHealthScore"]
        .mean()
        .reset_index()
    )
    fig_bar = px.bar(
        bar_df,
        x="AgeGroup",
        y="WeeklyHealthScore",
        color="Gender",
        barmode="group",
        title="Mean Weekly Health Score by Age Group & Gender",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Row 2: Correlation heatmap & Line trend
col_h, col_t = st.columns(2)
with col_h:
    corr_cols = [
        "Age",
        "DailyStepCount",
        "HeartRate_Avg",
        "SleepDuration_Hours",
        "SleepQualityScore",
        "StressIndex",
        "CalorieBurn",
        "WeeklyHealthScore",
    ]
    corr = filtered[corr_cols].corr().round(2)
    fig_heat = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-0.6,
        zmax=0.6,
        title="Correlation Heatmap",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with col_t:
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=filtered["PatientID"],
            y=filtered["WeeklyHealthScore"],
            mode="lines+markers",
            name="Weekly Health Score",
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=filtered["PatientID"],
            y=filtered["StressIndex"],
            mode="lines+markers",
            name="Stress Index",
        )
    )
    fig_line.update_layout(
        title="Health Score & Stress Index Across Filtered Patients",
        xaxis_title="PatientID",
        yaxis_title="Score / Index (0–100)",
    )
    st.plotly_chart(fig_line, use_container_width=True)

st.subheader("Filtered Patient Records")
st.dataframe(filtered, use_container_width=True)