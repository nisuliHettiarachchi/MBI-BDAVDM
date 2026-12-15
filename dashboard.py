from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from model import evaluate_models_cv, fit_and_score

st.set_page_config(page_title="SmartCare Health Dashboard", layout="wide")


@st.cache_data
def load_data(csv_path: str | None = None) -> pd.DataFrame:
    resolved_path = (
        Path(csv_path)
        if csv_path is not None
        else Path(__file__).resolve().parent / "smartwatch_health_data.csv"
    )
    df = pd.read_csv(resolved_path).drop_duplicates().copy()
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


@st.cache_data
def get_scored_and_cv(base_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scored_df, imp_df = fit_and_score(base_df)
    cv_df = evaluate_models_cv(base_df, n_splits=5)
    return scored_df, imp_df, cv_df


df = load_data()
scored_df, imp_df, cv_df = get_scored_and_cv(df)

st.title("SmartCare Smartwatch Health Monitoring (Ages 50+)")
st.caption("Interactive dashboard built with Python & Streamlit")
st.caption("Nisuli Hettiarachchi | 270822519")
st.caption("MBI806B Assessment 2")

# Sidebar interactive filters
st.sidebar.header("Interactive Filters")
age_options = [str(x) for x in scored_df["AgeGroup"].dropna().unique()]
selected_ages = st.sidebar.multiselect("Age Group", age_options, default=age_options)
selected_genders = st.sidebar.multiselect(
    "Gender",
    sorted(scored_df["Gender"].unique()),
    default=sorted(scored_df["Gender"].unique()),
)
fall_filter = st.sidebar.selectbox(
    "Fall Alerts", ["All", "Fall Alert = 1 Only", "No Fall Alert (0)"]
)
risk_options = [str(x) for x in scored_df["RiskTier"].dropna().unique()]
selected_risks = st.sidebar.multiselect(
    "Model Risk Tier", risk_options, default=risk_options
)

filtered = scored_df[
    scored_df["AgeGroup"].astype(str).isin(selected_ages)
    & scored_df["Gender"].isin(selected_genders)
    & scored_df["RiskTier"].astype(str).isin(selected_risks)
].copy()
if fall_filter == "Fall Alert = 1 Only":
    filtered = filtered[filtered["FallAlerts"] == 1]
elif fall_filter == "No Fall Alert (0)":
    filtered = filtered[filtered["FallAlerts"] == 0]

# Top KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients Shown", len(filtered))
c2.metric(
    "Avg Weekly Health Score",
    f"{filtered['WeeklyHealthScore'].mean():.1f}" if len(filtered) else "N/A",
)
c3.metric(
    "Avg Daily Steps",
    f"{filtered['DailyStepCount'].mean():,.0f}" if len(filtered) else "N/A",
)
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
    st.plotly_chart(fig_donut, width="stretch")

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
    st.plotly_chart(fig_bar, width="stretch")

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
    st.plotly_chart(fig_heat, width="stretch")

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
    st.plotly_chart(fig_line, width="stretch")

# Row 3: Predictive Risk Model Section
st.subheader("Fall-Alert Risk Model (5-Fold Stratified Out-of-Fold CV)")
st.caption(
    "Exploratory risk scoring on n = 50 (5 fall alerts); interpret probabilities alongside clinical review."
)
col_m1, col_m2 = st.columns(2)
with col_m1:
    fig_imp = px.bar(
        imp_df.head(8).sort_values("Importance", ascending=True),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top Features Driving Fall-Alert Risk Score",
    )
    st.plotly_chart(fig_imp, width="stretch")

with col_m2:
    top_risk = filtered.sort_values("FallRiskProb", ascending=False).head(12)
    fig_prob = px.bar(
        top_risk,
        x="PatientID",
        y="FallRiskProb",
        color="RiskTier",
        title="Top Patients by Predicted Fall Risk Probability",
    )
    st.plotly_chart(fig_prob, width="stretch")

st.dataframe(cv_df, width="stretch")

st.subheader("Filtered Patient Records")
st.dataframe(filtered, width="stretch")