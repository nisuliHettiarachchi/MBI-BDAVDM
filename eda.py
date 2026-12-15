from pathlib import Path
import numpy as np
import pandas as pd


def load_data(csv_path: str = "smartwatch_health_data.csv") -> pd.DataFrame:
    """Load the SmartCare smartwatch dataset and enforce basic types."""
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().copy()

    numeric_cols = [
        "Age",
        "DailyStepCount",
        "HeartRate_Min",
        "HeartRate_Max",
        "HeartRate_Avg",
        "SleepDuration_Hours",
        "SleepQualityScore",
        "StressIndex",
        "FallAlerts",
        "CalorieBurn",
        "WeeklyHealthScore",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def run_data_quality_checks(df: pd.DataFrame) -> None:
    """Check missing values, domain ranges, heart rate ordering, and IQR outliers."""
    print("=== 1. DATA QUALITY & PREPROCESSING CHECKS ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Unique PatientIDs: {df['PatientID'].nunique()} / {len(df)}")
    print("Missing values per column:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "  None (0 missing values)")

    # Domain & physiological consistency checks
    invalid_hr = df[
        (df["HeartRate_Min"] > df["HeartRate_Avg"])
        | (df["HeartRate_Avg"] > df["HeartRate_Max"])
    ]
    out_of_bounds = df[
        (df["Age"] < 50)
        | (df["SleepQualityScore"] < 0)
        | (df["SleepQualityScore"] > 100)
        | (df["StressIndex"] < 0)
        | (df["StressIndex"] > 100)
        | (~df["FallAlerts"].isin([0, 1]))
    ]
    print(f"Heart rate ordering anomalies (Min > Avg or Avg > Max): {len(invalid_hr)}")
    print(f"Out-of-bounds records: {len(out_of_bounds)}")

    # IQR outlier count on continuous metrics
    num_cols = [
        "Age",
        "DailyStepCount",
        "HeartRate_Min",
        "HeartRate_Max",
        "HeartRate_Avg",
        "SleepDuration_Hours",
        "SleepQualityScore",
        "StressIndex",
        "CalorieBurn",
        "WeeklyHealthScore",
    ]
    iqr_outliers = {}
    for col in num_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_outliers[col] = int(((df[col] < low) | (df[col] > high)).sum())
    print("IQR outlier counts (1.5 * IQR rule):", iqr_outliers)


def add_derived_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Create active age brackets and health score risk tiers for EDA."""
    out = df.copy()
    out["AgeGroup"] = pd.cut(
        out["Age"],
        bins=[49, 59, 69, 79],
        labels=["50–59", "60–69", "70–79"],
    )
    out["HealthTier"] = pd.cut(
        out["WeeklyHealthScore"],
        bins=[-1, 69, 84, 100],
        labels=["Needs Attention (<70)", "Moderate (70–84)", "Good (85–100)"],
    )
    return out


def run_eda_summaries(df: pd.DataFrame, out_dir: Path) -> None:
    """Print and save descriptive statistics, group breakdowns, crosstabs, and correlations."""
    num_cols = [
        "Age",
        "DailyStepCount",
        "HeartRate_Min",
        "HeartRate_Max",
        "HeartRate_Avg",
        "SleepDuration_Hours",
        "SleepQualityScore",
        "StressIndex",
        "FallAlerts",
        "CalorieBurn",
        "WeeklyHealthScore",
    ]

    print("\n=== 2. DESCRIPTIVE STATISTICS ===")
    desc = df[num_cols].agg(["count", "mean", "median", "std", "min", "max"]).T.round(2)
    print(desc.to_string())
    desc.to_csv(out_dir / "eda_descriptive_stats.csv")

    print("\n=== 3. GENDER, AGE GROUP & FALL ALERT BREAKDOWN ===")
    print("Gender counts:\n", df["Gender"].value_counts().to_string())
    print("\nAgeGroup counts:\n", df["AgeGroup"].value_counts().sort_index().to_string())
    print("\nHealthTier counts:\n", df["HealthTier"].value_counts().sort_index().to_string())
    print("\nFallAlerts counts:\n", df["FallAlerts"].value_counts().to_string())

    fall_by_age = pd.crosstab(
        df["AgeGroup"],
        df["FallAlerts"],
        rownames=["AgeGroup"],
        colnames=["FallAlerts"],
        margins=True,
    )
    print("\nFallAlerts by AgeGroup:\n", fall_by_age.to_string())
    fall_by_age.to_csv(out_dir / "eda_fall_alerts_by_age_group.csv")

    fall_by_gender = pd.crosstab(
        df["Gender"],
        df["FallAlerts"],
        rownames=["Gender"],
        colnames=["FallAlerts"],
        margins=True,
    )
    print("\nFallAlerts by Gender:\n", fall_by_gender.to_string())
    fall_by_gender.to_csv(out_dir / "eda_fall_alerts_by_gender.csv")

    by_age = (
        df.groupby("AgeGroup", observed=False)[
            [
                "DailyStepCount",
                "HeartRate_Avg",
                "SleepDuration_Hours",
                "SleepQualityScore",
                "StressIndex",
                "CalorieBurn",
                "WeeklyHealthScore",
                "FallAlerts",
            ]
        ]
        .mean()
        .dropna(how="all")
        .round(2)
    )
    print("\nMean metrics by AgeGroup:\n", by_age.to_string())
    by_age.to_csv(out_dir / "eda_by_age_group.csv")

    by_gender = (
        df.groupby("Gender", observed=False)[
            [
                "Age",
                "DailyStepCount",
                "SleepDuration_Hours",
                "SleepQualityScore",
                "StressIndex",
                "WeeklyHealthScore",
                "FallAlerts",
            ]
        ]
        .mean()
        .dropna(how="all")
        .round(2)
    )
    print("\nMean metrics by Gender:\n", by_gender.to_string())
    by_gender.to_csv(out_dir / "eda_by_gender.csv")

    print("\n=== 4. CORRELATIONS ===")
    corr = df[num_cols].corr().round(3)
    corr.to_csv(out_dir / "eda_correlation_matrix.csv")
    print(
        "Correlations with WeeklyHealthScore:\n",
        corr["WeeklyHealthScore"].sort_values(ascending=False).to_string(),
    )
    print(
        "\nCorrelations with StressIndex:\n",
        corr["StressIndex"].sort_values(ascending=False).to_string(),
    )


def main() -> None:
    out_dir = Path("eda_outputs")
    out_dir.mkdir(exist_ok=True)

    df = load_data("smartwatch_health_data.csv")
    run_data_quality_checks(df)
    df_seg = add_derived_segments(df)
    run_eda_summaries(df_seg, out_dir)

    print(f"\nEDA tables saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()