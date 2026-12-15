from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import fit_and_score


def load_and_prepare(csv_path: str = "smartwatch_health_data.csv") -> pd.DataFrame:
    """Load smartwatch dataset and create AgeGroup and HealthTier segments."""
    df = pd.read_csv(csv_path).drop_duplicates().copy()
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

def save_donut_charts(df: pd.DataFrame, out_dir: Path) -> None:
    """Donut charts for Gender distribution and Weekly Health Score tiers."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("SmartCare Cohort Breakdown (n = 50)", fontsize=14, fontweight="bold")

    gender_counts = df["Gender"].value_counts()
    axes[0].pie(
        gender_counts,
        labels=[f"{k}\n(n={v})" for k, v in gender_counts.items()],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.76,
        colors=["#e78ac3", "#8da0cb"],
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        textprops={"fontsize": 10},
    )
    axes[0].text(
        0,
        0,
        f"Total\nn={len(df)}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_title("Gender Distribution")

    tier_counts = df["HealthTier"].value_counts().sort_index()
    axes[1].pie(
        tier_counts,
        labels=[f"{k}\n(n={v})" for k, v in tier_counts.items()],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.76,
        colors=["#fc8d62", "#ffd92f", "#66c2a5"],
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        textprops={"fontsize": 10},
    )
    axes[1].text(
        0,
        0,
        f"Avg Score\n{df['WeeklyHealthScore'].mean():.1f}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_title("Weekly Health Score Tiers")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_dir / "donut_cohort_and_health_tiers.png", dpi=200)
    plt.close()

def save_bar_chart(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart of Mean Weekly Health Score by Age Group and Gender."""
    plt.figure(figsize=(10, 6))
    grouped = (
        df.groupby(["AgeGroup", "Gender"], observed=False)["WeeklyHealthScore"]
        .mean()
        .reset_index()
    )
    ax = sns.barplot(
        data=grouped,
        x="AgeGroup",
        y="WeeklyHealthScore",
        hue="Gender",
        palette="Set2",
    )
    ax.set_title("Mean Weekly Health Score by Age Group & Gender", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age Group (Years)")
    ax.set_ylabel("Mean Weekly Health Score (0–100)")
    ax.set_ylim(0, 105)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_dir / "bar_health_score_by_age_gender.png", dpi=200)
    plt.close()


def save_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Correlation heatmap of smartwatch physiological and wellness metrics."""
    plt.figure(figsize=(10, 8))
    cols = [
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
    corr = df[cols].corr()
    ax = sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.6,
        vmax=0.6,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlation Heatmap of Smartwatch Health Metrics", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "heatmap_metric_correlations.png", dpi=200)
    plt.close()


def save_line_graphs(df: pd.DataFrame, out_dir: Path) -> None:
    """Line graphs for patient sequence scores/stress and age-group step/fall rates."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("SmartCare Line Trends: Wellness, Stress & Fall Alerts", fontsize=14, fontweight="bold")

    # Left: Line graph across ordered patient records
    x_idx = np.arange(len(df))
    axes[0].plot(
        x_idx,
        df["WeeklyHealthScore"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        color="#2b8cbe",
        label="Weekly Health Score",
    )
    axes[0].plot(
        x_idx,
        df["StressIndex"],
        marker="s",
        markersize=4,
        linewidth=1.8,
        color="#d95f02",
        label="Stress Index",
    )
    falls = df["FallAlerts"] == 1
    axes[0].scatter(
        x_idx[falls],
        df.loc[falls, "StressIndex"],
        color="#b2182b",
        s=75,
        zorder=5,
        label="Fall Alert = 1 (Stress)",
    )
    axes[0].set_title("Weekly Health Score vs. Stress Index by Patient Record")
    axes[0].set_xlabel("Patient Record Index (Sorted by PatientID)")
    axes[0].set_ylabel("Score / Index (0–100)")
    axes[0].set_ylim(0, 110)
    axes[0].legend(loc="best", fontsize=8.5)

    # Right: Dual-axis line graph across age groups
    age_stats = (
        df.groupby("AgeGroup", observed=False)
        .agg(
            MeanSteps=("DailyStepCount", "mean"),
            FallRatePct=("FallAlerts", lambda s: s.mean() * 100),
        )
        .reset_index()
    )
    axes[1].plot(
        age_stats["AgeGroup"].astype(str),
        age_stats["MeanSteps"],
        marker="o",
        linewidth=2.2,
        color="#2e7d32",
        label="Mean Daily Steps",
    )
    axes[1].set_title("Age Group Trend: Mean Daily Steps & Fall Alert Rate")
    axes[1].set_xlabel("Age Group (Years)")
    axes[1].set_ylabel("Mean Daily Step Count", color="#2e7d32")
    axes[1].set_ylim(0, 10500)
    for i, row in age_stats.iterrows():
        axes[1].annotate(
            f"{row['MeanSteps']:.0f}",
            (i, row["MeanSteps"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            color="#2e7d32",
        )

    ax_r = axes[1].twinx()
    ax_r.plot(
        age_stats["AgeGroup"].astype(str),
        age_stats["FallRatePct"],
        marker="D",
        linewidth=2.2,
        color="#c0392b",
        label="Fall Alert Rate (%)",
    )
    ax_r.set_ylabel("Fall Alert Rate (%)", color="#c0392b")
    ax_r.set_ylim(0, 35)
    for i, row in age_stats.iterrows():
        ax_r.annotate(
            f"{row['FallRatePct']:.1f}%",
            (i, row["FallRatePct"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            color="#c0392b",
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "line_trends_stress_steps_falls.png", dpi=200)
    plt.close()

def save_model_visualizations(scored_df: pd.DataFrame, imp_df: pd.DataFrame, out_dir: Path) -> None:
    # 1. Feature importance bar chart
    top_imp = imp_df.head(8).sort_values("Importance", ascending=True)
    plt.figure(figsize=(9, 5))
    plt.barh(top_imp["Feature"], top_imp["Importance"], color="#2b8cbe")
    plt.title("Top Model Features for Fall-Alert Risk Scoring", fontsize=13, fontweight="bold")
    plt.xlabel("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(out_dir / "model_feature_importances.png", dpi=200)
    plt.close()

    # 2. Donut chart of model-assigned Risk Tiers
    tier_counts = scored_df["RiskTier"].value_counts().sort_index()
    plt.figure(figsize=(6.5, 5.5))
    plt.pie(
        tier_counts,
        labels=[f"{k}\n(n={v})" for k, v in tier_counts.items()],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.76,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
    )
    plt.text(0, 0, f"n={len(scored_df)}\nRisk Tiers", ha="center", va="center", fontsize=10, fontweight="bold")
    plt.title("Cohort Distribution by Model Risk Tier", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "donut_model_risk_tiers.png", dpi=200)
    plt.close()


def run_model_viz() -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "viz_outputs"
    out_dir.mkdir(exist_ok=True)
    df = pd.read_csv(base_dir / "smartwatch_health_data.csv").drop_duplicates().copy()
    scored_df, imp_df = fit_and_score(df)
    save_model_visualizations(scored_df, imp_df, out_dir)

def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    out_dir = Path("viz_outputs")
    out_dir.mkdir(exist_ok=True)

    df = load_and_prepare("smartwatch_health_data.csv")
    save_donut_charts(df, out_dir)
    save_bar_chart(df, out_dir)
    save_heatmap(df, out_dir)
    save_line_graphs(df, out_dir)

    print("Visualizations saved to:", out_dir.resolve())


if __name__ == "__main__":
    main()