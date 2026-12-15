from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


FEATURE_NUM_COLS = [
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
FEATURE_CAT_COLS = ["Gender"]
TARGET_COL = "FallAlerts"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_NUM_COLS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), FEATURE_CAT_COLS),
        ],
        remainder="drop",
    )


def evaluate_models_cv(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Evaluate candidate classifiers using out-of-fold stratified cross-validation."""
    X = df[FEATURE_NUM_COLS + FEATURE_CAT_COLS].copy()
    y = df[TARGET_COL].astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    summary_rows = []
    for name, estimator in candidates.items():
        oof_probs = np.zeros(len(df))
        oof_preds = np.zeros(len(df), dtype=int)

        for train_idx, val_idx in skf.split(X, y):
            prep = build_preprocessor()
            X_tr = prep.fit_transform(X.iloc[train_idx])
            X_va = prep.transform(X.iloc[val_idx])

            pipe = make_pipeline(estimator)
            estimator.fit(X_tr, y.iloc[train_idx])
            oof_probs[val_idx] = estimator.predict_proba(X_va)[:, 1]
            oof_preds[val_idx] = estimator.predict(X_va)

        summary_rows.append(
            {
                "Model": name,
                "OOF_ROC_AUC": round(float(roc_auc_score(y, oof_probs)), 4),
                "OOF_Accuracy": round(float(accuracy_score(y, oof_preds)), 4),
                "OOF_F1": round(float(f1_score(y, oof_preds, zero_division=0)), 4),
            }
        )

    return pd.DataFrame(summary_rows)


def fit_and_score(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit Random Forest risk model and attach FallRiskProb and RiskTier."""
    scored = df.copy()
    X = scored[FEATURE_NUM_COLS + FEATURE_CAT_COLS]
    y = scored[TARGET_COL].astype(int)

    prep = build_preprocessor()
    X_proc = prep.fit_transform(X)
    cat_names = list(
        prep.named_transformers_["cat"].get_feature_names_out(FEATURE_CAT_COLS)
    )
    feature_names = FEATURE_NUM_COLS + cat_names

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42
    )
    rf.fit(X_proc, y)

    importances = (
        pd.DataFrame({"Feature": feature_names, "Importance": rf.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    importances["Importance"] = importances["Importance"].round(4)

    scored["FallRiskProb"] = np.round(rf.predict_proba(X_proc)[:, 1], 4)
    scored["RiskTier"] = pd.cut(
        scored["FallRiskProb"],
        bins=[-0.0001, 0.25, 0.55, 1.0001],
        labels=["Low Risk", "Moderate Risk", "High Risk"],
    )
    return scored, importances


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "smartwatch_health_data.csv"
    out_dir = base_dir / "model_outputs"
    out_dir.mkdir(exist_ok=True)

    df = pd.read_csv(csv_path).drop_duplicates().copy()
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[49, 59, 69, 79], labels=["50–59", "60–69", "70–79"]
    )
    df["HealthTier"] = pd.cut(
        df["WeeklyHealthScore"],
        bins=[-1, 69, 84, 100],
        labels=["Needs Attention (<70)", "Moderate (70–84)", "Good (85–100)"],
    )

    cv_df = evaluate_models_cv(df, n_splits=5)
    print("=== 5-FOLD STRATIFIED CV MODEL COMPARISON (TARGET: FallAlerts) ===")
    print(cv_df.to_string(index=False))

    scored_df, imp_df = fit_and_score(df)
    print("\n=== TOP MODEL FEATURE IMPORTANCES ===")
    print(imp_df.head(8).to_string(index=False))

    print("\n=== PREDICTED RISK TIER COUNTS ===")
    print(scored_df["RiskTier"].value_counts().sort_index().to_string())

    cv_df.to_csv(out_dir / "model_cv_summary.csv", index=False)
    imp_df.to_csv(out_dir / "feature_importances.csv", index=False)
    scored_df.to_csv(base_dir / "smartwatch_scored.csv", index=False)
    print("\nSaved smartwatch_scored.csv and model_outputs/ CSVs.")


if __name__ == "__main__":
    main()