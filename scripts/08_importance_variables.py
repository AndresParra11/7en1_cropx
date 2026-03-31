import joblib
import pandas as pd
import matplotlib.pyplot as plt

from src.config import DATA_PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR, DPI
from src.features.selectors import build_model_matrices
from src.models.train import split_dataset
from src.utils import ensure_directories


def extract_multioutput_feature_importance(model, feature_names, target_names):
    """
    Extract feature importances from a fitted MultiOutputRegressor whose
    internal estimators are RandomForestRegressor models.

    Returns:
        importance_per_target: DataFrame with one column per target
        importance_mean: DataFrame with mean importance across targets
    """
    rows = []

    for target_name, estimator in zip(target_names, model.estimators_):
        if not hasattr(estimator, "feature_importances_"):
            raise AttributeError(
                f"Estimator for target '{target_name}' does not expose feature_importances_."
            )

        for feature_name, importance in zip(feature_names, estimator.feature_importances_):
            rows.append(
                {
                    "Target": target_name,
                    "Feature": feature_name,
                    "Importance": importance,
                }
            )

    long_df = pd.DataFrame(rows)

    importance_per_target = (
        long_df
        .pivot(index="Feature", columns="Target", values="Importance")
        .reset_index()
    )

    mean_df = (
        long_df
        .groupby("Feature", as_index=False)["Importance"]
        .mean()
        .rename(columns={"Importance": "Mean_Importance"})
        .sort_values("Mean_Importance", ascending=False)
        .reset_index(drop=True)
    )

    return long_df, importance_per_target, mean_df


def plot_top_feature_importance(mean_df, top_n=9):
    """
    Plot top-N mean feature importances.
    """
    top_df = mean_df.head(top_n).iloc[::-1]  # reverse for horizontal bar plot

    plt.figure(figsize=(10, max(6, top_n * 0.35)))
    plt.barh(top_df["Feature"], top_df["Mean_Importance"])
    plt.xlabel("Mean feature importance")
    plt.ylabel("Predictor")
    plt.title(f"Top {top_n} Random Forest feature importances")
    plt.tight_layout()


def main():
    ensure_directories([TABLES_DIR, FIGURES_DIR])

    # ------------------------------------------------
    # Load processed dataset
    # ------------------------------------------------
    df = pd.read_csv(DATA_PROCESSED_DIR / "merged_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date", drop=False)

    # ------------------------------------------------
    # Build model matrices
    # ------------------------------------------------
    x, y = build_model_matrices(df)

    # ------------------------------------------------
    # Reproduce the same split used in model training
    # ------------------------------------------------
    x_train, x_test, y_train, y_test = split_dataset(x, y)

    # ------------------------------------------------
    # Load fitted Random Forest multioutput model
    # ------------------------------------------------
    model_path = MODELS_DIR / "random_forest_multioutput.joblib"
    model = joblib.load(model_path)

    # ------------------------------------------------
    # Extract feature importance
    # ------------------------------------------------
    long_df, importance_per_target, mean_df = extract_multioutput_feature_importance(
        model=model,
        feature_names=x_train.columns.tolist(),
        target_names=y.columns.tolist(),
    )

    # ------------------------------------------------
    # Save tables
    # ------------------------------------------------
    long_df.to_csv(
        TABLES_DIR / "table_feature_importance_long.csv",
        index=False
    )

    importance_per_target.to_csv(
        TABLES_DIR / "table_feature_importance_by_target.csv",
        index=False
    )

    mean_df.to_csv(
        TABLES_DIR / "table_feature_importance_mean.csv",
        index=False
    )

    mean_df.head(9).to_csv(
        TABLES_DIR / "table_feature_importance_top9.csv",
        index=False
    )

    # ------------------------------------------------
    # Save figure
    # ------------------------------------------------
    plot_top_feature_importance(mean_df, top_n=9)
    plt.savefig(
        FIGURES_DIR / "supp_feature_importance_top9.png",
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.close()

    print("Feature importance analysis completed.")
    print("\nTop 9 predictors by mean importance:")
    print(mean_df.head(9))


if __name__ == "__main__":
    main()