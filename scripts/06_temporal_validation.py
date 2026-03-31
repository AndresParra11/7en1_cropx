import pandas as pd

from src.config import DATA_PROCESSED_DIR, TABLES_DIR, MODELS_DIR, RANDOM_STATE
from src.features.selectors import build_model_matrices
from src.models.train import (
    evaluate_all_models,
    evaluate_predictions,
    get_models,
    get_oob_scores_from_multioutput,
    predict_multioutput,
    save_model,
    train_random_forest_multioutput,
)
from src.models.diagnostics import diagnostics_summary_table
from src.utils import ensure_directories


def temporal_split_dataset(
    x: pd.DataFrame,
    y: pd.DataFrame,
    train_fraction: float = 0.80,
):
    """
    Split dataset chronologically without shuffling.

    The earliest observations are used for training and the most recent
    observations are used for testing.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    split_index = int(len(x) * train_fraction)

    x_train = x.iloc[:split_index].copy()
    x_test = x.iloc[split_index:].copy()
    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    return x_train, x_test, y_train, y_test


def build_temporal_comparison_table(
    random_metrics_path,
    temporal_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare original random-split RF results against temporal-split RF results.
    """
    random_metrics = pd.read_csv(random_metrics_path)

    comparison = random_metrics.merge(
        temporal_metrics,
        on="Variable",
        suffixes=("_random", "_temporal"),
    )

    comparison["R2_drop"] = comparison["R2_random"] - comparison["R2_temporal"]
    comparison["RMSE_change"] = comparison["RMSE_temporal"] - comparison["RMSE_random"]
    comparison["MAE_change"] = comparison["MAE_temporal"] - comparison["MAE_random"]

    return comparison


def build_target_range_table(y: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize target ranges and units for reporting.
    """
    rows = []

    for column in y.columns:
        if "ECpw" in column:
            unit = r"$\mu$S/cm"
        elif "Moisture" in column:
            unit = "%"
        else:
            unit = "unknown"

        rows.append(
            {
                "Variable": column,
                "Min": y[column].min(),
                "Max": y[column].max(),
                "Mean": y[column].mean(),
                "Std": y[column].std(),
                "Unit": unit,
            }
        )

    return pd.DataFrame(rows)


def get_best_model_per_variable(all_model_results: pd.DataFrame) -> pd.DataFrame:
    """
    Select the best model for each variable using highest R2.
    """
    best_models = (
        all_model_results
        .sort_values(by=["Variable", "R2"], ascending=[True, False])
        .groupby("Variable", as_index=False)
        .first()
        .rename(columns={"Model": "Best_Model"})
    )

    return best_models


def generate_best_model_predictions(
    best_models_df: pd.DataFrame,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
) -> pd.DataFrame:
    """
    Train the best model for each target variable and save its temporal predictions.
    """
    model_dict = get_models()
    prediction_rows = []

    for _, row in best_models_df.iterrows():
        variable = row["Variable"]
        best_model_name = row["Best_Model"]

        model = model_dict[best_model_name]
        model.fit(x_train, y_train[variable])
        y_pred = model.predict(x_test)

        pred_df = pd.DataFrame(
            {
                "Date": y_test.index,
                "Variable": variable,
                "Best_Model": best_model_name,
                "y_true": y_test[variable].values,
                "y_pred": y_pred,
            }
        )

        prediction_rows.append(pred_df)

    return pd.concat(prediction_rows, ignore_index=True)


def main():
    ensure_directories([TABLES_DIR, MODELS_DIR])

    # ------------------------------------------------
    # Parameters
    # ------------------------------------------------
    train_fraction = 0.80
    split_tag = "temporal_80_20"

    # ------------------------------------------------
    # Load processed dataset
    # ------------------------------------------------
    df = pd.read_csv(DATA_PROCESSED_DIR / "merged_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date", drop=False)

    print("\nChronological dataset loaded.")
    print("Date range:", df["Date"].min(), "->", df["Date"].max())
    print("Total samples:", len(df))

    # ------------------------------------------------
    # Build model matrices
    # ------------------------------------------------
    x, y = build_model_matrices(df)

    # ------------------------------------------------
    # Save target ranges for reporting
    # ------------------------------------------------
    target_ranges = build_target_range_table(y)
    target_ranges.to_csv(
        TABLES_DIR / f"table_target_ranges_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # Temporal split
    # ------------------------------------------------
    x_train, x_test, y_train, y_test = temporal_split_dataset(
        x=x,
        y=y,
        train_fraction=train_fraction,
    )

    split_info = pd.DataFrame(
        {
            "subset": ["train", "test"],
            "n_samples": [len(x_train), len(x_test)],
            "proportion": [len(x_train) / len(x), len(x_test) / len(x)],
            "start_date": [x_train.index.min(), x_test.index.min()],
            "end_date": [x_train.index.max(), x_test.index.max()],
            "split_type": ["temporal", "temporal"],
        }
    )

    split_info.to_csv(
        TABLES_DIR / f"table_train_test_split_{split_tag}.csv",
        index=False
    )

    print("\nTemporal split completed.")
    print(split_info)

    # ------------------------------------------------
    # Benchmark all models under temporal split
    # ------------------------------------------------
    all_model_results = evaluate_all_models(x_train, x_test, y_train, y_test)
    all_model_results.to_csv(
        TABLES_DIR / f"table_model_comparison_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # Save best model per variable
    # ------------------------------------------------
    best_models = get_best_model_per_variable(all_model_results)
    best_models.to_csv(
        TABLES_DIR / f"table_best_models_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # Save predictions for best model per variable
    # ------------------------------------------------
    best_model_predictions = generate_best_model_predictions(
        best_models_df=best_models,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
    )

    best_model_predictions.to_csv(
        TABLES_DIR / f"best_model_predictions_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # Train final temporal RF multi-output model
    # ------------------------------------------------
    rf_model = train_random_forest_multioutput(x_train, y_train)
    save_model(rf_model, f"random_forest_multioutput_{split_tag}.joblib")

    # ------------------------------------------------
    # Predict on temporal test set
    # ------------------------------------------------
    y_pred_rf = predict_multioutput(
        model=rf_model,
        x_test=x_test,
        columns=y.columns.tolist(),
        index=y_test.index,
    )

    y_pred_rf.to_csv(TABLES_DIR / f"rf_predictions_{split_tag}.csv")

    # ------------------------------------------------
    # Evaluate temporal RF predictions
    # ------------------------------------------------
    rf_metrics = evaluate_predictions(y_test, y_pred_rf)
    rf_metrics.to_csv(
        TABLES_DIR / f"table_rf_metrics_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # OOB scores
    # ------------------------------------------------
    oob_scores = get_oob_scores_from_multioutput(rf_model, y.columns.tolist())
    oob_scores.to_csv(
        TABLES_DIR / f"table_oob_scores_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # Durbin-Watson residual diagnostics
    # ------------------------------------------------
    dw_table = diagnostics_summary_table(y_test, y_pred_rf)
    dw_table.to_csv(
        TABLES_DIR / f"table_durbin_watson_{split_tag}.csv",
        index=False
    )

    # ------------------------------------------------
    # Compare against original random-split RF results
    # ------------------------------------------------
    random_metrics_path = TABLES_DIR / "table_rf_metrics.csv"

    if random_metrics_path.exists():
        comparison_table = build_temporal_comparison_table(
            random_metrics_path=random_metrics_path,
            temporal_metrics=rf_metrics,
        )
        comparison_table.to_csv(
            TABLES_DIR / f"table_rf_random_vs_{split_tag}.csv",
            index=False
        )
        print("\nComparison against original random split saved.")
    else:
        print(
            "\nWarning: original random-split metrics file not found "
            "(outputs/tables/table_rf_metrics.csv). Comparison table was not generated."
        )

    print("\nTemporal validation completed successfully.")
    print(f"Temporal RF metrics saved as: table_rf_metrics_{split_tag}.csv")
    print(f"Best model predictions saved as: best_model_predictions_{split_tag}.csv")


if __name__ == "__main__":
    main()