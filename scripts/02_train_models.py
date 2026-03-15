import pandas as pd

from src.config import DATA_PROCESSED_DIR, TABLES_DIR
from src.features.selectors import build_model_matrices
from src.models.diagnostics import diagnostics_summary_table
from src.models.train import (
    evaluate_all_models,
    evaluate_predictions,
    get_oob_scores_from_multioutput,
    predict_multioutput,
    random_state_sensitivity,
    save_model,
    split_dataset,
    train_random_forest_multioutput,
)
from src.utils import ensure_directories


def main():
    ensure_directories([TABLES_DIR])

    df = pd.read_csv(DATA_PROCESSED_DIR / "merged_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date", drop=False)
    print(df.columns)

    x, y = build_model_matrices(df)
    x_train, x_test, y_train, y_test = split_dataset(x, y)

    # Save split information for methodology reporting
    split_info = pd.DataFrame(
        {
            "subset": ["train", "test"],
            "n_samples": [len(x_train), len(x_test)],
            "proportion": [len(x_train) / len(x), len(x_test) / len(x)],
        }
    )
    split_info.to_csv(TABLES_DIR / "table_train_test_split.csv", index=False)

    all_model_results = evaluate_all_models(x_train, x_test, y_train, y_test)
    all_model_results.to_csv(TABLES_DIR / "table_model_comparison.csv", index=False)

    rf_model = train_random_forest_multioutput(x_train, y_train)
    save_model(rf_model, "random_forest_multioutput.joblib")

    y_pred_rf = predict_multioutput(
        model=rf_model,
        x_test=x_test,
        columns=y.columns.tolist(),
        index=y_test.index,
    )
    y_pred_rf.to_csv(TABLES_DIR / "rf_predictions.csv")

    rf_metrics = evaluate_predictions(y_test, y_pred_rf)
    rf_metrics.to_csv(TABLES_DIR / "table_rf_metrics.csv", index=False)

    oob_scores = get_oob_scores_from_multioutput(rf_model, y.columns.tolist())
    oob_scores.to_csv(TABLES_DIR / "table_oob_scores.csv", index=False)

    dw_table = diagnostics_summary_table(y_test, y_pred_rf)
    dw_table.to_csv(TABLES_DIR / "table_durbin_watson.csv", index=False)

    sensitivity_summary, _ = random_state_sensitivity(x_train, x_test, y_train, y_test)
    sensitivity_summary.to_csv(TABLES_DIR / "table_seed_sensitivity.csv", index=False)

    print("Training and evaluation completed.")
    print(split_info)


if __name__ == "__main__":
    main()