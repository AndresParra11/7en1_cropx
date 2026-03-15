import pandas as pd
import joblib

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR
from src.features.selectors import (
    build_model_matrices,
    get_core_input_columns,
    get_optional_7in1_columns,
    get_target_columns,
)
from src.models.train import predict_multioutput, split_dataset
from src.visualization.plots import (
    plot_correlation_heatmap,
    plot_raw_target_relationships,
    plot_real_vs_predicted_all,
    plot_residuals_all,
    save_current_figure,
)
from src.utils import ensure_directories


def main():
    ensure_directories([FIGURES_DIR])

    df = pd.read_csv(DATA_PROCESSED_DIR / "merged_dataset.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date", drop=False)

    core_inputs = get_core_input_columns(df)
    targets = get_target_columns(df)
    non_core_inputs = get_optional_7in1_columns(df)

    # Correlation heatmap: core physical variables vs targets
    plot_correlation_heatmap(
        df=df,
        columns_x=core_inputs,
        columns_y=targets,
        title="Correlation between selected 7-in-1 predictors and CropX targets",
    )
    save_current_figure(FIGURES_DIR / "fig01_core_correlations.png")

    # Correlation heatmap: excluded variables vs targets
    if non_core_inputs:
        plot_correlation_heatmap(
            df=df,
            columns_x=non_core_inputs,
            columns_y=targets,
            title="Correlation between excluded 7-in-1 variables and CropX targets",
        )
        save_current_figure(FIGURES_DIR / "supp_excluded_correlations.png")

    # Raw relationships before modeling
    plot_raw_target_relationships(
        df=df,
        input_columns=core_inputs,
        target_columns=targets,
    )
    save_current_figure(FIGURES_DIR / "supp_raw_relationships.png")

    # Load trained model and produce after-model figures
    x, y = build_model_matrices(df)
    x_train, x_test, y_train, y_test = split_dataset(x, y)

    model = joblib.load("outputs/models/random_forest_multioutput.joblib")
    y_pred = predict_multioutput(model, x_test, y.columns.tolist(), index=y_test.index)

    plot_real_vs_predicted_all(y_test, y_pred)
    save_current_figure(FIGURES_DIR / "fig03_observed_vs_predicted.png")

    plot_residuals_all(y_test, y_pred)
    save_current_figure(FIGURES_DIR / "fig04_residuals.png")

    print("Figures created successfully.")


if __name__ == "__main__":
    main()