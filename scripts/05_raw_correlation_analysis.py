import pandas as pd

from src.config import DATA_PROCESSED_DIR, TABLES_DIR
from src.config import FIGURES_DIR

from src.features.selectors import (
    get_core_input_columns,
    get_optional_7in1_columns,
    get_target_columns,
)
from src.analysis.correlations import (
    compute_raw_correlations,
    compute_max_correlation_per_target,
    compute_predictor_correlations,
    compute_predictor_correlation_matrix,
)
from src.utils import ensure_directories

from src.visualization.plots import (
    plot_npk_conductivity_correlation,
    save_current_figure,
)


def main():

    ensure_directories([TABLES_DIR])

    df = pd.read_csv(DATA_PROCESSED_DIR / "merged_dataset.csv")

    core_inputs = get_core_input_columns(df)
    optional_inputs = get_optional_7in1_columns(df)
    targets = get_target_columns(df)

    all_inputs = core_inputs + optional_inputs

    # ------------------------------------------------
    # Predictor → Target correlations
    # ------------------------------------------------

    corr_table = compute_raw_correlations(
        df,
        all_inputs,
        targets
    )

    corr_table.to_csv(
        TABLES_DIR / "table_raw_correlations_all.csv",
        index=False
    )

    # ------------------------------------------------
    # Baseline summary
    # ------------------------------------------------

    summary_table = compute_max_correlation_per_target(
        corr_table
    )

    summary_table.to_csv(
        TABLES_DIR / "table_raw_correlation_baseline.csv",
        index=False
    )

    # ------------------------------------------------
    # Predictor ↔ Predictor correlations
    # ------------------------------------------------

    predictor_corr = compute_predictor_correlations(
        df,
        all_inputs
    )

    predictor_corr.to_csv(
        TABLES_DIR / "table_predictor_correlations_all.csv",
        index=False
    )

    # ------------------------------------------------
    # Full correlation matrix (for appendix)
    # ------------------------------------------------

    corr_matrix = compute_predictor_correlation_matrix(
        df,
        all_inputs
    )

    corr_matrix.to_csv(
        TABLES_DIR / "table_predictor_correlation_matrix.csv"
    )

    print("Raw correlation analysis completed.")

    # ------------------------------------------------
    # NPK vs conductivity correlation figure
    # ------------------------------------------------

    plot_npk_conductivity_correlation(df)

    save_current_figure(
        FIGURES_DIR / "fig02_npk_conductivity_correlations.png"
    )

if __name__ == "__main__":
    main()