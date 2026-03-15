import pandas as pd


def compute_raw_correlations(
    df: pd.DataFrame,
    input_columns: list[str],
    target_columns: list[str],
) -> pd.DataFrame:
    """
    Computes Pearson correlations between each predictor variable
    and each target variable.

    Returns a long-format table useful for reporting baseline relationships.
    """

    results = []

    for input_var in input_columns:
        for target_var in target_columns:

            corr = df[input_var].corr(df[target_var])

            results.append(
                {
                    "Input Variable": input_var,
                    "Target Variable": target_var,
                    "Pearson r": corr,
                    "Abs r": abs(corr),
                }
            )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Abs r",
        ascending=False
    )

    return results_df


def compute_max_correlation_per_target(
    corr_table: pd.DataFrame
) -> pd.DataFrame:
    """
    Extracts the strongest raw correlation for each target variable.
    Useful as a baseline comparison with ML models.
    """

    summary = (
        corr_table
        .sort_values("Abs r", ascending=False)
        .groupby("Target Variable")
        .first()
        .reset_index()
    )

    return summary

def compute_predictor_correlations(
    df: pd.DataFrame,
    predictor_columns: list[str],
) -> pd.DataFrame:
    """
    Computes ALL Pearson correlations between predictor variables.

    Returns a long-format table suitable for appendix reporting.
    """

    corr_matrix = df[predictor_columns].corr()

    rows = []

    for var1 in predictor_columns:
        for var2 in predictor_columns:

            if var1 >= var2:
                continue

            corr_value = corr_matrix.loc[var1, var2]

            rows.append(
                {
                    "Variable 1": var1,
                    "Variable 2": var2,
                    "Pearson r": corr_value,
                    "Abs r": abs(corr_value),
                }
            )

    results_df = pd.DataFrame(rows)

    results_df = results_df.sort_values(
        by="Abs r",
        ascending=False
    )

    return results_df

def compute_predictor_correlation_matrix(
    df: pd.DataFrame,
    predictor_columns: list[str],
) -> pd.DataFrame:
    """
    Returns the full predictor correlation matrix.
    Ideal for supplementary materials.
    """

    corr_matrix = df[predictor_columns].corr()

    return corr_matrix