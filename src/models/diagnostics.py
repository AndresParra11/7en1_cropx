import pandas as pd
from statsmodels.stats.stattools import durbin_watson


def diagnostics_summary_table(
    y_true_df: pd.DataFrame,
    y_pred_df: pd.DataFrame,
) -> pd.DataFrame:
    variables = y_true_df.columns.tolist()
    rows = []

    for variable in variables:
        residuals = y_true_df[variable].values - y_pred_df[variable].values

        rows.append(
            {
                "Variable": variable,
                "Durbin-Watson": round(durbin_watson(residuals), 4),
            }
        )

    return pd.DataFrame(rows)