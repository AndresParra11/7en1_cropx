import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DPI


def save_current_figure(path):
    plt.savefig(path, dpi=DPI, bbox_inches="tight")


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns_x: list[str],
    columns_y: list[str],
    title: str,
):
    subset = df[columns_x + columns_y].corr().loc[columns_x, columns_y]

    plt.figure(figsize=(10, max(4, len(columns_x) * 0.35)))

    sns.heatmap(
        subset,
        annot=True,
        cmap="coolwarm",   # the color palette you want
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Pearson correlation"}
    )

    plt.title(title)
    plt.xlabel("CropX variables")
    plt.ylabel("7-in-1 variables")

    plt.tight_layout()


def plot_real_vs_predicted_all(y_true_df: pd.DataFrame, y_pred_df: pd.DataFrame):
    variables = [
        ("Moisture 20", "Moisture 41", "Moisture 66"),
        ("ECpw 20", "ECpw 41", "ECpw 66"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Comparison between Actual and Predicted Values", fontsize=16)

    for row_idx, group in enumerate(variables):
        for col_idx, variable in enumerate(group):
            y_true = y_true_df[variable].values
            y_pred = y_pred_df[variable].values

            ax = axes[row_idx, col_idx]
            ax.scatter(y_true, y_pred, alpha=0.6)
            ax.plot(
                [y_true.min(), y_true.max()],
                [y_true.min(), y_true.max()],
                "r--",
                label="Ideal",
            )
            ax.set_title(f"{variable} — Actual vs Predicted", fontsize=12)
            ax.set_xlabel("Actual value")
            ax.set_ylabel("Predicted value")
            ax.legend()

    plt.tight_layout()


def plot_residuals_all(y_true_df: pd.DataFrame, y_pred_df: pd.DataFrame):
    variables = [
        ("Moisture 20", "Moisture 41", "Moisture 66"),
        ("ECpw 20", "ECpw 41", "ECpw 66"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Residual Analysis for All Target Variables", fontsize=16)

    for row_idx, group in enumerate(variables):
        for col_idx, variable in enumerate(group):
            y_true = y_true_df[variable].values
            y_pred = y_pred_df[variable].values
            residuals = y_true - y_pred

            ax = axes[row_idx, col_idx]
            ax.scatter(y_pred, residuals, alpha=0.6)
            ax.axhline(0, color="red", linestyle="--", label="Zero residual")
            ax.set_title(f"{variable} — Residuals", fontsize=12)
            ax.set_xlabel("Predicted value")
            ax.set_ylabel("Residual (Actual - Predicted)")
            ax.legend()

    plt.tight_layout()


def plot_raw_target_relationships(
    df: pd.DataFrame,
    input_columns: list[str],
    target_columns: list[str],
):
    n_rows = len(target_columns)
    n_cols = len(input_columns)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), squeeze=False)
    fig.suptitle("Raw Relationships between 7-in-1 Inputs and CropX Targets", fontsize=16)

    for i, target in enumerate(target_columns):
        for j, feature in enumerate(input_columns):
            ax = axes[i, j]
            ax.scatter(df[feature], df[target], alpha=0.5)
            ax.set_xlabel(feature)
            ax.set_ylabel(target)

    plt.tight_layout()

import seaborn as sns
import matplotlib.pyplot as plt


def plot_npk_conductivity_correlation(df):
    """
    Plot correlation heatmap between NPK variables and conductivity variables
    across all depths.
    Rows: NPK variables
    Columns: conductivity variables
    """

    conductivity_columns = [
        "top_conductivity_20cm",
        "medium_conductivity_40cm",
        "bottom_conductivity_60cm",
    ]

    npk_columns = [
        "top_nitrogen_20cm",
        "top_phosphorus_20cm",
        "top_potassium_20cm",
        "medium_nitrogen_40cm",
        "medium_phosphorus_40cm",
        "medium_potassium_40cm",
        "bottom_nitrogen_60cm",
        "bottom_phosphorus_60cm",
        "bottom_potassium_60cm",
    ]

    subset = df[npk_columns + conductivity_columns].corr().loc[npk_columns, conductivity_columns]

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        subset,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Pearson correlation"},
    )

    plt.title("Correlation between NPK variables and soil conductivity")
    plt.xlabel("Conductivity variables")
    plt.ylabel("NPK variables")
    plt.tight_layout()