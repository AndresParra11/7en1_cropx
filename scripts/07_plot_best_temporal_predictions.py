import pandas as pd
import matplotlib.pyplot as plt

from src.config import TABLES_DIR, FIGURES_DIR, DPI
from src.utils import ensure_directories


def plot_single_variable_temporal(
    df: pd.DataFrame,
    variable: str,
    output_path,
):
    subset = df[df["Variable"] == variable].copy()
    subset["Date"] = pd.to_datetime(subset["Date"])
    subset = subset.sort_values("Date")

    best_model = subset["Best_Model"].iloc[0]

    plt.figure(figsize=(12, 4))
    plt.plot(subset["Date"], subset["y_true"], label="Observed")
    plt.plot(subset["Date"], subset["y_pred"], label=f"Predicted ({best_model})")

    plt.title(f"{variable} - temporal test predictions")
    plt.xlabel("Date")
    plt.ylabel(variable)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close()


def plot_grouped_temporal(
    df: pd.DataFrame,
    variables: list[str],
    figure_title: str,
    output_path,
):
    fig, axes = plt.subplots(len(variables), 1, figsize=(14, 3.8 * len(variables)), sharex=True)

    if len(variables) == 1:
        axes = [axes]

    for ax, variable in zip(axes, variables):
        subset = df[df["Variable"] == variable].copy()
        subset["Date"] = pd.to_datetime(subset["Date"])
        subset = subset.sort_values("Date")

        best_model = subset["Best_Model"].iloc[0]

        ax.plot(subset["Date"], subset["y_true"], label="Observed")
        ax.plot(subset["Date"], subset["y_pred"], label=f"Predicted ({best_model})")
        ax.set_title(variable)
        ax.set_ylabel(variable)
        ax.legend()

    axes[-1].set_xlabel("Date")
    fig.suptitle(figure_title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close()


def main():
    ensure_directories([FIGURES_DIR])

    split_tag = "temporal_80_20"

    predictions = pd.read_csv(
        TABLES_DIR / f"best_model_predictions_{split_tag}.csv"
    )

    predictions["Date"] = pd.to_datetime(predictions["Date"])

    # ------------------------------------------------
    # Individual figures
    # ------------------------------------------------
    variables = predictions["Variable"].unique().tolist()

    for variable in variables:
        filename = variable.replace(" ", "_")
        plot_single_variable_temporal(
            df=predictions,
            variable=variable,
            output_path=FIGURES_DIR / f"supp_best_temporal_{filename}_{split_tag}.png",
        )

    # ------------------------------------------------
    # Grouped figures
    # ------------------------------------------------
    moisture_variables = [v for v in variables if "Moisture" in v]
    ecpw_variables = [v for v in variables if "ECpw" in v]

    plot_grouped_temporal(
        df=predictions,
        variables=moisture_variables,
        figure_title="Temporal test predictions for Moisture variables (best model per variable)",
        output_path=FIGURES_DIR / f"supp_best_temporal_moisture_{split_tag}.png",
    )

    plot_grouped_temporal(
        df=predictions,
        variables=ecpw_variables,
        figure_title="Temporal test predictions for ECpw variables (best model per variable)",
        output_path=FIGURES_DIR / f"supp_best_temporal_ecpw_{split_tag}.png",
    )

    print("Best temporal prediction figures created successfully.")


if __name__ == "__main__":
    main()