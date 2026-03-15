import pandas as pd

from src.config import TABLES_DIR


def csv_to_latex(input_csv: str, output_tex: str, caption: str, label: str):
    df = pd.read_csv(TABLES_DIR / input_csv)
    latex_str = df.to_latex(index=False, caption=caption, label=label, float_format="%.4f")

    with open(TABLES_DIR / output_tex, "w", encoding="utf-8") as file:
        file.write(latex_str)


def main():
    csv_to_latex(
        input_csv="table_model_comparison.csv",
        output_tex="table_model_comparison.tex",
        caption="Comparative performance of machine learning models.",
        label="tab:model_comparison",
    )

    csv_to_latex(
        input_csv="table_rf_metrics.csv",
        output_tex="table_rf_metrics.tex",
        caption="Performance of the Random Forest model.",
        label="tab:rf_metrics",
    )

    csv_to_latex(
        input_csv="table_oob_scores.csv",
        output_tex="table_oob_scores.tex",
        caption="Out-of-bag scores of the Random Forest model.",
        label="tab:oob_scores",
    )

    csv_to_latex(
        input_csv="table_seed_sensitivity.csv",
        output_tex="table_seed_sensitivity.tex",
        caption="Sensitivity of the Random Forest model to random seed initialization.",
        label="tab:seed_sensitivity",
    )

    print("LaTeX tables exported successfully.")


if __name__ == "__main__":
    main()