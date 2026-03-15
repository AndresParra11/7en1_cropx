import pandas as pd

from src.config import INPUT_COLUMNS_CORE, TARGET_COLUMNS, OPTIONAL_7IN1_COLUMNS


def get_core_input_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in INPUT_COLUMNS_CORE if col in df.columns]


def get_target_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in TARGET_COLUMNS if col in df.columns]


def get_optional_7in1_columns(df: pd.DataFrame) -> list[str]:
    """
    Returns optional 7-in-1 variables that are present in the dataset.
    These variables are not used for modelling but are included for
    exploratory correlation analysis.
    """
    return [col for col in OPTIONAL_7IN1_COLUMNS if col in df.columns]


def build_model_matrices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = df[get_core_input_columns(df)].copy()
    y = df[get_target_columns(df)].copy()
    return x, y