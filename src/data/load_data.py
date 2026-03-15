import pandas as pd

from src.config import CROPX_SHEET_NAME, CROPX_SKIPROWS


def load_7in1_dataset(path: str | None = None) -> pd.DataFrame:
    return pd.read_excel(path)


def load_cropx_dataset(path: str | None = None) -> pd.DataFrame:
    return pd.read_excel(
        path,
        sheet_name=CROPX_SHEET_NAME,
        skiprows=CROPX_SKIPROWS,
    )