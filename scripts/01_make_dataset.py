import pandas as pd

from src.config import (
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    RAW_7IN1_FILE,
    RAW_CROPX_FILE,
    REPORTS_DIR,
    START_TIMESTAMP_7IN1,
)
from src.data.load_data import load_7in1_dataset, load_cropx_dataset
from src.data.preprocess import (
    clean_7in1_dataset,
    clean_cropx_dataset,
    merge_datasets,
    remove_depth66_outliers,
)
from src.utils import ensure_directories


def main():
    ensure_directories([DATA_INTERIM_DIR, DATA_PROCESSED_DIR, REPORTS_DIR])

    # ------------------------------------------------
    # Load raw files
    # ------------------------------------------------
    data_7in1_raw = load_7in1_dataset(RAW_7IN1_FILE)
    data_cropx_raw = load_cropx_dataset(RAW_CROPX_FILE)

    print("\nRaw 7-in-1 shape:", data_7in1_raw.shape)
    print("Raw CropX shape:", data_cropx_raw.shape)

    # ------------------------------------------------
    # Clean datasets
    # ------------------------------------------------
    data_7in1_clean = clean_7in1_dataset(
        data=data_7in1_raw,
        start_timestamp=START_TIMESTAMP_7IN1,
    )

    data_cropx_clean = clean_cropx_dataset(data_cropx_raw)

    print("\nClean 7-in-1 shape:", data_7in1_clean.shape)
    print("Clean CropX shape:", data_cropx_clean.shape)

    # ------------------------------------------------
    # Date diagnostics
    # ------------------------------------------------
    print("\n7-in-1 date range:")
    print(data_7in1_clean["Date"].min(), "->", data_7in1_clean["Date"].max())
    print(data_7in1_clean["Date"].head())

    print("\nCropX date range:")
    print(data_cropx_clean["Date"].min(), "->", data_cropx_clean["Date"].max())
    print(data_cropx_clean["Date"].head())

    common_dates = set(data_7in1_clean["Date"]).intersection(set(data_cropx_clean["Date"]))
    print(f"\nNumber of common timestamps before merge: {len(common_dates)}")

    # ------------------------------------------------
    # Save interim cleaned datasets
    # ------------------------------------------------
    data_7in1_clean.to_csv(DATA_INTERIM_DIR / "7in1_clean.csv", index=False)
    data_cropx_clean.to_csv(DATA_INTERIM_DIR / "cropx_clean.csv", index=False)

    # ------------------------------------------------
    # Merge datasets
    # ------------------------------------------------
    merged = merge_datasets(data_7in1_clean, data_cropx_clean)

    print("\nMerged shape before outlier removal:", merged.shape)

    # ------------------------------------------------
    # Remove deepest-depth outliers
    # ------------------------------------------------
    merged = remove_depth66_outliers(merged)

    print("Merged shape after outlier removal:", merged.shape)

    # ------------------------------------------------
    # Save processed dataset
    # ------------------------------------------------
    merged.to_csv(DATA_PROCESSED_DIR / "merged_dataset.csv", index=False)

    # ------------------------------------------------
    # Save reports
    # ------------------------------------------------
    summary = merged.describe(include="all")
    summary.to_csv(REPORTS_DIR / "dataset_summary.csv")

    nulls = merged.isnull().sum().to_frame("null_count")
    nulls.to_csv(REPORTS_DIR / "dataset_nulls.csv")

    dtypes = merged.dtypes.astype(str).to_frame("dtype")
    dtypes.to_csv(REPORTS_DIR / "dataset_dtypes.csv")

    columns_report = pd.DataFrame({"column_name": merged.columns.tolist()})
    columns_report.to_csv(REPORTS_DIR / "dataset_columns.csv", index=False)

    print("\nDataset created successfully.")
    print(f"Merged shape: {merged.shape}")


if __name__ == "__main__":
    main()